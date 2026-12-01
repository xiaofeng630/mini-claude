"""Inspect script contract using mock provider responses, never a live API."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import litellm
import pytest

from repopilot.memory.consolidator import MemoryConsolidator
from repopilot.memory.raw_store import RawMemoryStore
from repopilot.model import LitellmModel, ReasoningSettings


KEY = "shared-test-key-123456789"


@pytest.fixture
def script(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/inspect_consolidation.py"
    spec = importlib.util.spec_from_file_location("inspect_consolidation_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_settings", lambda **_: ("openai/test", "https://example.test", KEY, 32000, ReasoningSettings()))
    return module


def provider_reply(options, kind=None):
    payload = json.loads(options["messages"][1]["content"])
    memory = payload["memories"][0]
    candidate = payload["candidates"][0]
    if kind is None:
        kind = ("ADD", "MERGE", "UPDATE", "INVALIDATE", "SKIP")[int(memory["memory_id"].split("-")[-1]) - 1]
    operations = []
    if kind != "EMPTY":
        text = candidate["content"]
        if kind == "MERGE":
            text = memory["content"] + " " + text
        operations.append({
            "operation": kind, "target_memory_id": None if kind == "ADD" else memory["memory_id"],
            "expected_version": None if kind == "ADD" else memory["version"],
            "source_candidate_ids": [candidate["candidate_id"]],
            "content": None if kind in {"INVALIDATE", "SKIP"} else text,
            "evidence_status": None if kind in {"INVALIDATE", "SKIP"} else "user_stated",
            "reason": "Mock judgment for the provided fictional evidence.",
        })
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=json.dumps({"operations": operations}), tool_calls=None), finish_reason="stop")],
        usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        _hidden_params={"response_cost": 0.001})


def test_all_scenarios_have_consistent_simulated_user_evidence_without_expected_answer_in_input(script):
    cases = script.build_scenarios()
    assert tuple(cases) == script.SCENARIO_NAMES
    model = LitellmModel("openai/test", "https://example.test", KEY)
    for name, case in cases.items():
        payload = json.loads(MemoryConsolidator(model).prepare_messages(
            case.records, case.memories, as_of=script.AS_OF)[1]["content"])
        assert len(payload["candidates"]) == len(payload["memories"]) == 1
        assert "scenario" not in payload and "expected_operation" not in payload
        assert case.description not in json.dumps(payload, ensure_ascii=False)
        events = {event["event_id"]: event for event in case.evidence_events}
        for source in [payload["candidates"][0]["source"], *payload["memories"][0]["sources"]]:
            assert source["evidence_status"] == "user_stated"
            for identifier in source["evidence_ids"]:
                assert events[identifier]["role"] == "user" and events[identifier]["simulated"]
        current_id = payload["candidates"][0]["source"]["evidence_ids"][0]
        assert events[current_id]["content"] == payload["candidates"][0]["content"]
        if name == "SKIP":
            assert payload["candidates"][0]["content"] == payload["memories"][0]["content"]


@pytest.mark.parametrize("name", ["ADD", "MERGE", "UPDATE", "INVALIDATE", "SKIP"])
def test_selecting_one_case_prints_full_validated_result(script, name, monkeypatch, capsys):
    completion = Mock(side_effect=lambda **options: provider_reply(options))
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--scenario", name.lower()])
    assert script.main() == 0 and completion.call_count == 1
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert len(report["scenarios"]) == 1 and report["simulated_inputs"]
    case = report["scenarios"][0]
    assert case["actual_operations"] == [name] and case["matches_expected"]
    proposed = case["result"]["operations"][0]
    assert proposed["source_candidate_ids"] == [case["input"]["candidates"][0]["candidate_id"]]
    assert proposed["reason"] and proposed["sources"]
    assert "content" in proposed and "evidence_status" in proposed and "target_memory_id" in proposed
    assert "resulting_version" in proposed and "resulting_status" in proposed
    assert completion.call_args.kwargs["api_key"] == KEY
    assert completion.call_args.kwargs["response_format"]["type"] == "json_object"
    assert KEY not in output.out and KEY not in output.err


def test_all_cases_export_same_complete_json_as_stdout_without_touching_any_store(script, monkeypatch, tmp_path, capsys):
    completion = Mock(side_effect=lambda **options: provider_reply(options))
    monkeypatch.setattr(litellm, "completion", completion)
    store_methods = []
    for method in ("save", "get", "list_unconsolidated", "mark_consolidated"):
        blocked = Mock(side_effect=AssertionError("Must not access memory storage"))
        monkeypatch.setattr(RawMemoryStore, method, blocked)
        store_methods.append(blocked)
    destination = tmp_path / "report.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--scenario", "all", "--output", str(destination)])
    assert script.main() == 0 and completion.call_count == 5
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert json.loads(destination.read_text()) == report
    assert [case["actual_operations"] for case in report["scenarios"]] == [[name] for name in script.SCENARIO_NAMES]
    assert all(case["matches_expected"] for case in report["scenarios"])
    assert destination.stat().st_mode & 0o777 == 0o600
    assert list(tmp_path.iterdir()) == [destination]
    for blocked in store_methods:
        blocked.assert_not_called()


def test_dry_run_prepares_all_inputs_but_never_calls_api(script, monkeypatch, capsys):
    completion = Mock(side_effect=AssertionError("No network in dry run"))
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--dry-run"])
    assert script.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] and len(report["scenarios"]) == 5
    for case in report["scenarios"]:
        assert case["input"] and case["estimated_input_tokens"] > 0
        assert case["result"] is None and case["matches_expected"] is None
    completion.assert_not_called()


def test_one_api_error_is_reported_safely_while_other_cases_still_run(script, monkeypatch, capsys):
    def reply(**options):
        memory = json.loads(options["messages"][1]["content"])["memories"][0]
        if memory["memory_id"] == "example-memory-2":
            raise litellm.Timeout(message="private provider message " + KEY, model="test", llm_provider="openai")
        return provider_reply(options)

    completion = Mock(side_effect=reply)
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py"])
    assert script.main() == 2 and completion.call_count == 5
    output = capsys.readouterr()
    cases = json.loads(output.out)["scenarios"]
    assert cases[1]["error"]["code"] == "model_call_failed"
    assert cases[1]["error"]["details"]["category"] == "timeout"
    assert all(case["result"] for index, case in enumerate(cases) if index != 1)
    assert KEY not in output.out and KEY not in output.err


@pytest.mark.parametrize("scenario,matched", [("ADD", False), ("SKIP", True)])
def test_empty_operations_remain_valid_and_model_judgment_is_not_forced(script, scenario, matched, monkeypatch, capsys):
    completion = Mock(side_effect=lambda **options: provider_reply(options, "EMPTY"))
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--scenario", scenario])
    assert script.main() == 0
    case = json.loads(capsys.readouterr().out)["scenarios"][0]
    assert case["actual_operations"] == [] and case["matches_expected"] == matched
    assert not case["result"]["has_changes"]


def test_incidental_sdk_console_output_goes_to_stderr(script, monkeypatch, capsys):
    def reply(**options):
        print("Mock provider console hint")
        return provider_reply(options)

    monkeypatch.setattr(litellm, "completion", Mock(side_effect=reply))
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--scenario", "ADD"])
    assert script.main() == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["scenarios"][0]["result"]
    assert "Mock provider console hint" in output.err


@pytest.mark.parametrize("kind", ["existing", "symlink", "missing-parent"])
def test_invalid_output_path_is_rejected_before_spending_api_request(script, kind, monkeypatch, tmp_path):
    destination = tmp_path / "report.json"
    if kind == "existing":
        destination.write_text("original")
    elif kind == "symlink":
        destination.symlink_to(tmp_path / "absent-target")
    else:
        destination = tmp_path / "absent-directory" / "report.json"
    settings = Mock(side_effect=AssertionError("Must reject before loading model"))
    monkeypatch.setattr(script, "load_settings", settings)
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--output", str(destination)])
    with pytest.raises(SystemExit) as caught:
        script.main()
    assert caught.value.code == 2
    settings.assert_not_called()
    if kind == "existing":
        assert destination.read_text() == "original"


def test_configuration_respects_model_window_before_sending_request(script, monkeypatch, capsys):
    completion = Mock(side_effect=lambda **options: provider_reply(options))
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(script, "load_settings", lambda **_: ("openai/test", "https://example.test", KEY, 10000, ReasoningSettings()))
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--scenario", "ADD", "--response-mode", "json_schema",
                                     "--max-output-tokens", "8192", "--timeout", "180"])
    assert script.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["budgets"]["max_output_tokens"] == 2500
    assert report["budgets"]["max_input_tokens"] + 2500 + 1024 == 10000
    assert completion.call_args.kwargs["max_tokens"] == 2500


def test_unusable_model_window_still_refuses_request(script, monkeypatch, capsys):
    completion = Mock(side_effect=lambda **options: provider_reply(options))
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(script, "load_settings", lambda **_: ("openai/test", "https://example.test", KEY, 4096, ReasoningSettings()))
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--scenario", "ADD"])
    assert script.main() == 2
    report = json.loads(capsys.readouterr().out)
    assert report["scenarios"][0]["error"]["code"] == "input_budget_exceeded"
    completion.assert_not_called()


def test_explicit_model_request_options_are_forwarded(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "load_settings", lambda **_: ("openai/test", "https://example.test", KEY, 64000, ReasoningSettings()))
    completion = Mock(side_effect=lambda **options: provider_reply(options))
    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr("sys.argv", ["inspect_consolidation.py", "--scenario", "ADD", "--response-mode", "json_schema",
                                     "--max-output-tokens", "8192", "--timeout", "180"])
    assert script.main() == 0
    options = completion.call_args.kwargs
    assert options["max_tokens"] == 8192 and options["timeout"] == 180
    assert options["response_format"]["type"] == "json_schema" and options["num_retries"] == 0
    assert json.loads(capsys.readouterr().out)["response_mode"] == "json_schema"
