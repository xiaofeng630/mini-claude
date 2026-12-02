"""Read-only LLM investigation with provenance gates and bounded tool cycles."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot.memory.extraction_agent import TaskBoundary, TrajectoryError, TrajectoryIndexer, TrajectoryTools
from repopilot.memory.extraction_agent.investigator import InvestigationConfig, MemoryInvestigationAgent
from repopilot.memory.loading import MEMORY_CONTEXT_MARKER
from test_trajectory_indexer import Journal


CONFIG = InvestigationConfig(max_rounds=12, max_tool_calls=10, max_total_tokens=200000, max_context_tokens=30000)


def tool(name, **arguments):
    defaults = {
        "list_events": {"offset": 0, "limit": 3}, "get_user_messages": {"offset": 0, "limit": 5},
        "search_events": {"query": "pytest", "fields": ["output"], "cursor": None, "limit": 3, "case_sensitive": True},
        "read_event": {"part": "input", "output_index": 0, "start": 0, "length": 512, "value_pointer": ""},
        "read_user_message": {"start": 0, "length": 512},
    }
    return {"decision": {"action": name, "arguments": {**defaults[name], **arguments}}}


def report(*findings, summary="Investigation report", questions=()):
    return {"decision": {"action": "report", "report": {
        "summary": summary, "potential_memories": list(findings), "open_questions": list(questions)}}}


def finding(event_id, evidence_id=None, *, kind="workflow", quote="", content="Potential reusable observation"):
    return {"kind": kind, "content": content, "event_ids": [event_id],
            "evidence_ids": [evidence_id] if evidence_id else [], "user_quote": quote,
            "verification_notes": "Only the recorded evidence was inspected; no command was rerun."}


class Model:
    def __init__(self, *decisions, usage=None):
        self.decisions, self.calls, self.usage = list(decisions), [], usage

    def query_json(self, messages, schema, **kwargs):
        self.calls.append((deepcopy(messages), deepcopy(schema), kwargs.copy()))
        decision = self.decisions.pop(0)
        if callable(decision):
            decision = decision(messages)
        if isinstance(decision, BaseException):
            raise decision
        if isinstance(decision, SimpleNamespace):
            return decision
        return SimpleNamespace(content=json.dumps(decision), usage=self.usage, finish_reason="stop")


def observation(messages):
    return json.loads(messages[-1]["content"])["result"]


@pytest.fixture
def journal(tmp_path):
    journal = Journal(tmp_path / "session.jsonl")
    journal.start("t1")
    journal.message({"role": "user", "content": "Task: Always preserve configuration files."})
    journal.add("state", status="running", current_task="Always preserve configuration files.", project_directory="/project", steps=0)
    return journal


def run(journal, model, config=CONFIG, task="t1", **kwargs):
    return MemoryInvestigationAgent(model, config).run(journal.write(), task, **kwargs)


def test_autonomous_multiround_loop_searches_reads_and_reports_long_evidence(journal):
    output = "x" * 100000 + "VERIFIED_TEST: 12 passed"
    command = "python - <<'PY'\n" + "source\n" * 10000 + "PY"
    journal.result(journal.call(arguments={"command": command, "progress": "Run tests"}),
                   {"returncode": 0, "output": output})
    observed = {}

    def search(messages):
        observed["listed"] = observation(messages)["items"][0]
        return tool("search_events", query="VERIFIED_TEST")

    def read(messages):
        match = observation(messages)["matches"][0]
        return tool("read_event", event_id=match["event_id"], part="output", value_pointer=match["value_pointer"],
                    start=match["match_start"], length=80)

    def finish(messages):
        read = observation(messages)
        observed["read"] = read
        seed = json.loads(messages[1]["content"])["confirmed_user_requests"][0]
        return report(finding(read["event_id"], read["evidence_id"]),
                      finding(seed["event_id"], seed["evidence_id"], kind="user_preference", quote="preserve configuration files"))

    def retain_bounded_findings(messages):
        assert json.loads(messages[-1]["content"])["evidence_backcheck_feedback"]["gaps"]
        return finish(messages[:-1])

    model = Model(tool("list_events"), search, read, finish, retain_bounded_findings)
    path = journal.write()
    before, files = path.read_bytes(), set(path.parent.iterdir())
    result = MemoryInvestigationAgent(model, CONFIG).run(path, "t1")
    assert result["status"] == "complete" and result["usage"]["tool_calls"] == 3
    assert observed["read"]["text"] == "VERIFIED_TEST: 12 passed"
    assert result["report"]["potential_memories"][0]["verification"] == "partial_evidence"
    assert result["report"]["potential_memories"][1]["verification"] == "evidence_read"
    read_audit = result["round_audit"][2]["tool"]
    assert read_audit["read_kind"] == "investigation"
    coordinate, = read_audit["evidence_coordinates"]
    assert coordinate["start"] == observed["read"]["start"]
    assert coordinate["next_start"] == observed["read"]["next_start"]
    assert "text" not in coordinate
    assert path.read_bytes() == before and files == set(path.parent.iterdir())
    assert all(len(message["content"]) < 20000 for messages, _, _ in model.calls for message in messages)
    assert all(call[2]["max_output_tokens"] <= CONFIG.max_output_tokens for call in model.calls)


def test_scope_isolated_same_step_and_reused_call_ids(journal):
    journal.result(journal.call("same", "cat FIRST_ONLY", step=1), {"output": "FIRST_PRIVATE", "returncode": 0})
    journal.start("t2")
    journal.message({"role": "user", "content": "Task: Second request"})
    journal.add("state", status="running", current_task="Second request", project_directory="/project")
    journal.result(journal.call("same", "cat SECOND_ONLY", step=1), {"output": "SECOND_PRIVATE", "returncode": 0})
    path = journal.write()
    other_id = TrajectoryTools(path, "t1").list_events()["items"][0]["event_id"]

    def failed_cross_task(messages):
        assert observation(messages)["error"] == "tool_request_failed"
        return tool("search_events", query="FIRST_PRIVATE")

    def no_foreign_matches(messages):
        assert observation(messages)["matches"] == []
        return report()

    model = Model(tool("list_events"), tool("read_event", event_id=other_id), failed_cross_task, no_foreign_matches)
    result = run(journal, model, task="t2")
    assert result["status"] == "complete" and result["task_id"] == "t2"
    # The forged ID is the model's own input, not out-of-task evidence.
    assert "FIRST_PRIVATE" not in json.dumps(model.calls[0][0])
    assert "SECOND_ONLY" in json.dumps(model.calls[1][0])
    assert result["tool_trace"][1]["status"] == "error"


def test_memory_context_is_excluded_and_unclassified_is_not_a_human_request(journal):
    journal.message({"role": "user", "content": MEMORY_CONTEXT_MARKER + "HISTORICAL_PREFERENCE_SENTINEL"})
    journal.message({"role": "user", "content": "UNCONFIRMED_SENTINEL: I prefer rewriting configs"})
    journal.message({"role": "user", "content": "Invalid response: bad. Give a nonempty answer or call one tool."})
    path = journal.write()
    users = TrajectoryTools(path, "t1").get_user_messages()["items"]
    history_id, unknown_id = users[1]["event_id"], users[2]["event_id"]

    def check_sources(messages):
        items = observation(messages)["items"]
        assert items[0]["preference_eligible"] and items[0]["source_class"] == "initial_task_request"
        assert "content" not in items[1] and not items[1]["preference_eligible"]
        assert items[2]["origin_hint"] == "unclassified" and not items[2]["preference_eligible"]
        assert "content" not in items[3]
        return tool("read_user_message", event_id=history_id)

    def read_unknown(messages):
        assert observation(messages)["error"] == "excluded_application_message"
        return tool("read_user_message", event_id=unknown_id)

    def invalid_preference(messages):
        item = observation(messages)
        assert not item["preference_eligible"]
        return report(finding(item["event_id"], item["evidence_id"], kind="user_preference", quote="I prefer rewriting configs"))

    repeated = report(finding(unknown_id, users[2]["evidence_id"], kind="user_preference", quote="I prefer rewriting configs"))
    model = Model(tool("get_user_messages"), check_sources, read_unknown, invalid_preference, repeated, repeated)
    result = MemoryInvestigationAgent(model, CONFIG).run(path, "t1")
    assert result["status"] == "incomplete" and not result["report"]["potential_memories"]
    assert result["report_validation"]["repairs"] == 2
    assert "HISTORICAL_PREFERENCE_SENTINEL" not in json.dumps(model.calls)
    with pytest.raises(TrajectoryError, match="cannot be attested"):
        MemoryInvestigationAgent(Model(), CONFIG).run(path, "t1", trusted_user_event_ids=[history_id])


def test_raw_task_text_without_initial_state_proof_does_not_confirm_user(tmp_path):
    journal = Journal(tmp_path / "unproven.jsonl")
    journal.start("t1")
    journal.message({"role": "user", "content": "Task: I prefer short reports"})
    agent = MemoryInvestigationAgent(Model(report()), CONFIG)
    initial = agent.preview(journal.write(), "t1")
    assert initial["confirmed_user_requests"] == [] and initial["user_source_counts"]["unconfirmed"] == 1
    assert agent.run(journal.path, "t1")["report"]["open_questions"]


def test_late_duplicate_task_wrapper_is_not_an_initial_user_request(journal):
    journal.message({"role": "user", "content": "Task: Always preserve configuration files."})
    preview = MemoryInvestigationAgent(None, CONFIG).preview(journal.write(), "t1")
    assert preview["user_source_counts"]["initial_task_request"] == 1
    assert preview["user_source_counts"]["unconfirmed"] == 1


def test_caller_can_attest_unknown_user_but_not_another_task(journal):
    journal.message({"role": "user", "content": "Use concise reports"})
    path = journal.write()
    message = TrajectoryTools(path, "t1").get_user_messages()["items"][-1]

    def finish(messages):
        seed = json.loads(messages[1]["content"])["confirmed_user_requests"][-1]
        assert seed["source_class"] == "caller_attested_user"
        return report(finding(seed["event_id"], seed["evidence_id"], kind="user_preference", quote="Use concise reports"))

    result = MemoryInvestigationAgent(Model(finish), CONFIG).run(path, "t1", trusted_user_event_ids=[message["event_id"]])
    assert result["status"] == "complete" and len(result["report"]["potential_memories"]) == 1
    with pytest.raises(TrajectoryError):
        MemoryInvestigationAgent(Model(), CONFIG).run(path, "t1", trusted_user_event_ids=["user:foreign"])


def test_project_wrapper_and_snapshot_request_are_correlated_with_initial_state(journal):
    journal.start("t2")
    prefix = [row["message"] for row in journal.records if row["type"] == "message"]
    request = "Use exact types"
    journal.add("context_update", messages=[*prefix, {"role": "user", "content": f"Project directory: /project\nTask: {request}"}])
    journal.add("state", status="running", current_task=request, project_directory="/project")
    preview = MemoryInvestigationAgent(None, CONFIG).preview(journal.write(), "t2")
    assert len(preview["confirmed_user_requests"]) == 1
    assert request in preview["confirmed_user_requests"][0]["text"]
    assert "Always preserve" not in json.dumps(preview)


def test_legacy_explicit_task_boundary_supported(journal):
    journal.records.pop(0)
    for row in journal.records:
        row.pop("task_id", None)
    boundary = TaskBoundary("session", "external", 1, len(journal.records))
    result = run(journal, Model(report()), task=boundary)
    assert result["status"] == "complete" and result["task_id"] == "external"


@pytest.mark.parametrize("config,expected,calls", [
    (replace(CONFIG, max_rounds=1), "round_budget_exhausted", 1),
    (replace(CONFIG, max_tool_calls=1), "tool_call_budget_exhausted", 2),
    (replace(CONFIG, max_tool_calls=0), "tool_call_budget_exhausted", 1),
    (replace(CONFIG, max_total_tokens=1), "total_token_budget_exhausted", 0),
    (replace(CONFIG, max_context_tokens=1), "context_budget_exhausted", 0),
])
def test_loop_and_token_budgets_always_return_incomplete(journal, config, expected, calls):
    model = Model(*[tool("list_events")] * 20)
    result = run(journal, model, config)
    assert result["status"] == "incomplete" and result["stop_reason"] == expected
    assert len(model.calls) == calls
    assert result["usage"]["tool_calls"] <= config.max_tool_calls


def test_unknown_usage_is_reserved_and_provider_overrun_cannot_claim_complete(journal):
    result = run(journal, Model(report()))
    assert result["usage"]["budget_charged_tokens"] > 0 and result["usage"]["usage_missing_calls"] == 1
    assert result["usage"]["reported_tokens"] == 0
    overrun = run(journal, Model(report(summary="I am done"), usage={"total_tokens": CONFIG.max_total_tokens + 1}))
    assert overrun["status"] == "incomplete" and overrun["stop_reason"] == "total_token_budget_exhausted"
    assert overrun["report"]["summary"] != "I am done"


def test_cumulative_token_budget_stops_without_relying_on_missing_usage(journal):
    model = Model(*[tool("get_user_messages")] * 30)
    config = replace(CONFIG, max_total_tokens=10000)
    result = run(journal, model, config)
    assert result["status"] == "incomplete" and result["stop_reason"] == "total_token_budget_exhausted"
    assert 0 < len(model.calls) < config.max_rounds
    assert result["usage"]["budget_charged_tokens"] <= config.max_total_tokens
    assert result["evidence_coverage"]["observed_event_count"] > 0


def test_provider_context_usage_cannot_be_silently_treated_as_small(journal):
    result = run(journal, Model(report(), usage={"prompt_tokens": 30000, "completion_tokens": 1, "total_tokens": 30001}))
    assert result["status"] == "incomplete" and result["stop_reason"] == "context_budget_exhausted"


def test_metadata_only_citations_do_not_claim_evidence_verified(journal):
    journal.result(journal.call())

    def finish(messages):
        item = observation(messages)["items"][0]
        return report(finding(item["event_id"], item["input_evidence_id"]))
    result = run(journal, Model(tool("list_events"), finish))
    assert result["status"] == "complete" and result["usage"]["rounds"] == 2
    assert result["report"]["potential_memories"][0]["verification"] == "reference_only"


def test_confirmed_request_can_finish_without_any_tool_reads(journal, monkeypatch):
    journal.result(journal.call(command="cat large.py"), {"output": "SOURCE_SECRET" * 10000})

    def no_event_read(*args, **kwargs):
        pytest.fail("A supplied original request needs no raw tool evidence")

    # Initial requests use read_event(part=user); only forbid raw tool reads.
    original = TrajectoryTools.read_event

    def scoped_read(self, event_id, **kwargs):
        if kwargs.get("part") != "user":
            no_event_read()
        return original(self, event_id, **kwargs)

    monkeypatch.setattr(TrajectoryTools, "read_event", scoped_read)

    def finish(messages):
        initial = json.loads(messages[1]["content"])
        user = initial["confirmed_user_requests"][0]
        assert "SOURCE_SECRET" not in json.dumps(messages)
        return report(finding(user["event_id"], user["evidence_id"], kind="user_preference",
                              quote="Always preserve configuration files."))

    model = Model(finish)
    result = run(journal, model)
    assert result["status"] == "complete"
    assert result["usage"]["rounds"] == 1 and result["usage"]["tool_calls"] == 0
    assert result["report"]["potential_memories"][0]["verification"] == "evidence_read"


def test_lightweight_index_can_finish_without_traversal_or_raw_read(journal):
    for step in range(30):
        journal.result(journal.call(str(step), command="cat source.py", step=step),
                       {"returncode": 0, "output": "UNNEEDED_SOURCE" * 1000})

    def finish(messages):
        page = observation(messages)
        assert page["total"] == 30 and page["next_offset"] == 2
        assert "UNNEEDED_SOURCE" not in json.dumps(messages)
        event = page["items"][0]
        candidate = finding(event["event_id"], event["input_evidence_id"],
                            content="source.py may be an entry point; this is an index-supported hypothesis.")
        candidate["verification_notes"] = "Only the target filename and recorded status were observed; contents unverified."
        return report(candidate)

    model = Model(tool("list_events", limit=2), finish)
    result = run(journal, model)
    assert result["status"] == "complete" and len(model.calls) == 2
    assert [entry["tool"] for entry in result["tool_trace"]] == ["list_events"]
    assert result["report"]["potential_memories"][0]["verification"] == "reference_only"


def test_routine_events_can_finish_with_empty_candidates(journal):
    journal.result(journal.call(command="pwd"), {"returncode": 0, "output": "/project"})

    def no_memory(messages):
        assert observation(messages)["items"][0]["command_summary"].startswith("pwd (")
        return report(summary="Routine successful command; no new durable knowledge or preferences.")

    model = Model(tool("list_events"), no_memory)
    result = run(journal, model)
    assert result["status"] == "complete" and result["report"]["potential_memories"] == []
    assert result["usage"]["tool_calls"] == 1 and len(model.calls) == 2


def test_search_snippet_can_support_candidate_without_raw_read(journal):
    journal.result(journal.call(command="pytest"),
                   {"returncode": 1, "output": "irrelevant\n" * 10000 + "CONFIG_HINT: tests require FEATURE_X=1"})

    def finish(messages):
        match = observation(messages)["matches"][0]
        assert "CONFIG_HINT" in match["snippet"]
        candidate = finding(match["event_id"], match["evidence_id"],
                            content="The recorded test output indicates FEATURE_X=1 is needed.")
        candidate["verification_notes"] = "Observed a search snippet in failed test output; no successful rerun recorded."
        return report(candidate)

    result = run(journal, Model(tool("search_events", query="CONFIG_HINT"), finish))
    assert result["status"] == "complete" and result["usage"]["tool_calls"] == 1
    assert result["report"]["potential_memories"][0]["verification"] == "partial_evidence"
    assert [entry["tool"] for entry in result["tool_trace"]] == ["search_events"]


def test_valuable_candidate_reads_only_missing_fact_and_then_finishes(journal):
    fact = "FACT: config defaults to readonly\n"
    gap = "." * 500 + "\n"
    journal.result(journal.call(arguments={"command": "pytest tests/test_config.py", "progress": "Validate configuration"}),
                   {"returncode": 0, "output": "noise\n" * 30000 + fact + gap + "PROOF: readonly default regression test passed"})

    def backcheck(messages):
        match = observation(messages)["matches"][0]
        assert "PROOF:" not in match["snippet"]
        # Read a bounded range around the promising fact to look for related
        # validation beyond the short search excerpt, not the entire output.
        return tool("read_event", event_id=match["event_id"], part="output",
                    value_pointer=match["value_pointer"], start=match["match_start"], length=650)

    def finish(messages):
        chunk = observation(messages)
        assert "PROOF: readonly default regression test passed" in chunk["text"]
        assert len(chunk["text"]) <= 650 and chunk["start"] > 100000
        return report(finding(chunk["event_id"], chunk["evidence_id"],
                              content="The recorded regression test confirms the readonly config default."))

    # Place the proof beyond the search excerpt, while leaving one small range
    # sufficient to retrieve it. No source/command body traversal is needed.
    def retain_bounded_finding(messages):
        assert json.loads(messages[-1]["content"])["evidence_backcheck_feedback"]["gaps"]
        return finish(messages[:-1])

    model = Model(tool("search_events", query="FACT:"), backcheck, finish, retain_bounded_finding)
    result = run(journal, model)
    assert result["status"] == "complete" and result["usage"]["tool_calls"] == 2
    assert [entry["tool"] for entry in result["tool_trace"]] == ["search_events", "read_event"]
    assert result["report"]["potential_memories"][0]["verification"] == "partial_evidence"


def test_progress_intent_without_result_returns_incomplete_not_verified_fact(journal):
    journal.call(arguments={"command": "pytest", "progress": "Verify every regression test passes"})

    def missing_result(messages):
        event = observation(messages)["items"][0]
        assert event["progress"] == "Verify every regression test passes"
        assert not event["output_evidence_ids"] and event["returncode"] is None
        decision = report(summary="Test validation was intended; no recorded result confirms it.",
                          questions=[f"Missing test result for {event['event_id']}; regression success is unconfirmed."])
        decision["decision"]["action"] = "report_incomplete"
        return decision

    model = Model(tool("list_events"), missing_result)
    result = run(journal, model)
    assert result["status"] == "incomplete" and result["stop_reason"] == "insufficient_evidence"
    assert result["report"]["potential_memories"] == [] and result["report"]["open_questions"]
    assert result["usage"]["tool_calls"] == 1 and len(model.calls) == 2


def test_incomplete_report_preserves_supported_candidates_but_rejects_fabricated_citations(journal):
    def finish(messages):
        user = json.loads(messages[1]["content"])["confirmed_user_requests"][0]
        decision = report(finding(user["event_id"], user["evidence_id"], kind="user_preference",
                                  quote="preserve configuration files"), questions=["No result establishes test success."])
        decision["decision"]["action"] = "report_incomplete"
        return decision

    result = run(journal, Model(finish))
    assert result["status"] == "incomplete" and len(result["report"]["potential_memories"]) == 1
    forged = report(finding("unobserved:event", "unobserved:evidence"))
    forged["decision"]["action"] = "report_incomplete"
    result = run(journal, Model(forged, forged, forged))
    assert result["status"] == "incomplete" and not result["report"]["potential_memories"]
    assert result["stop_reason"] == "report_evidence_validation_failed"


def test_remaining_budget_refreshed_each_round_and_warning_allows_early_report(journal):
    journal.result(journal.call())
    notices = []

    def decide(messages):
        notice = json.loads(messages[1]["content"])["remaining_budget"]
        notices.append(notice)
        assert len(messages) == 2 + 2 * (notice["request_round"] - 1)
        # One refreshed notice, rather than another accumulating history item.
        assert sum("remaining_budget" in message["content"] for message in messages) == 2  # prompt + task
        if notice["finish_soon"]:
            return report(summary="Enough index information; stop with one tool call still available.")
        return tool("list_events", limit=1)

    model = Model(decide, decide, decide)
    result = run(journal, model, replace(CONFIG, max_rounds=4, max_tool_calls=3))
    assert result["status"] == "complete" and result["usage"]["tool_calls"] == 2
    assert [notice["rounds_remaining"] for notice in notices] == [4, 3, 2]
    assert [notice["tool_calls_remaining"] for notice in notices] == [3, 2, 1]
    assert [notice["finish_soon"] for notice in notices] == [False, False, True]
    assert notices[0]["total_tokens_remaining"] == CONFIG.max_total_tokens
    assert all(a["total_tokens_remaining"] > b["total_tokens_remaining"] for a, b in zip(notices, notices[1:]))
    assert result["usage"]["budget_charged_tokens"] > CONFIG.max_total_tokens - notices[-1]["total_tokens_remaining"]


def test_low_token_budget_forces_an_incomplete_report(journal):
    baseline = run(journal, Model(report()))["usage"]["budget_charged_tokens"]

    def finish(messages):
        notice = json.loads(messages[1]["content"])["remaining_budget"]
        assert notice["finish_soon"] and notice["tool_calls_remaining"] == CONFIG.max_tool_calls
        assert notice["report_only"] is True
        return report()

    result = run(journal, Model(finish), replace(CONFIG, max_total_tokens=baseline + 512))
    assert result["status"] == "incomplete" and result["usage"]["tool_calls"] == 0
    assert result["stop_reason"] == "total_token_budget_exhausted"
    assert result["final_report"]["status"] == "generated"


def test_model_ignoring_finish_warning_still_hits_hard_incomplete_limit(journal):
    model = Model(tool("list_events"), tool("list_events"), tool("list_events"))
    result = run(journal, model, replace(CONFIG, max_tool_calls=2))
    notice = json.loads(model.calls[-1][0][1]["content"])["remaining_budget"]
    assert notice["finish_soon"] and notice["tool_calls_remaining"] == 0
    assert notice["report_only"] is True
    assert result["final_report"]["reason"] == "report_required_at_budget_limit"
    assert result["status"] == "incomplete" and result["stop_reason"] == "tool_call_budget_exhausted"
    assert len(model.calls) == 3 and result["usage"]["tool_calls"] == 2


def test_tool_interrupt_returns_explicit_incomplete(journal, monkeypatch):
    journal.result(journal.call())
    target_id = TrajectoryTools(journal.write(), "t1").list_events()["items"][0]["event_id"]
    original = TrajectoryTools.read_event

    def interrupt(self, event_id, **kwargs):
        if event_id == target_id:
            raise KeyboardInterrupt
        return original(self, event_id, **kwargs)
    monkeypatch.setattr(TrajectoryTools, "read_event", interrupt)
    result = run(journal, Model(tool("read_event", event_id=target_id)))
    assert result["status"] == "incomplete" and result["stop_reason"] == "interrupted"


def test_context_growth_stops_before_another_model_call(journal):
    journal.result(journal.call(), {"output": "x" * 20000, "returncode": 0})
    event_id = TrajectoryTools(journal.write(), "t1").list_events()["items"][0]["event_id"]
    model = Model(*[tool("read_event", event_id=event_id, part="output", value_pointer="/output", length=6500)] * 10)
    result = run(journal, model, replace(CONFIG, max_context_tokens=10000))
    assert result["status"] == "incomplete" and result["stop_reason"] == "context_budget_exhausted"
    assert 0 < len(model.calls) < 10


def test_oversized_tool_observation_returns_small_retry_hint(journal):
    journal.result(journal.call(), {"output": "x" * 10000, "returncode": 0})
    event_id = TrajectoryTools(journal.write(), "t1").list_events()["items"][0]["event_id"]

    def finish(messages):
        assert observation(messages)["error"] == "tool_response_too_large"
        assert "x" * 100 not in json.dumps(messages)
        return report(questions=["Output remains unread"])

    model = Model(tool("read_event", event_id=event_id, part="output", value_pointer="/output", length=6000), finish)
    result = run(journal, model, replace(CONFIG, max_tool_response_bytes=256))
    assert result["status"] == "complete" and result["tool_trace"][0]["result_bytes"] <= 256


@pytest.mark.parametrize("reply,reason", [
    (SimpleNamespace(content="not json", usage=None, finish_reason="stop"), "invalid_model_decision"),
    (SimpleNamespace(content="x" * 20000, usage=None, finish_reason="stop"), "invalid_model_decision"),
    (SimpleNamespace(content="{}", usage=None, finish_reason="length"), "model_output_truncated"),
    (SimpleNamespace(content="{}", usage=None, finish_reason="tool_calls"), "invalid_model_decision"),
    ({"decision": {"action": "bash", "arguments": {"command": "touch forbidden"}}}, "invalid_model_decision"),
])
def test_invalid_or_truncated_model_actions_never_execute_unregistered_tools(journal, reply, reason):
    result = run(journal, Model(reply), replace(CONFIG, max_decision_repairs=0))
    assert result["status"] != "complete" and result["stop_reason"] == reason
    assert result["usage"]["tool_calls"] == 0


def test_provider_exception_and_interrupt_are_bounded_and_sanitized(journal):
    error = RuntimeError("SECRET_KEY_AND_PROVIDER_BODY")
    error.usage = {"total_tokens": 42}
    result = run(journal, Model(error))
    assert result["status"] == "error" and result["usage"]["reported_tokens"] == 42
    assert "SECRET_KEY" not in json.dumps(result)
    interrupted = run(journal, Model(KeyboardInterrupt()))
    assert interrupted["status"] == "incomplete" and interrupted["stop_reason"] == "interrupted"


def test_request_diagnostics_preserve_round_timing_budget_and_safe_provider_reason(journal, monkeypatch):
    import repopilot.memory.extraction_agent.investigator as investigator
    clock = iter([100.0, 100.5, 200.0, 201.23456])
    monkeypatch.setattr(investigator, "perf_counter", lambda: next(clock))
    error = RuntimeError("Authorization: Bearer SHOULD_NEVER_APPEAR")
    error.status_code = 400
    error.body = {"error": {"message": "Kimi: response_format json_schema is not supported."},
                  "request": {"api_key": "SHOULD_NEVER_APPEAR", "messages": "FULL_PROMPT_SECRET"}}
    error.usage = {"total_tokens": 42}
    model = Model(tool("list_events"), error)
    result = run(journal, model)
    assert result["status"] == "error" and result["stop_reason"] == "model_request_failed"
    details = result["request_error"]
    assert details == {"exception_type": "RuntimeError", "http_status": 400, "round": 2,
                       "elapsed_seconds": 1.235, "is_timeout": False,
                       "description": "Kimi: response_format json_schema is not supported."}
    assert result["usage"]["rounds"] == 2 and result["usage"]["tool_calls"] == 1
    assert result["usage"]["reported_tokens"] == 42 and result["usage"]["budget_charged_tokens"] > 42
    assert result["usage"]["usage_missing_calls"] == 1
    assert len(model.calls) == 2
    assert all(call[2]["timeout_seconds"] == CONFIG.timeout_seconds and call[2]["response_mode"] == CONFIG.response_mode
               for call in model.calls)
    assert "SHOULD_NEVER_APPEAR" not in json.dumps(result) and "FULL_PROMPT_SECRET" not in json.dumps(result)


@pytest.mark.parametrize("status,expected_timeout", [(408, True), (504, True), (429, False), ("401", False),
                                                    (None, False), (999, False), (True, False)])
def test_request_diagnostics_http_status_and_timeout_detection(journal, status, expected_timeout):
    error = RuntimeError("Provider request was rejected")
    error.response = SimpleNamespace(status_code=status)
    result = run(journal, Model(error), replace(CONFIG, max_request_retries=0))
    details = result["request_error"]
    assert details["is_timeout"] is expected_timeout
    assert details["http_status"] == (int(status) if status in (408, 504, 429, "401") else None)
    assert details["elapsed_seconds"] >= 0 and details["round"] == 1


def test_wrapped_timeout_and_cycle_do_not_require_sdk_or_raw_request_inspection(journal):
    class ReadTimeout(Exception):
        pass

    class Response:
        status_code = 503

        @property
        def headers(self):
            raise AssertionError("Do not inspect response headers")

    cause = ReadTimeout("upstream timed out")
    error = RuntimeError("Upstream connection failed")
    error.__cause__ = cause
    cause.__cause__ = error
    error.response = Response()
    result = run(journal, Model(error), replace(CONFIG, max_request_retries=0))
    assert result["request_error"]["http_status"] == 503 and result["request_error"]["is_timeout"] is True
    direct = run(journal, Model(TimeoutError("Request deadline exceeded")))
    assert direct["request_error"]["is_timeout"] is True and direct["request_error"]["http_status"] is None


@pytest.mark.parametrize("variant", ["plain", "json", "python", "url", "lower_url", "headers", "bearer", "prompt"])
def test_diagnostics_redact_credentials_headers_and_complete_prompts(journal, variant):
    from urllib.parse import quote
    key = "dummy/key+credential=0123456789"

    def fail(messages):
        system_prompt = messages[0]["content"]
        if variant == "headers":
            message = "Rejected request; headers={'Authorization': 'Bearer OTHER_SHORT_KEY', 'X-Api-Key': 'OTHER_SHORT_KEY'}"
        elif variant == "bearer":
            message = "Rejected request; Bearer OTHER_SHORT_KEY"
        elif variant == "prompt":
            message = "Rejected request; full text " + json.dumps(system_prompt) + " followed by messages=" + json.dumps(messages)
        else:
            representations = {"plain": key, "json": json.dumps(key)[1:-1], "python": repr(key)[1:-1],
                               "url": quote(key, safe=""), "lower_url": quote(key, safe="").replace("%2F", "%2f").replace("%2B", "%2b").replace("%3D", "%3d")}
            message = "Unsupported response_format; credential " + representations[variant]
        return RuntimeError(message)

    model = Model(fail)
    model.api_key = key
    result = run(journal, model)
    encoded = json.dumps(result, ensure_ascii=False)
    assert result["request_error"]["exception_type"] == "RuntimeError"
    assert key not in encoded and quote(key, safe="") not in encoded
    assert "OTHER_SHORT_KEY" not in encoded and "Authorization" not in encoded
    assert model.calls[0][0][0]["content"] not in encoded
    assert "[REDACTED]" in result["request_error"]["description"] or "omitted" in result["request_error"]["description"]


def test_long_unicode_diagnostic_is_bounded_and_terminal_controls_are_removed(journal):
    error = RuntimeError("\x1b[31m参数不支持。\x00\n" * 400)
    description = run(journal, Model(error))["request_error"]["description"]
    assert len(description.encode("utf-8")) <= 512
    assert "参数不支持" in description and "\x1b" not in description and "\x00" not in description and "\n" not in description


def test_diagnostic_metadata_failures_do_not_replace_existing_error_status(journal):
    class MetadataError(Exception):
        def __str__(self):
            raise AssertionError("Do not render entire SDK exception")

        @property
        def status_code(self):
            raise ValueError("unsafe getter")

        @property
        def body(self):
            raise ValueError("unsafe getter")

        @property
        def response(self):
            raise ValueError("unsafe getter")

        @property
        def message(self):
            raise ValueError("unsafe getter")

    result = run(journal, Model(MetadataError("Readable connection failure")))
    assert result["status"] == "error" and result["stop_reason"] == "model_request_failed"
    assert result["request_error"]["description"] == "Readable connection failure"
    assert result["request_error"]["http_status"] is None


def test_live_cli_prints_safe_request_diagnostics_and_keeps_request_options(journal, monkeypatch, capsys):
    import litellm
    import repopilot.cli
    from repopilot.memory.extraction_agent.investigation_cli import main

    key = "dummy-cli-key-never-print"
    monkeypatch.setattr(repopilot.cli, "load_settings", lambda **_: (
        "kimi-test", "https://example.invalid/v1", key, 30000, repopilot.cli.ReasoningSettings()))
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        raise litellm.BadRequestError(message="Invalid request: response_format json_schema is unsupported; Authorization: Bearer " + key,
                                     model="kimi-test", llm_provider="openai")

    monkeypatch.setattr(litellm, "completion", completion)
    code = main([str(journal.write()), "--task", "t1"])
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert code == 2 and result["status"] == "error" and result["stop_reason"] == "model_request_failed"
    assert result["request_error"]["exception_type"] == "BadRequestError" and result["request_error"]["http_status"] == 400
    assert "response_format" in result["request_error"]["description"]
    assert "json_schema is unsupported" in result["request_error"]["description"]
    assert key not in output.out + output.err and "Authorization" not in output.out + output.err
    assert len(calls) == 1 and calls[0]["timeout"] == 60 and calls[0]["num_retries"] == 0
    assert calls[0]["response_format"]["type"] == "json_schema"


def test_successful_run_does_not_add_request_error_diagnostics(journal):
    assert "request_error" not in run(journal, Model(report()))


@pytest.mark.parametrize("pages,ranges,complete", [
    ([(4, 8), (0, 4)], [[0, 8]], True),
    ([(0, 5), (3, 8), (2, 4)], [[0, 8]], True),
    ([(0, 3), (4, 8), (0, 3)], [[0, 3], [4, 8]], False),
    ([(0, 8), (1, 2), (0, 8)], [[0, 8]], True),
])
def test_read_coverage_merges_only_observed_character_ranges(pages, ranges, complete):
    from repopilot.memory.extraction_agent.read_coverage import ReadCoverage

    coverage = ReadCoverage()
    for start, end in pages:
        is_complete = coverage.observe({"evidence_id": "root", "text": "字" * (end - start),
                                        "start": start, "total_chars": 8})
    coverage.observe({"evidence_id": "projected", "text": "字", "start": 0, "total_chars": 1})
    coverage.observe({"evidence_id": "root", "snippet": "untrusted projection"})
    assert is_complete is complete
    assert coverage.for_citations({"root", "projected"}) == {
        "root": {"total_chars": 8, "ranges": ranges},
        "projected": {"total_chars": 1, "ranges": [[0, 1]]},
    }


def test_cited_read_beyond_diagnostic_preview_reaches_converter(journal):
    from repopilot.memory.extraction_agent.investigator import _Investigation
    from repopilot.memory.extraction_agent.report_conversion import InvestigationReportConverter

    for number in range(60):
        journal.result(journal.call(str(number), command="pytest"), {"returncode": 0, "output": str(number)})
    path = journal.write()
    investigation = _Investigation(Model(), CONFIG, path, "t1", ())
    reads = []
    for event in investigation.tools._events:
        pair = [investigation.tools.read_event(event.event_id, part=part) for part in ("input", "output")]
        reads.append(pair)
        for item in pair:
            investigation._observe(item)
    input_read, output_read = max(reads, key=lambda pair: pair[1]["evidence_id"])
    item = finding(output_read["event_id"], output_read["evidence_id"])
    item["evidence_ids"].append(input_read["evidence_id"])
    assert investigation._validate_report(report(item)["decision"]["report"])["valid"]
    result = investigation._result("complete", "report_submitted")
    coverage = result["evidence_coverage"]
    assert coverage["read_evidence_count"] == 121
    assert len(coverage["read_evidence_ids"]) > 50
    assert set(coverage["read_ranges"]) == set(item["evidence_ids"])
    converted = InvestigationReportConverter().convert(result, path, "t1")
    assert converted.raw_memory.extraction.candidates[0].evidence_status == "verified"


def test_unknown_or_unseen_report_evidence_is_excluded(journal):
    forged = report(finding("tool:foreign", "evidence:foreign"))
    result = run(journal, Model(forged, forged, forged))
    assert result["status"] == "incomplete" and result["report"]["potential_memories"] == []
    assert "tool:foreign" not in json.dumps(result)


def test_preference_quote_must_have_been_read_from_confirmed_source(journal):
    def finish(messages):
        seed = json.loads(messages[1]["content"])["confirmed_user_requests"][0]
        return report(finding(seed["event_id"], seed["evidence_id"], kind="user_preference", quote="NEVER_SEEN_PREFERENCE"))
    result = run(journal, Model(finish, finish, finish))
    assert result["status"] == "incomplete" and not result["report"]["potential_memories"]


def test_tail_of_long_user_request_can_be_read_and_cited(journal):
    request = "Task: " + "context " * 1000 + "Prefer minimal config edits"
    journal.records[1]["message"]["content"] = request
    journal.records[2]["current_task"] = request.removeprefix("Task: ")

    def read_tail(messages):
        initial = json.loads(messages[1]["content"])["confirmed_user_requests"][0]
        assert initial["eof"] is False and "Prefer minimal" not in initial["text"]
        return tool("read_user_message", event_id=initial["event_id"], start=len(request) - len("Prefer minimal config edits"))

    def finish(messages):
        chunk = observation(messages)
        return report(finding(chunk["event_id"], chunk["evidence_id"], kind="user_preference", quote="Prefer minimal config edits"))
    result = run(journal, Model(read_tail, finish))
    assert result["status"] == "complete"
    assert result["report"]["potential_memories"][0]["verification"] == "partial_evidence"


def test_stale_log_tool_error_is_returned_without_leaking_exception(journal):
    journal.result(journal.call())
    path = journal.write()
    event_id = TrajectoryTools(path, "t1").list_events()["items"][0]["event_id"]

    def stale_read(messages):
        path.write_bytes(path.read_bytes().replace(b"cat src/main.py", b"cat BAD/main.py"))
        return tool("read_event", event_id=event_id)

    def finish(messages):
        assert observation(messages)["error"] == "tool_request_failed"
        return report(questions=["Evidence changed; inspect the original journal"])
    result = MemoryInvestigationAgent(Model(stale_read, finish), CONFIG).run(path, "t1")
    assert result["tool_trace"][0]["status"] == "error" and result["report"]["open_questions"]


def test_existing_litellm_structured_wrapper_is_used_without_native_coding_tools(journal, monkeypatch):
    from repopilot.model import LitellmModel
    import litellm
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(report()), tool_calls=None),
                                                        finish_reason="stop")], usage={"total_tokens": 10}, _hidden_params={})
    monkeypatch.setattr(litellm, "completion", completion)
    result = run(journal, LitellmModel("mock", "https://example.invalid", "private-key"))
    assert result["status"] == "complete" and len(calls) == 1
    assert calls[0]["num_retries"] == 0 and calls[0]["timeout"] == CONFIG.timeout_seconds
    assert "tools" not in calls[0] and calls[0]["response_format"]["type"] == "json_schema"
    assert "private-key" not in json.dumps(result)


def test_json_object_fallback_actually_includes_the_decision_contract(journal):
    model = Model(report())
    result = run(journal, model, replace(CONFIG, response_mode="json_object"))
    assert result["status"] == "complete"
    assert "Decision JSON Schema:" in model.calls[0][0][0]["content"]
    assert '"action"' in model.calls[0][0][0]["content"]
    assert model.calls[0][2]["response_mode"] == "json_object"


@pytest.mark.parametrize("options", [{"max_rounds": 0}, {"max_tool_calls": -1}, {"max_total_tokens": True},
                                     {"max_context_tokens": 0}, {"max_output_tokens": 0},
                                     {"max_tool_response_bytes": 1}, {"timeout_seconds": float("inf")},
                                     {"response_mode": "native"}])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        replace(CONFIG, **options)


def test_cli_dry_run_demo_budget_and_invalid_input(journal):
    journal.result(journal.call())
    path = journal.write()
    script = Path(__file__).resolve().parents[1] / "scripts" / "inspect_memory_agent.py"

    def invoke(*args):
        return subprocess.run([sys.executable, str(script), str(path), "--task", "t1", *args], capture_output=True, text=True)
    dry = invoke("--dry-run")
    assert dry.returncode == 0, dry.stderr
    assert json.loads(dry.stdout)["initial_view"]["confirmed_user_requests"]
    demo = invoke("--demo")
    assert demo.returncode == 0, demo.stderr
    assert json.loads(demo.stdout)["mode"] == "deterministic_demo"
    assert json.loads(demo.stdout)["usage"]["tool_calls"] == 3
    exhausted = invoke("--demo", "--max-rounds", "1")
    assert exhausted.returncode == 2 and json.loads(exhausted.stdout)["status"] == "incomplete"
    assert invoke("--dry-run", "--max-tool-response-bytes", "1").returncode == 2
    assert invoke("--dry-run", "--task", "foreign").returncode == 2
    path.write_text("BROKEN_SECRET_LOG\n")
    broken = invoke("--dry-run")
    assert broken.returncode == 2 and "BROKEN_SECRET_LOG" not in broken.stdout + broken.stderr
