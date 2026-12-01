"""The standalone investigator reserves stdout for exactly one JSON report."""

import builtins
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot.memory.extraction_agent.investigation_cli import _diagnostics_to_stderr, main
from repopilot.model import ReasoningSettings
from test_memory_investigator import journal, report


@pytest.mark.parametrize("failed", [False, True])
def test_noisy_live_request_keeps_stdout_json_and_diagnostics(journal, monkeypatch, capsys, failed):
    import litellm
    import repopilot.cli

    def settings(*, include_reasoning):
        assert include_reasoning
        print("MODEL_SETTINGS_NOTICE")
        return "kimi-test", "https://example.invalid/v1", "dummy-key-never-print", 30000, ReasoningSettings()

    # This handler captured stdout BEFORE main() redirects dependency prints.
    logger = logging.getLogger("memory_cli_test.noisy_provider")
    handler = logging.StreamHandler(sys.stdout)
    original_stream, original_level, original_propagate = handler.stream, logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        print("Give Feedback / Get Help: LiteLLM notice")
        print("LiteLLM.Info: If you need to debug this error, use litellm._turn_on_debug()")
        logger.info("PREBOUND_STDOUT_LOG")
        print("PROVIDER_STDERR_NOTICE", file=sys.stderr)
        if failed:
            raise litellm.BadRequestError("Unsupported response_format", model="kimi-test", llm_provider="openai")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(report()), tool_calls=None),
                                                        finish_reason="stop")])

    monkeypatch.setattr(repopilot.cli, "load_settings", settings)
    monkeypatch.setattr(litellm, "completion", completion)
    try:
        code = main([str(journal.write()), "--task", "t1"])
        captured = capsys.readouterr()
        result = json.loads(captured.out)  # Also rejects banners or a second object.
        assert isinstance(result, dict)
        assert code == (2 if failed else 0)
        assert result["status"] == ("error" if failed else "complete")
        assert result["stop_reason"] == ("model_request_failed" if failed else "report_submitted")
        assert result["usage"]["rounds"] == 1 and result["usage"]["budget_charged_tokens"] > 0
        if failed:
            diagnostic = result["request_error"]
            assert diagnostic["exception_type"] == "BadRequestError" and diagnostic["http_status"] == 400
            assert diagnostic["round"] == 1 and "Unsupported response_format" in diagnostic["description"]
        else:
            assert "request_error" not in result
        for text in ("MODEL_SETTINGS_NOTICE", "Give Feedback / Get Help", "LiteLLM.Info", "PREBOUND_STDOUT_LOG", "PROVIDER_STDERR_NOTICE"):
            assert text in captured.err and text not in captured.out
        assert "dummy-key-never-print" not in captured.out + captured.err
        assert len(calls) == 1 and calls[0]["timeout"] == 60 and calls[0]["num_retries"] == 0
        assert handler.stream is original_stream and sys.stdout is original_stream
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(original_level)
        logger.propagate = original_propagate


def test_output_guard_restores_streams_and_does_not_swallow_exceptions(capsys):
    original = sys.stdout
    with pytest.raises(RuntimeError, match="sentinel"):
        with _diagnostics_to_stderr():
            print("REDIRECTED_NOTICE")
            raise RuntimeError("sentinel")
    assert sys.stdout is original
    captured = capsys.readouterr()
    assert captured.out == "" and "REDIRECTED_NOTICE" in captured.err


@pytest.mark.parametrize("failure", ["server_recovered", "server_failed", "json_failed", "schema_failed"])
def test_recovery_and_protocol_failure_diagnostics_remain_one_json_object(journal, monkeypatch, capsys, failure):
    import litellm
    import repopilot.cli
    monkeypatch.setattr(repopilot.cli, "load_settings", lambda **_: (
        "kimi-test", "https://example.invalid/v1", "dummy-private-key", 30000, ReasoningSettings()))
    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", lambda _: None)
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        print("LiteLLM synthetic notice")
        if failure.startswith("server") and (len(calls) == 1 or failure == "server_failed"):
            raise litellm.InternalServerError("InternalServerError", model="kimi-test", llm_provider="openai")
        content = ("not JSON dummy-private-key" if failure == "json_failed" else
                   json.dumps({"action": "report", "summary": "dummy-private-key"}) if failure == "schema_failed" else
                   json.dumps(report()))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None),
                                                        finish_reason="stop")])

    monkeypatch.setattr(litellm, "completion", completion)
    code = main([str(journal.write()), "--task", "t1"])
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert len(calls) == 2 and result["usage"]["rounds"] == 2
    assert "LiteLLM synthetic notice" in captured.err and "dummy-private-key" not in captured.out + captured.err
    assert code == (0 if failure == "server_recovered" else 2)
    if failure == "server_recovered":
        assert result["status"] == "complete" and result["request_errors"][0]["http_status"] == 500
    else:
        assert result["status"] == "error"
        assert result["failure_stage"] == {"server_failed": "model_request", "json_failed": "json_parse",
                                             "schema_failed": "schema_validation"}[failure]


def test_setup_failure_still_emits_one_safe_json_object(journal, monkeypatch, capsys):
    import repopilot.cli

    def broken_settings(*, include_reasoning):
        assert include_reasoning
        print("SETUP_NOTICE")
        raise ValueError("PRIVATE_PROVIDER_OR_SETTINGS_BODY")

    monkeypatch.setattr(repopilot.cli, "load_settings", broken_settings)
    assert main([str(journal.write()), "--task", "t1"]) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"status": "error", "stop_reason": "investigation_setup_failed"}
    assert "SETUP_NOTICE" in captured.err and "ValueError" in captured.err
    assert "PRIVATE_PROVIDER_OR_SETTINGS_BODY" not in captured.out + captured.err


def test_lazy_dependency_import_notice_is_redirected(journal, monkeypatch, capsys):
    original_import = builtins.__import__

    def noisy_import(name, *args, **kwargs):
        if name == "investigator":
            print("LAZY_DEPENDENCY_IMPORT_NOTICE")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", noisy_import)
    assert main([str(journal.write()), "--task", "t1", "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "dry_run"
    assert "LAZY_DEPENDENCY_IMPORT_NOTICE" in captured.err


def test_script_import_notice_does_not_corrupt_redirected_report_file(journal):
    script = Path(__file__).resolve().parents[1] / "scripts" / "inspect_memory_agent.py"
    bootstrap = '''
import builtins, runpy, sys
original_import = builtins.__import__
def noisy_import(name, *args, **kwargs):
    if name == "repopilot.memory.extraction_agent.investigation_cli":
        print("SCRIPT_IMPORT_NOTICE")
    return original_import(name, *args, **kwargs)
builtins.__import__ = noisy_import
sys.argv = [sys.argv[1], sys.argv[2], "--task", "t1", "--demo"]
runpy.run_path(sys.argv[0], run_name="__main__")
'''
    output = journal.path.parent / "investigation.json"
    with output.open("w") as stream:
        process = subprocess.run([sys.executable, "-c", bootstrap, str(script), str(journal.write())],
                                 stdout=stream, stderr=subprocess.PIPE, text=True)
    assert process.returncode == 0, process.stderr
    assert json.loads(output.read_text())["status"] == "complete"
    assert "SCRIPT_IMPORT_NOTICE" in process.stderr
