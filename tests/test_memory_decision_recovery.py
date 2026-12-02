"""Regressions for real Kimi protocol drift and transient request failures."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from repopilot.memory.extraction_agent.decision_parser import DecisionError, parse_decision
from repopilot.memory.extraction_agent.investigation_protocol import DECISION_RESPONSE_SCHEMA, DECISION_SCHEMA
from test_memory_investigator import CONFIG, Model, finding, journal, observation, report, run, tool


def reply(content, finish="stop"):
    return SimpleNamespace(content=content, usage={"total_tokens": 100}, finish_reason=finish)


def server_error(status=500):
    error = RuntimeError("Upstream InternalServerError; Authorization: Bearer sk-secret-must-not-escape")
    error.status_code = status
    return error


@pytest.mark.parametrize("after_tool", [False, True])
def test_flattened_kimi_report_gets_one_fresh_validated_decision(journal, after_tool):
    journal.result(journal.call())
    # The synthetic live Kimi probe produced legal JSON with these root fields,
    # despite response_format json_schema/strict; it lacked the decision wrapper.
    flat = {"action": "report", "summary": "Synthetic report", "potential_memories": []}

    def corrected(messages):
        feedback = json.loads(messages[-1]["content"])["decision_format_feedback"]
        assert feedback["phase"] == "schema_validation" and feedback["round"] == (2 if after_tool else 1)
        assert any("decision" in issue.get("missing_fields", []) for issue in feedback["issues"])
        assert '"decision"' in messages[0]["content"] and "Decision JSON Schema:" in messages[0]["content"]
        assert json.dumps(flat) not in json.dumps(messages)  # Unvalidated output is never replayed.
        initial = json.loads(messages[1]["content"])
        assert initial["remaining_budget"]["request_round"] == (3 if after_tool else 2)
        return report()

    model = Model(*([tool("list_events")] if after_tool else []), flat, corrected)
    result = run(journal, model)
    assert result["status"] == "complete" and result["stop_reason"] == "report_submitted"
    assert result["usage"]["rounds"] == (3 if after_tool else 2)
    assert result["usage"]["tool_calls"] == int(after_tool)
    assert result["recovery"]["decision_repairs"] == 1
    assert len(result["decision_errors"]) == 1 and "decision_error" not in result


def test_repaired_tool_still_needs_valid_arguments_and_observed_evidence(journal):
    journal.result(journal.call())
    bad_tool = {"decision": {"action": "list_events", "arguments": {"limit": 3}}}

    def finish(messages):
        event = observation(messages)["items"][0]
        return report(finding(event["event_id"], event["input_evidence_id"]))

    result = run(journal, Model(bad_tool, tool("list_events"), finish))
    assert result["status"] == "complete" and result["usage"]["tool_calls"] == 1
    assert result["report"]["potential_memories"][0]["verification"] == "reference_only"
    assert result["decision_errors"][0]["issues"] == [
        {"path": ["decision", "arguments"], "keyword": "required", "missing_fields": ["offset"]}]


def test_one_json_repair_does_not_allow_fabricated_report_evidence(journal):
    forged = report(finding("tool:foreign", "evidence:foreign"))
    result = run(journal, Model(reply("not json"), forged, forged, forged))
    assert result["status"] == "incomplete" and result["stop_reason"] == "report_evidence_validation_failed"
    assert result["report"]["potential_memories"] == []
    assert result["recovery"]["decision_repairs"] == 1 and result["recovery"]["report_repairs"] == 2


@pytest.mark.parametrize("body,phase,reason", [
    ('{"action":"report","summary":"flat"}', "schema_validation", "schema_mismatch"),
    ('{"decision":{"action":"list_events","arguments":{"offset":0,"limit":21}}}', "schema_validation", "schema_mismatch"),
    ('{"decision":{"action":"bash","arguments":{"command":"SECRET_COMMAND"}}}', "schema_validation", "schema_mismatch"),
    ('{"decision":{},"decision":{}}', "json_parse", "non_strict_json"),
    ('{"decision":NaN}', "json_parse", "non_strict_json"),
    ('{"decision":', "json_parse", "json_syntax_error"),
    ('Here is JSON: {"decision":{}}', "json_parse", "json_syntax_error"),
    ('```json\n{}\n```\nextra SECRET_VALUE', "json_parse", "invalid_markdown_fence"),
    ('', "response_validation", "empty_content"),
    (None, "response_validation", "invalid_content_type"),
    ('x' * 16385, "response_validation", "response_too_large"),
    ('\ud800', "response_validation", "invalid_unicode"),
], ids=["flat_report", "limit", "unknown_tool", "duplicate_key", "nan", "truncated_json", "prose",
        "mixed_fence", "empty", "null", "oversized", "unicode"])
def test_parser_diagnostics_classify_failures_without_quoting_output(body, phase, reason):
    with pytest.raises(DecisionError) as caught:
        parse_decision(reply(body))
    details = caught.value.details
    assert details["phase"] == phase and details["reason"] == reason
    assert "SECRET" not in json.dumps(details)
    assert len(json.dumps(details)) < 1500
    if reason == "json_syntax_error":
        assert details["line"] >= 1 and details["column"] >= 1 and details["offset"] >= 0


def test_parser_nesting_failure_is_bounded_and_classified(monkeypatch):
    def too_deep(_):
        raise RecursionError
    monkeypatch.setattr("repopilot.memory.extraction_agent.decision_parser._strict_json", too_deep)
    with pytest.raises(DecisionError) as caught:
        parse_decision(reply("{}"))
    assert caught.value.details["phase"] == "json_parse" and caught.value.details["reason"] == "non_strict_json"


@pytest.mark.parametrize("finish", ["tool_calls", "content_filter", "Bearer SECRET_KEY"])
def test_unexpected_finish_never_executes_a_decision_or_leaks_finish_text(journal, finish):
    result = run(journal, Model(reply(json.dumps(tool("list_events")), finish)))
    assert result["status"] == "error" and result["usage"]["tool_calls"] == 0
    assert result["decision_error"]["reason"] == "unexpected_finish_reason"
    assert result["failure_stage"] == "response_validation" and "SECRET_KEY" not in json.dumps(result)


def test_truncated_empty_answer_remains_incomplete_without_repair(journal):
    model = Model(reply(None, "length"))
    result = run(journal, model)
    assert result["status"] == "incomplete" and result["stop_reason"] == "model_output_truncated"
    assert result["decision_error"]["reason"] == "output_truncated" and len(model.calls) == 1


def test_one_whole_json_fence_is_safe_but_still_passes_full_schema(journal):
    model = Model(reply("\n```json\n" + json.dumps(report()) + "\n```\n"))
    result = run(journal, model, replace(CONFIG, max_decision_repairs=0))
    assert result["status"] == "complete" and len(model.calls) == 1
    assert result["recovery"]["format_normalizations"] == 1
    with pytest.raises(DecisionError) as caught:
        parse_decision(reply('```json\n{"action":"report"}\n```'))
    assert caught.value.details["phase"] == "schema_validation"


def test_schema_diagnostics_never_render_unknown_property_names_values_or_prompts(journal):
    secret = "sk-custom-sensitive-key"
    data = tool("list_events")
    data["decision"]["arguments"][secret] = "Authorization: Bearer " + secret
    model = Model(data, data)
    model.api_key = secret
    result = run(journal, model)
    assert result["status"] == "error" and result["failure_stage"] == "schema_validation"
    assert result["decision_error"]["issues"] == [
        {"path": ["decision", "arguments"], "keyword": "additionalProperties"}]
    assert secret not in json.dumps(result) and model.calls[0][0][0]["content"] not in json.dumps(result)
    assert result["usage"]["rounds"] == 2 and result["usage"]["tool_calls"] == 0


def test_wire_schema_uses_mfjs_subset_while_local_schema_keeps_all_bounds():
    def walk(node):
        if isinstance(node, dict):
            assert not isinstance(node.get("type"), list)
            assert not set(node) & {"minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"}
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(DECISION_RESPONSE_SCHEMA)
    too_large = tool("list_events", limit=21)
    assert Draft202012Validator(DECISION_RESPONSE_SCHEMA).is_valid(too_large)
    assert not Draft202012Validator(DECISION_SCHEMA).is_valid(too_large)
    with pytest.raises(DecisionError):
        parse_decision(reply(json.dumps(too_large)))


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_transient_server_error_is_retried_once_and_accounted(journal, monkeypatch, status):
    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", lambda _: None)
    model = Model(server_error(status), report(), usage={"total_tokens": 150})
    result = run(journal, model)
    assert result["status"] == "complete" and len(model.calls) == result["usage"]["rounds"] == 2
    assert result["usage"]["reported_tokens"] == 150 and result["usage"]["usage_missing_calls"] == 1
    assert result["usage"]["budget_charged_tokens"] > 2 * CONFIG.max_output_tokens
    assert [entry["settlement_basis"] for entry in result["round_audit"]] == ["missing_usage", "partial_usage"]
    assert result["request_errors"][0]["http_status"] == status and "request_error" not in result
    assert result["recovery"]["request_retries"] == 1
    assert all(call[2]["timeout_seconds"] == CONFIG.timeout_seconds for call in model.calls)
    assert "sk-secret" not in json.dumps(result) and "Authorization" not in json.dumps(result)


def test_repeated_500_preserves_last_error_and_both_attempts(journal, monkeypatch):
    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", lambda _: None)
    model = Model(server_error(), server_error(), report())
    result = run(journal, model)
    assert result["status"] == "error" and result["stop_reason"] == "model_request_failed"
    assert result["request_error"]["round"] == 2 and result["request_error"]["http_status"] == 500
    assert result["failure_stage"] == "model_request" and len(result["request_errors"]) == 2
    assert len(model.calls) == 2 and result["usage"]["tool_calls"] == 0


def test_interrupt_during_retry_backoff_keeps_accounting_and_request_diagnostic(journal, monkeypatch):
    def interrupt(_):
        raise KeyboardInterrupt
    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", interrupt)
    model = Model(server_error(), report())
    result = run(journal, model)
    assert result["status"] == "incomplete" and result["stop_reason"] == "interrupted"
    assert result["request_error"]["http_status"] == 500 and len(model.calls) == 1
    assert result["usage"]["budget_charged_tokens"] > 0


@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 429, None])
def test_non_server_failures_are_not_blindly_retried(journal, status):
    model = Model(server_error(status), report())
    result = run(journal, model)
    assert result["status"] == "error" and len(model.calls) == 1
    assert result["request_error"]["http_status"] == status


@pytest.mark.parametrize("failure", ["request", "json", "schema"])
def test_recovery_cannot_escape_round_or_total_token_budget(journal, monkeypatch, failure):
    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", lambda _: None)
    bad = server_error() if failure == "request" else reply("not json") if failure == "json" else {"action": "report"}
    one = run(journal, Model(bad), replace(CONFIG, max_rounds=1))
    assert one["status"] != "complete" and one["usage"]["rounds"] == 1
    # Leave less than one further request after its first reserved/charged call.
    model = Model(bad, report())
    limited = run(journal, model, replace(CONFIG, max_total_tokens=one["usage"]["budget_charged_tokens"] + 127))
    assert limited["status"] == "incomplete" and limited["stop_reason"] == "total_token_budget_exhausted"
    assert len(model.calls) == limited["usage"]["rounds"] == 1
    assert limited["usage"]["budget_charged_tokens"] <= one["usage"]["budget_charged_tokens"] + 127


@pytest.mark.parametrize("field", ["max_request_retries", "max_decision_repairs"])
@pytest.mark.parametrize("value", [-1, 2, True, 1.0])
def test_recovery_configuration_is_strictly_bounded(field, value):
    with pytest.raises(ValueError):
        replace(CONFIG, **{field: value})
