"""Strict report citations, bounded regeneration and safe diagnostics; no live LLM."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from repopilot.memory.extraction_agent.investigator import _Investigation
from test_memory_investigator import CONFIG, Model, finding, journal, report, run, tool


def seed(messages):
    return json.loads(messages[1]["content"])["confirmed_user_requests"][0]


def preference(messages):
    user = seed(messages)
    return finding(user["event_id"], user["evidence_id"], kind="user_preference",
                   quote="preserve configuration files")


@pytest.fixture
def investigation(journal):
    journal.result(journal.call())
    return _Investigation(None, CONFIG, journal.write(), "t1", ())


@pytest.mark.parametrize("kind,verification", [("user_preference", "evidence_read"),
                                               ("workflow", "reference_only")])
def test_valid_report_keeps_original_citations_and_verification(investigation, kind, verification):
    if kind == "user_preference":
        candidate = preference(investigation.messages)
    else:
        event = investigation._dispatch("list_events", {"offset": 0, "limit": 1})["items"][0]
        investigation._observe(event)
        candidate = finding(event["event_id"], event["input_evidence_id"])
    original = deepcopy(candidate)
    result = investigation._validate_report(report(candidate)["decision"]["report"])
    assert result == {"valid": True, "rejected_candidate_count": 0, "errors": []}
    assert investigation.report["potential_memories"] == [{**original, "verification": verification}]
    assert candidate == original  # The host never patches model citations.


@pytest.mark.parametrize("field,value,reason", [
    ("event_ids", [], "missing_event_ids"),
    ("event_ids", ["tool:private-invalid-event"], "event_not_observed"),
    ("evidence_ids", ["evidence:private-invalid-evidence"], "evidence_not_observed"),
    ("evidence_ids", [], "missing_user_evidence"),
    ("user_quote", "PRIVATE_PARAPHRASE", "user_quote_not_observed"),
    ("user_quote", "  ", "empty_user_quote"),
])
def test_report_errors_identify_candidate_field_and_reason_without_values(investigation, field, value, reason):
    good = preference(investigation.messages)
    bad = {**good, field: value}
    result = investigation._validate_report(report(good, bad)["decision"]["report"])
    assert not result["valid"] and result["rejected_candidate_count"] == 1
    assert any(error["candidate_index"] == 1 and error["field"] == field and error["reason"] == reason
               for error in result["errors"])
    assert len(investigation.report["potential_memories"]) == 1
    assert "private" not in json.dumps(result) and "PRIVATE_PARAPHRASE" not in json.dumps(result)


def test_raw_source_record_id_is_not_a_public_event_id(investigation):
    user = seed(investigation.messages)
    candidate = finding(user["source_ref"]["event_id"], user["evidence_id"])
    result = investigation._validate_report(report(candidate)["decision"]["report"])
    assert {error["reason"] for error in result["errors"]} == {"event_not_observed", "evidence_event_mismatch"}


def test_known_evidence_must_belong_to_the_cited_event(investigation):
    event = investigation._dispatch("list_events", {"offset": 0, "limit": 1})["items"][0]
    investigation._observe(event)
    candidate = finding(seed(investigation.messages)["event_id"], event["input_evidence_id"])
    result = investigation._validate_report(report(candidate)["decision"]["report"])
    assert result["errors"] == [{"candidate_index": 0, "field": "evidence_ids",
                                 "reason": "evidence_event_mismatch", "indices": [0]}]


def test_preference_must_not_mix_tool_events_with_eligible_user_sources(investigation):
    event = investigation._dispatch("list_events", {"offset": 0, "limit": 1})["items"][0]
    investigation._observe(event)
    candidate = preference(investigation.messages)
    candidate["event_ids"].append(event["event_id"])
    candidate["evidence_ids"].append(event["input_evidence_id"])
    result = investigation._validate_report(report(candidate)["decision"]["report"])
    assert result["errors"] == [{"candidate_index": 0, "field": "event_ids",
                                 "reason": "user_source_not_eligible", "indices": [1]}]


def test_preference_quote_and_read_evidence_must_share_the_same_user_event(investigation):
    candidate = preference(investigation.messages)
    investigation.evidence[candidate["evidence_ids"][0]]["read"] = False
    result = investigation._validate_report(report(candidate)["decision"]["report"])
    assert result["errors"] == [{"candidate_index": 0, "field": "evidence_ids", "reason": "user_evidence_not_read"}]


def test_unread_tail_cannot_supply_an_exact_preference_quote(journal):
    request = "Task: " + "context " * 1000 + "Prefer minimal config edits"
    journal.records[1]["message"]["content"] = request
    journal.records[2]["current_task"] = request.removeprefix("Task: ")
    investigation = _Investigation(None, CONFIG, journal.write(), "t1", ())
    candidate = preference(investigation.messages)
    candidate["user_quote"] = "Prefer minimal config edits"
    result = investigation._validate_report(report(candidate)["decision"]["report"])
    assert result["errors"] == [{"candidate_index": 0, "field": "user_quote", "reason": "user_quote_not_observed"}]


def invalid_report(messages):
    candidate = preference(messages)
    candidate["user_quote"] = "PRIVATE_UNSEEN_QUOTE"
    return report(candidate)


@pytest.mark.parametrize("failures", [1, 2])
@pytest.mark.parametrize("field,reason", [("event_ids", "event_not_observed"),
                                         ("evidence_ids", "evidence_not_observed"),
                                         ("user_quote", "user_quote_not_observed")])
def test_two_round_one_tool_failure_can_regenerate_a_strictly_valid_report(journal, failures, field, reason):
    journal.result(journal.call())

    def invalid(messages):
        candidate = preference(messages)
        candidate[field] = "PRIVATE_UNSEEN_QUOTE" if field == "user_quote" else ["PRIVATE_BAD_ID"]
        return report(candidate)

    def repaired(messages):
        feedback = json.loads(messages[-1]["content"])["report_validation_feedback"]
        assert feedback["rejected_candidate_count"] == 1
        assert any(error["candidate_index"] == 0 and error["field"] == field and error["reason"] == reason
                   for error in feedback["errors"])
        assert "PRIVATE_" not in json.dumps(messages)  # No rejected report or bad ID is replayed.
        return report(preference(messages))

    model = Model(tool("list_events"), *[invalid] * failures, repaired)
    result = run(journal, model)
    assert result["status"] == "complete" and result["stop_reason"] == "report_submitted"
    assert result["usage"]["rounds"] == 2 + failures and result["usage"]["tool_calls"] == 1
    assert result["report_validation"]["status"] == "passed"
    assert result["report_validation"]["rejected_candidate_count"] == failures
    assert result["report_validation"]["repairs"] == result["recovery"]["report_repairs"] == failures
    assert len(result["report_validation"]["failures"]) == failures
    assert "failure_stage" not in result
    assert result["report"]["potential_memories"][0]["verification"] == "evidence_read"


def test_repeated_invalid_reports_stop_after_exactly_two_repairs(journal):
    model = Model(invalid_report, invalid_report, invalid_report, report())
    result = run(journal, model)
    assert result["status"] == "incomplete" and result["stop_reason"] == "report_evidence_validation_failed"
    assert result["failure_stage"] == "report_evidence_validation"
    assert result["report"]["potential_memories"] == []
    assert len(model.calls) == result["usage"]["rounds"] == 3 and len(model.decisions) == 1
    audit = result["report_validation"]
    assert audit["status"] == "failed" and audit["repairs"] == 2 and audit["rejected_candidate_count"] == 3
    assert audit["final_status"] == "incomplete" and len(audit["failures"]) == 3
    assert "PRIVATE_UNSEEN_QUOTE" not in json.dumps(result)


@pytest.mark.parametrize("budget", ["round", "total_tokens", "context"])
def test_report_repair_respects_existing_budgets_without_counting_unissued_requests(journal, budget, monkeypatch):
    if budget == "round":
        config = replace(CONFIG, max_rounds=1)
    elif budget == "total_tokens":
        baseline = run(journal, Model(invalid_report), replace(CONFIG, max_rounds=1))
        config = replace(CONFIG, max_total_tokens=baseline["usage"]["budget_charged_tokens"] + 128)
    else:
        from repopilot.memory.extraction_agent.investigation_protocol import REPORT_RESPONSE_SCHEMA
        monkeypatch.setattr(_Investigation, "_input_tokens",
                            lambda self, messages, schema: 2000 if schema is REPORT_RESPONSE_SCHEMA else 3000)
        config = replace(CONFIG, max_context_tokens=4000)
    model = Model(invalid_report, report())
    result = run(journal, model, config)
    assert result["status"] == "incomplete"
    assert result["stop_reason"] == {"round": "round_budget_exhausted", "total_tokens": "total_token_budget_exhausted",
                                     "context": "context_budget_exhausted"}[budget]
    assert len(model.calls) == 1 and result["report_validation"]["repairs"] == 0
    assert result["report_validation"]["rejected_candidate_count"] == 1


def test_repaired_incomplete_report_does_not_become_success(journal):
    incomplete = report(questions=["Missing essential evidence."])
    incomplete["decision"]["action"] = "report_incomplete"
    result = run(journal, Model(invalid_report, incomplete))
    assert result["status"] == "incomplete" and result["stop_reason"] == "insufficient_evidence"
    assert result["report_validation"]["status"] == "passed" and result["report_validation"]["repairs"] == 1


def test_report_feedback_cannot_be_used_as_new_evidence_or_a_tool_request(journal):
    result = run(journal, Model(invalid_report, tool("list_events")))
    assert result["status"] == "error" and result["usage"]["tool_calls"] == 0
    assert result["decision_error"]["reason"] == "report_required_after_evidence_failure"
    assert result["report_validation"]["repairs"] == 1


@pytest.mark.parametrize("first_part,gap", [("output", "missing_tool_input"), ("input", "missing_tool_result")])
def test_report_backcheck_can_read_and_cite_the_missing_half_of_a_tool_pair(journal, first_part, gap):
    from repopilot.memory.extraction_agent.report_conversion import InvestigationReportConverter
    from test_memory_investigator import observation

    journal.result(journal.call(command="pytest"), {"returncode": 0, "output": "2 passed"})
    other_part = "input" if first_part == "output" else "output"
    reads = []

    def first_read(messages):
        event = observation(messages)["items"][0]["event_id"]
        return tool("read_event", event_id=event, part=first_part, value_pointer="/output" if first_part == "output" else "")

    def submit(messages):
        reads.append(observation(messages))
        candidate = finding(reads[0]["event_id"])
        candidate["evidence_ids"] = [item["evidence_id"] for item in reads]
        return report(candidate)

    def fill_gap(messages):
        feedback = json.loads(messages[-1]["content"])["evidence_backcheck_feedback"]
        assert feedback["gaps"] == [{"candidate_index": 0, "reason": gap, "event_ids": [reads[0]["event_id"]]}]
        return tool("read_event", event_id=feedback["gaps"][0]["event_ids"][0], part=other_part,
                    value_pointer="/output" if other_part == "output" else "")

    result = run(journal, Model(tool("list_events"), first_read, submit, fill_gap, submit))
    assert result["status"] == "complete" and result["usage"]["tool_calls"] == 3
    assert result["evidence_backcheck"]["gaps"][0]["reason"] == gap
    assert result["round_audit"][2]["evidence_backcheck"] == result["evidence_backcheck"]
    read = result["round_audit"][3]
    assert read["phase"] == "evidence_backcheck" and read["tool"]["read_kind"] == "evidence_backcheck"
    assert read["tool"]["evidence_coordinates"][0]["part"] == other_part
    converted = InvestigationReportConverter().convert(result, journal.path, "t1")
    assert converted.raw_memory.extraction.candidates[0].evidence_status == "verified"


def test_report_backcheck_completes_a_quote_across_user_read_pages(journal):
    from repopilot.memory.extraction_agent.report_conversion import InvestigationReportConverter

    quote = "Always preserve configuration files."
    request = "Task: " + "x" * 500 + " " + quote + " " + "context " * 100
    journal.records[1]["message"]["content"] = request
    journal.records[2]["current_task"] = request.removeprefix("Task: ")

    def submit(messages):
        user = seed(messages)
        return report(finding(user["event_id"], user["evidence_id"], kind="user_preference", quote=quote))

    def fill_gap(messages):
        feedback = json.loads(messages[-1]["content"])["evidence_backcheck_feedback"]
        user = seed(messages)
        assert feedback["gaps"] == [{"candidate_index": 0, "reason": "user_quote_not_fully_read",
                                     "event_ids": [user["event_id"]]}]
        return tool("read_user_message", event_id=feedback["gaps"][0]["event_ids"][0], start=user["next_start"], length=40)

    result = run(journal, Model(submit, fill_gap, submit))
    assert result["status"] == "complete" and result["usage"]["tool_calls"] == 1
    assert result["report"]["potential_memories"][0]["verification"] == "partial_evidence"
    converted = InvestigationReportConverter().convert(result, journal.path, "t1")
    assert converted.raw_memory.extraction.candidates[0].evidence_status == "user_stated"


@pytest.mark.parametrize("budget", ["no_room", "resubmit"])
def test_incomplete_tool_pair_stays_weak_when_backcheck_cannot_complete(journal, budget):
    from repopilot.memory.extraction_agent.report_conversion import InvestigationReportConverter

    journal.result(journal.call())
    candidate = {}

    def read_input(messages):
        event = json.loads(messages[-1]["content"])["result"]["items"][0]
        return tool("read_event", event_id=event["event_id"])

    def submit(messages):
        read = json.loads(messages[-1]["content"])["result"]
        candidate.update(finding(read["event_id"], read["evidence_id"]))
        return report(candidate)

    def resubmit(messages):
        assert json.loads(messages[-1]["content"])["evidence_backcheck_feedback"]["gaps"]
        return report(candidate)

    config = replace(CONFIG, max_rounds=4 if budget == "no_room" else 6)
    model = Model(tool("list_events"), read_input, submit, resubmit)
    result = run(journal, model, config)
    assert result["status"] == "complete" and result["usage"]["tool_calls"] == 2
    assert len(model.calls) == (3 if budget == "no_room" else 4)
    converted = InvestigationReportConverter().convert(result, journal.path, "t1")
    assert converted.raw_memory.extraction.candidates[0].evidence_status == "unverified"


def test_interrupted_report_repair_is_accounted_without_losing_validation_history(journal):
    result = run(journal, Model(invalid_report, KeyboardInterrupt()))
    assert result["status"] == "incomplete" and result["stop_reason"] == "interrupted"
    assert result["usage"]["rounds"] == 2 and result["report_validation"]["repairs"] == 1
    assert len(result["report_validation"]["failures"]) == 1


@pytest.mark.parametrize("failure", ["request", "format"])
def test_request_and_format_retries_share_the_two_report_repair_requests(journal, monkeypatch, failure):
    from test_memory_decision_recovery import reply, server_error

    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", lambda _: None)
    bad = server_error() if failure == "request" else reply("not json")
    model = Model(invalid_report, bad, lambda messages: report(preference(messages)), report())
    result = run(journal, model)
    assert result["status"] == "complete" and len(model.calls) == 3
    assert result["recovery"]["report_repairs"] == 2
    assert result["recovery"]["request_retries" if failure == "request" else "decision_repairs"] == 1


@pytest.mark.parametrize("last_failure", ["request", "format"])
def test_last_report_repair_failure_keeps_its_cause_without_scheduling_a_third_request(journal, monkeypatch, last_failure):
    from test_memory_decision_recovery import reply, server_error

    waits = []
    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", waits.append)
    bad_format, bad_request = reply("not json"), server_error()
    failures = [bad_format, bad_request] if last_failure == "request" else [bad_request, bad_format]
    model = Model(invalid_report, *failures, report())
    result = run(journal, model)
    assert result["status"] == "error" and len(model.calls) == 3 and len(model.decisions) == 1
    assert result["stop_reason"] == ("model_request_failed" if last_failure == "request" else "invalid_model_decision")
    assert result["failure_stage"] == ("model_request" if last_failure == "request" else "json_parse")
    assert result["report_validation"]["repairs"] == 2 and result["report_validation"]["rejected_candidate_count"] == 1
    assert len(waits) == (0 if last_failure == "request" else 1)
