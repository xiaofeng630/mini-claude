"""Read-only report conversion: original schemas, conservative evidence, isolation."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pytest

from repopilot.memory.extraction_agent import TaskBoundary, TrajectoryTools
from repopilot.memory.extraction_agent.journal import Journal as SourceJournal
from repopilot.memory.extraction_agent.report_conversion import InvestigationReportConverter, ReportConversionError
from repopilot.memory.extractor import _validate_evidence
from repopilot.memory.raw_store import RawMemoryStore, _decode
from repopilot.model import LitellmModel
from test_trajectory_indexer import Journal


WHEN = datetime(2026, 10, 29, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def prohibit_models_and_stores(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Conversion must not call models, extractors or Stores")
    monkeypatch.setattr(LitellmModel, "query_json", forbidden)
    monkeypatch.setattr(RawMemoryStore, "__init__", forbidden)


@pytest.fixture
def journal(tmp_path):
    source = Journal(tmp_path / "session.jsonl")
    source.start("t1")
    source.message({"role": "user", "content": "Task: Always preserve configuration files."})
    source.add("state", status="running", current_task="Always preserve configuration files.", steps=0)
    source.result(source.call(command="pytest"), {"returncode": 0, "output": "2 tests passed"})
    source.write()
    return source


def finding(event_ids, evidence_ids, verification="evidence_read", *, kind="workflow", content="A reusable scoped finding", quote=""):
    return {"kind": kind, "content": content, "event_ids": event_ids, "evidence_ids": evidence_ids,
            "verification": verification, "user_quote": quote, "verification_notes": "Recorded evidence only."}


def paired(tools, verification="evidence_read", **kwargs):
    event = tools.list_events()["items"][0]
    return finding([event["event_id"]], [event["input_evidence_id"], *event["output_evidence_ids"]], verification, **kwargs)


def result_for(tools, *findings, status="complete", read_ids=None):
    scope = {key: tools.overview()[key] for key in ("session_id", "task_id", "snapshot_id")}
    return {**scope, "status": status,
            "stop_reason": {"complete": "report_submitted", "incomplete": "insufficient_evidence", "error": "model_request_failed"}[status],
            "report": {"summary": "Task investigation summary.", "potential_memories": list(findings), "open_questions": []},
            "evidence_coverage": {"read_evidence_ids": read_ids if read_ids is not None else
                                  list(dict.fromkeys(key for item in findings for key in item["evidence_ids"]))}}


def convert(journal, data, task="t1", **kwargs):
    return InvestigationReportConverter().convert(data, journal.path, task, extracted_at=WHEN, **kwargs)


def with_observed_ranges(data, *pages):
    from repopilot.memory.extraction_agent.read_coverage import ReadCoverage

    coverage = ReadCoverage()
    for page in pages:
        coverage.observe(page)
    data["evidence_coverage"] = {"read_evidence_ids": list(coverage.values),
                                 "read_ranges": coverage.for_citations(set(coverage.values))}
    return data


def test_complete_pair_matches_legacy_schema_and_validator_without_writes(journal):
    tools = TrajectoryTools(journal.path, "t1")
    item = paired(tools)
    data = result_for(tools, item)
    original = deepcopy(data)
    before = {path: path.read_bytes() for path in journal.path.parent.iterdir()}
    result = convert(journal, data)
    assert result.status == "converted" and data == original
    assert {path: path.read_bytes() for path in journal.path.parent.iterdir()} == before
    raw = result.raw_memory
    assert (raw.session_id, raw.task_id) == ("session", "t1") and raw.consolidated_at is None
    assert _decode(asdict(raw)) == raw
    candidate, = raw.extraction.candidates
    assert candidate.evidence_status == "verified" and candidate.content == item["content"]
    source = SourceJournal(journal.path)
    events = {event.event_id: asdict(event) for event in source.rollout(source.boundary("t1")).events}
    _validate_evidence(asdict(candidate), events, set())
    assert [events[key]["kind"] for key in candidate.evidence_ids] == ["tool_call", "tool_result"]
    audit, = result.candidate_provenance
    assert audit["finding"] == item
    assert [entry["canonical_event_id"] for entry in audit["evidence_mapping"]] == candidate.evidence_ids
    assert all("source_ref" in entry for entry in audit["evidence_mapping"])


@pytest.mark.parametrize("level,coverage", [("reference_only", True), ("partial_evidence", True), ("evidence_read", False)])
def test_reference_partial_or_unconfirmed_reads_never_upgrade(journal, level, coverage):
    tools = TrajectoryTools(journal.path, "t1")
    item = paired(tools, level)
    result = convert(journal, result_for(tools, item, read_ids=None if coverage else []))
    candidate, = result.raw_memory.extraction.candidates
    assert result.status == "partial" and candidate.evidence_status == "unverified"
    assert candidate.content.endswith(item["content"]) and candidate.content.startswith("[unverified;")
    assert result.candidate_provenance[0]["finding"]["verification"] == level


@pytest.mark.parametrize("part", ["input", "output"])
def test_uncited_pair_is_never_added_for_verification(journal, part):
    tools = TrajectoryTools(journal.path, "t1")
    item = paired(tools)
    item["evidence_ids"] = item["evidence_ids"][:1] if part == "input" else item["evidence_ids"][1:]
    result = convert(journal, result_for(tools, item))
    candidate, = result.raw_memory.extraction.candidates
    assert candidate.evidence_status == "unverified" and len(candidate.evidence_ids) == 1
    assert result.candidate_provenance[0]["reason"] in ("verified_tool_evidence_required", "unlinked_verified_tool_result")


@pytest.mark.parametrize("payload", [
    {"output": "no execution metadata"}, {"returncode": 0, "output_truncated": True},
    {"returncode": 0, "output_compacted": True}, {"returncode": 0, "_rollout_filter": {}}, "not JSON",
])
def test_legacy_result_ineligibility_downgrades(journal, payload):
    journal.records[-1]["message"]["content"] = json.dumps(payload) if not isinstance(payload, str) else payload
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    result = convert(journal, result_for(tools, paired(tools)))
    assert result.raw_memory.extraction.candidates[0].evidence_status == "unverified"


def test_nonzero_exit_verifies_failure_without_claiming_success(journal):
    journal.records[-1]["message"]["content"] = json.dumps({"returncode": 1, "output": "Tests failed"})
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    result = convert(journal, result_for(tools, paired(tools, content="Under these conditions the recorded test failed.")))
    assert result.raw_memory.extraction.candidates[0].evidence_status == "verified"


@pytest.mark.parametrize("anomaly", ["finish", "orphan", "duplicate_result", "result_before_call"])
def test_anomalous_events_never_become_verified(journal, anomaly):
    call_record = next(record for record in journal.records if record["type"] == "tool_call")
    if anomaly == "finish":
        for record in journal.records:
            message = record.get("message", {})
            for call in message.get("tool_calls", []):
                call["function"]["name"] = "finish"
        call_record["tool"]["function"]["name"] = "finish"
    elif anomaly == "orphan":
        journal.records[-1].pop("tool_call_event_id")
        journal.records[-1]["message"]["tool_call_id"] = "unpaired"
    elif anomaly == "duplicate_result":
        journal.result(call_record, {"returncode": 0, "output": "Duplicate result"})
    else:
        journal.records.insert(3, journal.records.pop())
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    events = tools.list_events()["items"]
    item = finding([event["event_id"] for event in events],
                   [key for event in events for key in [event["input_evidence_id"], *event["output_evidence_ids"]] if key])
    result = convert(journal, result_for(tools, item))
    assert result.raw_memory.extraction.candidates[0].evidence_status == "unverified"


@pytest.mark.parametrize("pointer", ["/a~1b", "/a~1b/0", "/a~1b/0/~0key", "/sibling"])
def test_projected_json_refs_resolve_conservatively_without_copying_bodies(journal, pointer):
    journal.records[-1]["message"]["content"] = json.dumps({"returncode": 0, "a/b": [{"~key": "项目证据"}], "sibling": "other"})
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    event = tools.list_events()["items"][0]
    projected = tools.read_event(event["event_id"], part="output", value_pointer=pointer)
    item = finding([event["event_id"]], [projected["evidence_id"]])
    result = convert(journal, result_for(tools, item))
    assert result.candidate_provenance[0]["evidence_mapping"][0]["value_pointer"] == pointer
    assert result.raw_memory.extraction.candidates[0].evidence_status == "unverified"
    assert "项目证据" not in json.dumps(result.to_dict(), ensure_ascii=False)


def test_confirmed_original_user_maps_to_user_stated(journal):
    tools = TrajectoryTools(journal.path, "t1")
    user = tools.get_user_messages()["items"][0]
    item = finding([user["event_id"]], [user["evidence_id"]], kind="user_preference", quote="preserve configuration files")
    result = convert(journal, result_for(tools, item))
    assert result.raw_memory.extraction.candidates[0].evidence_status == "user_stated"
    assert result.candidate_provenance[0]["finding"]["user_quote"] == item["user_quote"]


@pytest.mark.parametrize("skip,expected", [(0, "user_stated"), (1, "unverified")])
def test_preference_quote_must_fit_in_a_contiguous_observed_range(journal, skip, expected):
    tools = TrajectoryTools(journal.path, "t1")
    user = tools.get_user_messages()["items"][0]
    quote = "preserve configuration"
    start = user["content"].index(quote)
    first = tools.read_user_message(user["event_id"], start=start, length=8)
    second = tools.read_user_message(user["event_id"], start=start + 8 + skip, length=len(quote) - 8 - skip)
    item = finding([user["event_id"]], [user["evidence_id"]], "partial_evidence", kind="user_preference", quote=quote)
    result = convert(journal, with_observed_ranges(result_for(tools, item), first, second))
    assert result.raw_memory.extraction.candidates[0].evidence_status == expected
    if skip:
        assert result.candidate_provenance[0]["reason"] == "user_quote_not_fully_read"


@pytest.mark.parametrize("case,expected", [
    ("full", "verified"), ("partial", "unverified"), ("unread", "unverified"), ("legacy", "unverified"),
    ("truncated", "unverified"), ("compacted", "unverified"), ("missing input", "unverified"),
    ("missing result", "unverified"), ("invalid ranges", "unverified"),
])
def test_projected_tool_evidence_requires_coverage_and_an_intact_explicit_pair(journal, case, expected):
    payload = {"returncode": 0, "output": "pytest observations"}
    if case in ("truncated", "compacted"):
        payload["output_" + case] = True
    journal.records[-1]["message"]["content"] = json.dumps(payload)
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    event = tools.list_events()["items"][0]["event_id"]
    command = tools.read_event(event, part="input")
    output = tools.read_event(event, part="output", value_pointer="/output", length=3 if case == "partial" else 100)
    citations = [command, output]
    if case == "missing input":
        citations.remove(command)
    elif case == "missing result":
        citations.remove(output)
    item = finding([event], [page["evidence_id"] for page in citations])
    data = result_for(tools, item)
    if case != "legacy":
        with_observed_ranges(data, *([command] if case == "unread" else citations))
    if case == "invalid ranges":
        data["evidence_coverage"]["read_ranges"][output["evidence_id"]]["ranges"] = [[0, 100]]
    result = convert(journal, data)
    assert result.raw_memory.extraction.candidates[0].evidence_status == expected
    if case in ("missing input", "missing result"):
        assert result.candidate_provenance[0]["evidence_gap"] == (
            "missing_tool_input" if case == "missing input" else "missing_tool_result")


def test_complete_projection_cannot_verify_a_result_against_a_different_call(journal):
    journal.result(journal.call("other", command="pytest"), {"returncode": 0, "output": "7 passed"})
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    first, second = [item["event_id"] for item in tools.list_events()["items"]]
    command = tools.read_event(first, part="input")
    output = tools.read_event(second, part="output", value_pointer="/output")
    item = finding([first, second], [command["evidence_id"], output["evidence_id"]])
    result = convert(journal, with_observed_ranges(result_for(tools, item), command, output))
    assert result.raw_memory.extraction.candidates[0].evidence_status == "unverified"
    assert result.candidate_provenance[0]["reason"] == "unlinked_verified_tool_result"


@pytest.mark.parametrize("case", ["unconfirmed_user", "invented_quote", "invented_evidence"])
def test_read_ranges_cannot_supply_missing_provenance_or_invented_references(journal, case):
    journal.message({"role": "user", "content": "Prefer short reports."})
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    users = tools.get_user_messages()["items"]
    user = users[-1] if case == "unconfirmed_user" else users[0]
    page = tools.read_user_message(user["event_id"])
    quote = "Prefer short reports." if case == "unconfirmed_user" else "preserve configuration"
    if case == "invented_quote":
        quote = "overwrite configuration"
    item = finding([user["event_id"]], [user["evidence_id"]], kind="user_preference", quote=quote)
    data = with_observed_ranges(result_for(tools, item), page)
    if case == "invented_evidence":
        invented = "evidence:" + "f" * 64
        item["evidence_ids"] = [invented]
        data["evidence_coverage"]["read_evidence_ids"].append(invented)
        data["evidence_coverage"]["read_ranges"][invented] = {"total_chars": len(page["text"]), "ranges": [[0, len(page["text"])]]}
    result = convert(journal, data)
    assert result.status == "rejected" and result.raw_memory is None


@pytest.mark.parametrize("content", ["I prefer overwriting configs", "[RepoPilot] user notice",
    "\nThe following is a summary of earlier conversation, not a new request.\nOld preference"])
def test_unconfirmed_or_generated_users_do_not_supply_preferences(journal, content):
    journal.message({"role": "user", "content": content})
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    user = tools.get_user_messages()["items"][-1]
    item = finding([user["event_id"]], [user["evidence_id"]], kind="user_preference", quote=content)
    result = convert(journal, result_for(tools, item))
    assert result.status == "rejected" and result.raw_memory is None
    assert result.candidate_provenance[0]["reason"] == "unconfirmed_user_preference"


def test_history_cannot_be_attested_and_real_unknown_user_needs_quote(journal):
    from repopilot.memory.loading import MEMORY_CONTEXT_MARKER
    journal.message({"role": "user", "content": MEMORY_CONTEXT_MARKER + "Always use old conventions"})
    journal.message({"role": "user", "content": "For future tasks, preserve config files."})
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    history, user = tools.get_user_messages()["items"][-2:]
    item = finding([history["event_id"]], [history["evidence_id"]], kind="user_preference", quote="Always use old conventions")
    assert convert(journal, result_for(tools, item)).raw_memory is None
    with pytest.raises(ValueError, match="cannot be attested"):
        convert(journal, result_for(tools, item), trusted_user_event_ids=[history["event_id"]])
    item = finding([user["event_id"]], [user["evidence_id"]], kind="user_preference", quote="preserve config files")
    result = convert(journal, result_for(tools, item), trusted_user_event_ids=[user["event_id"]])
    assert result.raw_memory.extraction.candidates[0].evidence_status == "user_stated"
    item["user_quote"] = "invented preference"
    assert convert(journal, result_for(tools, item), trusted_user_event_ids=[user["event_id"]]).raw_memory is None


def test_duplicates_never_merge_or_upgrade_the_first_candidate(journal):
    tools = TrajectoryTools(journal.path, "t1")
    first, second = paired(tools, "reference_only"), paired(tools)
    second["content"] = "  " + first["content"] + "  "
    result = convert(journal, result_for(tools, first, second))
    assert len(result.raw_memory.extraction.candidates) == 1
    assert result.raw_memory.extraction.candidates[0].evidence_status == "unverified"
    duplicate = result.candidate_provenance[1]
    assert duplicate["disposition"] == "duplicate" and duplicate["candidate_index"] == 0
    assert duplicate["finding"] == second


def test_empty_complete_report_differs_from_rejected_or_partial_conversion(journal):
    tools = TrajectoryTools(journal.path, "t1")
    empty = convert(journal, result_for(tools))
    assert empty.status == "empty" and empty.raw_memory.extraction.candidates == []
    assert _decode(asdict(empty.raw_memory)) == empty.raw_memory
    good, missing, unknown = paired(tools), paired(tools), paired(tools)
    missing["content"], missing["evidence_ids"] = "Missing evidence", []
    unknown["content"], unknown["evidence_ids"] = "Unknown evidence", ["evidence:foreign"]
    rejected = convert(journal, result_for(tools, missing))
    assert rejected.status == "rejected" and rejected.raw_memory is None
    assert rejected.candidate_provenance[0]["reason"] == "missing_evidence"
    result = convert(journal, result_for(tools, missing, good, unknown))
    assert result.status == "partial" and len(result.raw_memory.extraction.candidates) == 1
    assert [entry["disposition"] for entry in result.candidate_provenance] == ["skipped", "converted", "skipped"]


@pytest.mark.parametrize("status", ["incomplete", "error"])
def test_incomplete_and_error_never_produce_raw_memory(journal, status):
    tools = TrajectoryTools(journal.path, "t1")
    data = result_for(tools, paired(tools), status=status)
    data["report"]["open_questions"] = ["Important evidence is missing."]
    data["request_error"] = {"description": "PRIVATE_PROVIDER_DIAGNOSTIC"}
    result = convert(journal, data)
    assert result.status == status and result.raw_memory is None
    assert result.open_questions == data["report"]["open_questions"]
    assert result.candidate_provenance[0]["reason"] == "investigation_" + status
    assert "PRIVATE_PROVIDER_DIAGNOSTIC" not in json.dumps(result.to_dict())


def test_task_session_and_evidence_isolation_with_reused_call_and_step(journal):
    first = TrajectoryTools(journal.path, "t1")
    first_finding = paired(first)
    first_data = result_for(first, first_finding)
    journal.start("t2")
    journal.result(journal.call(command="pytest other.py", step=1), {"returncode": 0, "output": "SECOND_ONLY"})
    journal.write()
    second = TrajectoryTools(journal.path, "t2")
    result = convert(journal, result_for(second, first_finding), task="t2")
    assert result.raw_memory is None and result.candidate_provenance[0]["reason"] == "unknown_event_id"
    forged = paired(second)
    forged["evidence_ids"] = first_finding["evidence_ids"]
    result = convert(journal, result_for(second, forged), task="t2")
    assert result.raw_memory is None and result.candidate_provenance[0]["reason"] == "unknown_or_mismatched_evidence"
    with pytest.raises(ReportConversionError, match="scope_or_snapshot"):
        convert(journal, first_data, task="t2")
    for record in journal.records:
        record["session_id"] = "other_session"
    journal.write()
    with pytest.raises(ReportConversionError, match="scope_or_snapshot"):
        convert(journal, first_data)


def test_stale_snapshot_and_legacy_explicit_boundaries(journal):
    tools = TrajectoryTools(journal.path, "t1")
    data = result_for(tools, paired(tools))
    journal.records[-1]["message"]["content"] = '{"returncode":0,"output":"rewritten"}'
    journal.write()
    with pytest.raises(ReportConversionError, match="scope_or_snapshot"):
        convert(journal, data)
    journal.records.pop(0)
    for record in journal.records:
        record.pop("task_id", None)
    journal.write()
    boundary = TaskBoundary("session", "legacy", 1, len(journal.records))
    tools = TrajectoryTools(journal.path, boundary)
    assert convert(journal, result_for(tools, paired(tools)), task=boundary).raw_memory.task_id == "legacy"


def test_long_output_resolution_is_bounded_and_no_evidence_is_copied(journal):
    journal.records[-1]["message"]["content"] = json.dumps({"returncode": 0, "output": ["LONG_OUTPUT_SENTINEL" * 1000] * 100})
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    event = tools.list_events()["items"][0]
    tail = tools.read_event(event["event_id"], part="output", value_pointer="/output/99", length=10)
    item = finding([event["event_id"]], [tail["evidence_id"]], "partial_evidence")
    data = result_for(tools, item)
    result = InvestigationReportConverter(max_evidence_nodes=5).convert(data, journal.path, "t1")
    assert result.raw_memory is None and result.candidate_provenance[0]["reason"] == "evidence_resolution_limit"
    result = convert(journal, data)
    assert result.raw_memory.extraction.candidates[0].evidence_status == "unverified"
    assert len(json.dumps(result.to_dict())) < 10000 and "LONG_OUTPUT_SENTINEL" not in json.dumps(result.to_dict())


def test_long_bash_input_remains_in_journal_not_raw_memory(journal):
    command = "python - <<'PY'\n" + "print('LONG_SOURCE_SENTINEL')\n" * 10000 + "PY"
    arguments = json.dumps({"command": command, "progress": "Run a large script"})
    for record in journal.records:
        for call in record.get("message", {}).get("tool_calls", []):
            call["function"]["arguments"] = arguments
        if record["type"] == "tool_call":
            record["tool"]["function"]["arguments"] = arguments
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    result = convert(journal, result_for(tools, paired(tools, "reference_only")))
    assert result.raw_memory.extraction.candidates[0].evidence_status == "unverified"
    assert "LONG_SOURCE_SENTINEL" not in json.dumps(result.to_dict())
    assert len(json.dumps(result.to_dict())) < 10000


def test_root_references_resolve_before_scanning_large_json_objects(journal):
    arguments = json.dumps({"command": "pytest", "progress": "Validate", "metadata": list(range(10000))})
    for record in journal.records:
        for call in record.get("message", {}).get("tool_calls", []):
            call["function"]["arguments"] = arguments
        if record["type"] == "tool_call":
            record["tool"]["function"]["arguments"] = arguments
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    result = InvestigationReportConverter(max_evidence_nodes=2).convert(result_for(tools, paired(tools)), journal.path, "t1")
    assert result.raw_memory.extraction.candidates[0].evidence_status == "verified"


@pytest.mark.parametrize("change", [{"verification": "verified"}, {"content": " "}, {"kind": "invalid"},
                                    {"unexpected": "PRIVATE_PROMPT" * 10000}, {"event_ids": 5}])
def test_malformed_findings_do_not_echo_arbitrary_data(journal, change):
    tools = TrajectoryTools(journal.path, "t1")
    result = convert(journal, result_for(tools, {**paired(tools), **change}, read_ids=[]))
    assert result.status == "rejected" and result.raw_memory is None
    assert result.candidate_provenance[0]["finding"] is None
    assert "PRIVATE_PROMPT" not in json.dumps(result.to_dict())


def test_sensitive_reports_and_canonical_source_identifiers_fail_closed(journal):
    tools = TrajectoryTools(journal.path, "t1")
    with pytest.raises(ReportConversionError, match="sensitive_report"):
        convert(journal, result_for(tools, paired(tools, content="api_key=sk-" + "x" * 25)))
    data = result_for(tools, paired(tools, content="custom-sensitive-value"))
    with pytest.raises(ReportConversionError, match="sensitive_report"):
        InvestigationReportConverter(secrets=("custom-sensitive-value",)).convert(data, journal.path, "t1")
    journal.records[-1]["id"] = "sk-" + "x" * 25
    journal.write()
    tools = TrajectoryTools(journal.path, "t1")
    with pytest.raises(ReportConversionError, match="sensitive_source_identifier"):
        convert(journal, result_for(tools, paired(tools)))


def test_invalid_envelopes_and_inconsistent_success_fail_closed(journal):
    tools = TrajectoryTools(journal.path, "t1")
    data = result_for(tools)
    data["stop_reason"] = "total_token_budget_exhausted"
    with pytest.raises(ReportConversionError, match="inconsistent"):
        convert(journal, data)
    for invalid in (None, {}, {"status": "complete"}, result_for(tools) | {"report": []}):
        with pytest.raises(ReportConversionError, match="invalid_investigation"):
            convert(journal, invalid)


def test_actual_investigator_output_converts_without_loop_changes(journal):
    from repopilot.memory.extraction_agent.investigator import MemoryInvestigationAgent
    from test_memory_investigator import CONFIG, Model, finding as model_finding, observation, report, tool
    def finish(messages):
        user = json.loads(messages[1]["content"])["confirmed_user_requests"][0]
        event = observation(messages)["items"][0]
        return report(model_finding(user["event_id"], user["evidence_id"], kind="user_preference", quote="preserve configuration files",
                                    content="The original user requests preserving configuration files."),
                      model_finding(event["event_id"], event["input_evidence_id"], content="An index-supported workflow hypothesis."))
    data = MemoryInvestigationAgent(Model(tool("list_events"), finish), CONFIG).run(journal.path, "t1")
    result = convert(journal, data)
    assert result.status == "partial"
    assert [item.evidence_status for item in result.raw_memory.extraction.candidates] == ["user_stated", "unverified"]


def test_cli_previews_conversion_and_returns_safe_failures_without_writes(journal):
    tools = TrajectoryTools(journal.path, "t1")
    report_path = journal.path.parent / "report.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "convert_memory_report.py"
    def invoke(data=None):
        if data is not None:
            report_path.write_text(json.dumps(data))
        return subprocess.run([sys.executable, str(script), str(journal.path), "--report", str(report_path), "--task", "t1"],
                              capture_output=True, text=True)
    ok = invoke(result_for(tools, paired(tools)))
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["raw_memory"]["extraction"]["candidates"][0]["evidence_status"] == "verified"
    failed = invoke(result_for(tools, paired(tools), status="incomplete"))
    assert failed.returncode == 2 and json.loads(failed.stdout)["raw_memory"] is None
    rejected = invoke(result_for(tools, finding(["foreign"], ["foreign"])))
    assert rejected.returncode == 2 and json.loads(rejected.stdout)["status"] == "rejected"
    for text in ('{"PRIVATE_REPORT":', '{"status":"complete","status":"error"}', '{"value":NaN}', "x" * (2 * 1024 * 1024 + 1)):
        report_path.write_text(text)
        response = invoke()
        assert response.returncode == 2 and "PRIVATE_REPORT" not in response.stdout + response.stderr
    assert set(journal.path.parent.iterdir()) == {journal.path, report_path}
