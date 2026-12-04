import json
from types import SimpleNamespace

import pytest

from experiments.rolling_memory.__main__ import MockModel
from experiments.rolling_memory.extract import Budget, run
from experiments.rolling_memory.trajectory import prepare
from repopilot.memory.extraction_agent.models import TrajectoryError


@pytest.fixture
def journal(tmp_path):
    def make(*, output_size=24, archive=False, direct_result=True, extra_user="", interleave=False):
        path = tmp_path / "sessions" / "session.jsonl"
        path.parent.mkdir(exist_ok=True)
        records = []

        def add(kind, **fields):
            record_id = str(len(records) + 1)
            records.append({"id": record_id, "type": kind, "parent_id": records[-1]["id"] if records else None,
                            "session_id": "session", "task_id": "task", **fields})
            return record_id

        def message(role, content, **fields):
            return add("message", message={"role": role, "content": content, **fields})

        add("task_start")
        message("system", "OLD SYSTEM")
        message("user", "Task: Keep café output\n")
        add("state", status="running", current_task="Keep café output\n")
        if extra_user:
            message("user", extra_user)
        call = {"id": "cid", "type": "function", "function": {"name": "bash", "arguments": '{"command":"test"}'}}
        message("assistant", "Investigating", tool_calls=[call])
        add("tool_call", tool_call_id="cid", tool=call)
        if interleave:
            message("user", "An intervening user message")
        text = json.dumps({"returncode": 0, "output": 'é"\\\n' * output_size}, ensure_ascii=False)
        content = text
        archive_path = tmp_path / "tool-results" / "artifact" / ("a" * 32 + ".json")
        if archive:
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            archive_path.write_bytes(text.encode("utf-8"))
            content = json.dumps({"output_compacted": "limit", "output_file": str(archive_path), "output": "preview"})
            add("tool_output_limit", tool_call_id="cid", output_file=str(archive_path), original_chars=len(text))
        if direct_result:
            message("tool", content, tool_call_id="cid")
        else:
            add("context_update", messages=[record["message"] for record in records if record["type"] == "message"]
                + [{"role": "tool", "tool_call_id": "cid", "content": content}])
        add("state", status="submitted", summary="Final report")
        add("memory_pipeline", record={"summary": "AUDIT ONLY"})
        add("state", status="submitted", summary="Final report")
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return path, archive_path, text

    return make


def config(*, context=8192, segment=400, retries=0, response_mode="json_schema"):
    return Budget(context, segment, output=512, thinking=128, margin=128, retries=retries,
                  response_mode=response_mode)


def reply(**updates):
    data = {"summary": "Task report", "candidate_updates": [], "candidate_retractions": [], "thread_updates": []}
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=90, total_tokens=1090)
    return SimpleNamespace(content=json.dumps({**data, **updates}), finish_reason="stop", usage=usage,
                           reasoning_tokens=20)


class Model:
    def __init__(self, respond):
        self.respond = respond
        self.requests = []
        self.feedback = []

    def query_json(self, messages, schema, **options):
        envelope = json.loads(messages[1]["content"])
        state = envelope["rolling_state"]
        chunk = json.loads(messages[2]["content"])
        self.requests.append((state, chunk))
        self.feedback.append(envelope.get("validation_feedback"))
        return self.respond(state, chunk)


def finding(refs, *, kind="workflow", quote="", content="Preserve command output"):
    return {"id": "retain", "kind": kind, "content": content, "evidence_refs": refs,
            "user_quote": quote, "verification_notes": ""}


def test_keeps_complete_pairs_and_physical_order(journal):
    path, _, text = journal(interleave=True)
    trajectory = prepare(path, "task")
    assert [event.kind for event in trajectory.events] == [
        "message", "message", "tool_call", "message", "tool_result", "task_report"]
    call, result = trajectory.events[2], trajectory.events[4]
    assert result.call_evidence_id == call.evidence_id
    assert result.text == text
    assert trajectory.events[-1].text == "Final report"
    assert trajectory.events[0].preference_eligible
    assert not trajectory.events[3].preference_eligible
    data = run(trajectory, MockModel(), config(segment=920))
    assert data["status"] == "complete"
    assert any({call.evidence_id, result.evidence_id} <= {p["evidence_id"] for p in r["pages"]} for r in data["rounds"])
    assert data["statistics"]["read_coverage"] == 1


def test_keeps_unique_messages_from_an_append_only_snapshot(journal):
    path, _, text = journal(direct_result=False)
    trajectory = prepare(path, "task")
    tools = [event for event in trajectory.events if event.kind == "tool_result"]
    assert len(tools) == 1
    assert tools[0].source.pointer.startswith("/messages/")
    assert tools[0].text == text


def test_recovers_an_archive_and_never_uses_preview_as_original(journal):
    path, archive, text = journal(archive=True)
    trajectory = prepare(path, "task")
    output = next(event for event in trajectory.events if event.kind == "tool_result")
    assert output.text == text and output.complete and output.archive["path"] == str(archive)
    assert trajectory.describe()["source_complete"]
    archive.write_text("different")
    with pytest.raises(TrajectoryError, match="archive_length_mismatch"):
        prepare(path, "task")
    archive.unlink()
    with pytest.raises(TrajectoryError, match="archive_unavailable_or_invalid"):
        prepare(path, "task")


def test_pages_reconstruct_unicode_and_remain_within_context(journal):
    path, _, text = journal(output_size=2400)
    trajectory = prepare(path, "task")
    tool = next(event for event in trajectory.events if event.kind == "tool_result")
    model = Model(lambda *_: reply())
    budget = config(context=4000, segment=620, response_mode="json_object")
    data = run(trajectory, model, budget)
    assert data["status"] == "complete"
    ref = data["evidence"][tool.evidence_id]["ref"]
    pages = [p for _, chunk in model.requests for p in chunk["pages"] if p["ref"] == ref]
    assert len(pages) > 2 and "".join(page["text"] for page in pages) == text
    assert all("evidence_id" not in page and "event_id" not in page for page in pages)
    assert [(page["end"]) for page in pages[:-1]] == [page["start"] for page in pages[1:]]
    assert data["evidence_coverage"]["read_ranges"][tool.evidence_id]["ranges"] == [[0, len(text)]]
    for item in data["rounds"]:
        assert item["estimated_segment_tokens"] <= budget.segment
        assert item["attempts"][0]["estimated_input_tokens"] <= budget.input_limit
    stats = data["statistics"]
    calls = stats["model_calls"]
    assert stats["usage"]["body_output_tokens"] == {"reported_sum": 70 * calls, "reported_calls": calls}
    assert stats["usage"]["thinking_tokens"]["reported_sum"] == 20 * calls
    assert stats["usage"]["total_tokens"]["reported_sum"] == 1090 * calls
    assert stats["peak_actual_input_tokens"] == 1000


def test_cross_segment_problem_fix_verification_and_candidate_update(journal):
    path, _, _ = journal(output_size=600)
    trajectory = prepare(path, "task")
    call = next(event for event in trajectory.events if event.kind == "tool_call")
    result = next(event for event in trajectory.events if event.kind == "tool_result")
    call_ref, result_ref = "E003", "E004"
    thread = {"id": "problem", "problem": "Is output preserved?", "status": "open", "root_cause": "",
              "attempts": [{"approach": "Run the command", "validation": "unverified",
                            "evidence_refs": [call_ref]}], "evidence_refs": [call_ref]}

    def respond(state, chunk):
        pages = chunk["pages"]
        if any(page["ref"] == call_ref for page in pages):
            assert not any(page["ref"] == result_ref for page in pages)
            return reply(thread_updates=[thread], candidate_updates=[finding([call_ref])])
        if any(page["ref"] == result_ref and page["end"] == len(result.text) for page in pages):
            assert state["threads"]["problem"] == thread
            assert state["candidates"]["retain"]["evidence_refs"] == [call_ref]
            assert all(page["call_ref"] == call_ref for page in pages if page["ref"] == result_ref)
            refs = [call_ref, result_ref]
            resolved = {**thread, "root_cause": "Output storage needed inspection", "status": "resolved",
                        "evidence_refs": refs, "attempts": [{"approach": "Run the command",
                        "validation": "verified", "evidence_refs": refs}]}
            return reply(thread_updates=[resolved], candidate_updates=[finding(refs, content="Revised workflow")])
        return reply()

    data = run(trajectory, Model(respond), config())
    assert data["status"] == "complete"
    assert data["report"]["open_questions"] == []
    assert data["rolling_state"]["threads"]["problem"]["attempts"][0]["validation"] == "verified"
    candidate = data["report"]["potential_memories"][0]
    assert candidate["content"] == "Revised workflow"
    assert candidate["event_ids"] == [call.event_id] == [result.event_id]
    assert candidate["evidence_ids"] == [call.evidence_id, result.evidence_id]
    assert data["rolling_state"]["threads"]["problem"]["evidence_ids"] == candidate["evidence_ids"]
    assert data["candidate_validation"][0]["evidence_status"] == "verified"
    assert any(r["changes"]["questions_resolved"] == ["problem"] for r in data["rounds"])


@pytest.mark.parametrize(("ref", "reason"), [
    ("E005", "unread_evidence_reference"), ("E999", "unknown_evidence_reference"),
])
def test_invalid_evidence_discards_entire_update_and_retries_with_feedback(journal, ref, reason):
    path, _, _ = journal(output_size=100)
    trajectory = prepare(path, "task")
    model = Model(lambda *_: reply())
    good = finding(["E001"], kind="user_preference", quote="Keep café")
    model.respond = lambda *_: reply(candidate_updates=[
        good, {**finding([ref]), "id": "invalid"}]) if len(model.requests) == 1 else reply()
    data = run(trajectory, model, config(retries=1))
    assert data["status"] == "complete"
    assert model.requests[0] == model.requests[1]
    assert model.feedback[:2] == [None, {"reason": reason, "issues": [
        {"path": ["candidate_updates", 1, "evidence_refs", 0], "rule": reason}]}]
    first, second = data["rounds"][0]["attempts"]
    assert first["issues"] == model.feedback[1]["issues"]
    assert second["validation_feedback_sent"]
    assert second["estimated_input_tokens"] > first["estimated_input_tokens"]
    assert data["report"]["potential_memories"] == []


@pytest.mark.parametrize("raw, reason", [
    ('{"summary":"","summary":""}', "invalid_json"), ("[]", "schema_mismatch"), (None, "invalid_content_type")])
def test_failed_responses_count_as_delivered_but_not_processed(journal, raw, reason):
    path, _, _ = journal()
    response = SimpleNamespace(content=raw, finish_reason="stop")
    data = run(prepare(path, "task"), Model(lambda *_: response), config())
    assert data["status"] == "incomplete"
    assert data["rounds"][0]["attempts"][0]["reason"] == reason
    assert data["statistics"]["read_chars"] > 0 == data["statistics"]["processed_chars"]
    assert data["statistics"]["usage"]["total_tokens"]["reported_sum"] is None


def test_schema_feedback_repairs_response_without_echoing_model_values(journal):
    path, _, _ = journal(output_size=800)
    model = Model(lambda *_: reply())
    candidate = finding(["E001"], kind="user_preference", quote="Keep café")
    private_key, private_value = "sensitive-user-property", "sensitive-user-value"
    malformed = {**candidate, "content": [private_value], private_key: private_value}
    del malformed["verification_notes"]

    def respond(*_):
        if len(model.requests) == 1:
            return reply(candidate_updates=[malformed])
        if model.feedback[-1]:
            return reply(candidate_updates=[candidate])
        return reply()

    model.respond = respond
    cap = config(context=3500, segment=None, retries=1)
    data = run(prepare(path, "task"), model, cap)
    assert data["status"] == "complete"
    first, second = data["rounds"][0]["attempts"]
    assert first["reason"] == "schema_mismatch"
    assert {issue["rule"]: issue["path"] for issue in first["issues"]} == {
        "type": ["candidate_updates", 0, "content"],
        "additionalProperties": ["candidate_updates", 0, "[unknown_field]"],
        "required": ["candidate_updates", 0],
    }
    assert next(issue["missing_fields"] for issue in first["issues"] if issue["rule"] == "required") == [
        "verification_notes"]
    assert model.feedback[1] == {"reason": first["reason"], "issues": first["issues"]}
    assert model.requests[0] == model.requests[1]
    assert second["estimated_input_tokens"] <= cap.input_limit
    assert all(value not in json.dumps(data) and value not in json.dumps(model.feedback)
               for value in (private_key, private_value))
    assert data["candidate_validation"][0]["evidence_status"] == "user_stated"


def test_attempt_reference_error_has_specific_path_without_echoing_value(journal):
    path, _, _ = journal()
    invalid = "private-invalid-ref"
    thread = {"id": "problem", "problem": "Investigate", "status": "open", "root_cause": "",
              "attempts": [{"approach": "Check output", "validation": "unverified", "evidence_refs": [invalid]}],
              "evidence_refs": ["E001"]}
    data = run(prepare(path, "task"), Model(lambda *_: reply(thread_updates=[thread])), config())
    assert data["rounds"][0]["attempts"][0]["issues"] == [{
        "path": ["thread_updates", 0, "attempts", 0, "evidence_refs", 0], "rule": "unknown_evidence_reference"}]
    assert data["rolling_state"]["threads"] == {}
    assert invalid not in json.dumps(data)


def test_existing_ref_with_partial_tool_output_cannot_be_verified(journal):
    path, _, _ = journal(output_size=2000)
    trajectory = prepare(path, "task")

    def respond(state, chunk):
        if any(page["ref"] == "E004" for page in chunk["pages"]):
            if not state["candidates"]:
                return reply(candidate_updates=[finding(["E003", "E004"])])
            return SimpleNamespace(content=None, finish_reason="stop")
        return reply()

    data = run(trajectory, Model(respond), config())
    assert data["status"] == "incomplete"
    assert data["candidate_validation"][0]["gap"] == "incomplete_read_range"


def test_truncated_response_and_request_failure_are_counted(journal):
    path, _, _ = journal()
    response = reply()
    response.finish_reason = "length"
    model = Model(lambda *_: response)

    def respond(*_):
        if len(model.requests) == 1:
            raise TimeoutError()
        return response

    model.respond = respond
    data = run(prepare(path, "task"), model, config(retries=1))
    first, second = data["rounds"][0]["attempts"]
    assert first["error_type"] == "TimeoutError" and second["reason"] == "output_truncated"
    assert data["statistics"]["model_calls"] == 2
    assert data["statistics"]["usage"]["input_tokens"] == {"reported_sum": 1000, "reported_calls": 1}


def test_state_overflow_stops_explicitly_and_keeps_every_candidate(journal):
    path, _, _ = journal(output_size=600)
    trajectory = prepare(path, "task")
    candidates = [{**finding(["E001"], kind="user_preference", quote="Keep café", content=str(i) + "x" * 590),
                   "id": f"id{i}"} for i in range(15)]
    model = Model(lambda *_: reply(candidate_updates=candidates))
    data = run(trajectory, model, config(context=4100))
    assert data["stop_reason"] == "context_or_segment_budget_exhausted"
    assert data["statistics"]["model_calls"] == 1
    assert data["budget_stop"]["estimated_minimum_input_tokens"] > data["budget_stop"]["input_limit"]
    assert len(data["report"]["potential_memories"]) == len(candidates)
    assert {item["evidence_status"] for item in data["candidate_validation"]} == {"user_stated"}


def test_quote_from_unsent_user_tail_is_rejected(journal):
    path, _, _ = journal()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    request = ("x" * 3000) + "secret tail"
    records[2]["message"]["content"] = "Task: " + request
    records[3]["current_task"] = request
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    trajectory = prepare(path, "task")
    data = run(trajectory, Model(lambda *_: reply(
        candidate_updates=[finding(["E001"], kind="user_preference", quote="secret tail")])), config())
    assert data["rounds"][0]["attempts"][0]["reason"] == "user_quote_not_in_read_ranges"
    assert not data["report"]["potential_memories"]


def test_state_growth_reduces_the_next_available_page(journal):
    path, _, _ = journal(output_size=4000)
    trajectory = prepare(path, "task")
    cap = config(context=4200, segment=None)
    baseline = run(trajectory, Model(lambda *_: reply()), cap)
    candidate = finding(["E001"], kind="user_preference", quote="Keep café", content="x" * 600)
    model = Model(lambda state, _: reply() if state["candidates"] else reply(candidate_updates=[candidate]))
    grown = run(trajectory, model, cap)
    assert baseline["status"] == grown["status"] == "complete"
    assert grown["rounds"][1]["estimated_state_tokens"] > baseline["rounds"][1]["estimated_state_tokens"]
    assert grown["rounds"][1]["original_chars"] < baseline["rounds"][1]["original_chars"]
    assert grown["statistics"]["read_coverage"] == 1
    assert grown["evidence"] == baseline["evidence"]


def test_missing_optional_archive_is_visible_when_journal_has_exact_original(journal):
    path, archive, original = journal(archive=True)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record.get("message", {}).get("role") == "tool":
            record["message"]["content"] = original
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    archive.unlink()
    trajectory = prepare(path, "task")
    output = next(event for event in trajectory.events if event.kind == "tool_result")
    assert output.text == original and output.archive is None
    assert trajectory.describe()["source_complete"]
    assert trajectory.archives[0]["status"] == "archive_unavailable_or_invalid"


def _completed_with_threads(path):
    trajectory = prepare(path, "task")
    initial = finding(["E001"], kind="user_preference", quote="Keep café", content="Preserve café output.")
    early = {**finding(["E004"], content="Output is reportedly missing."), "id": "early"}
    mixed = {**finding(["E002", "E004"], content="Assistant inferred a diagnosis."), "id": "mixed"}
    thread = {"id": "output", "problem": "Output appeared to be missing", "status": "resolved",
              "root_cause": "It was not inspected after the command",
              "attempts": [
                  {"approach": "Read the recorded result", "validation": "verified", "evidence_refs": ["E004"]},
                  {"approach": "Guess a fix from the assistant message", "validation": "verified",
                   "evidence_refs": ["E002"]},
              ], "evidence_refs": ["E004"]}
    source_model = Model(lambda *_: reply(candidate_updates=[initial, early, mixed], thread_updates=[thread]))
    saved = run(trajectory, source_model, config(segment=None))
    assert saved["status"] == "complete"
    return trajectory, saved


def test_revalidate_pairs_original_read_input_without_changing_model_citation(journal):
    from experiments.rolling_memory.final import revalidate

    trajectory, saved = _completed_with_threads(journal()[0])
    result = revalidate(trajectory, saved)
    rows = {row["candidate_id"]: row for row in result["candidate_validation"]}
    call_id, result_id = (event.evidence_id for event in trajectory.events[2:4])
    assert rows["early"]["before"]["gap"] == "missing_tool_input"
    assert rows["early"]["after"]["evidence_status"] == "verified"
    assert rows["early"]["after"]["model_evidence_ids"] == [result_id]
    assert rows["early"]["after"]["auto_associations"] == [
        {"result_evidence_id": result_id, "input_evidence_id": call_id}]
    assert rows["mixed"]["after"]["gap"] == "non_tool_evidence"
    assert saved["rolling_state"]["candidates"]["early"]["evidence_ids"] == [result_id]


@pytest.mark.parametrize("coverage", ["unread", "partial"])
def test_auto_pair_requires_complete_delivered_call(journal, coverage):
    from experiments.rolling_memory.extract import _grade

    trajectory, saved = _completed_with_threads(journal()[0])
    catalog = {event.evidence_id: event for event in trajectory.events}
    call = trajectory.events[2]
    ranges = saved["evidence_coverage"]["read_ranges"].copy()
    del ranges[call.evidence_id]
    if coverage == "partial":
        ranges[call.evidence_id] = {"total_chars": len(call.text), "ranges": [[0, len(call.text) - 1]]}
    grade = _grade(saved["rolling_state"]["candidates"]["early"], catalog, ranges)
    assert grade["gap"] == "missing_tool_input"
    assert grade["auto_associations"] == []


class FinalModel:
    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    def query_json(self, messages, schema, **options):
        self.calls.append((messages, options))
        return self.respond(json.loads(messages[1]["content"]))


def test_final_request_uses_state_only_and_accounts_for_actual_usage(journal):
    from experiments.rolling_memory.final import finalize

    trajectory, saved = _completed_with_threads(journal()[0])
    before = json.dumps(saved)
    improved = {**finding(["E004"], content="When output looked missing, inspect the command result to verify it."),
                "id": "lesson"}

    def respond(state):
        thread = state["threads"]["output"]
        assert thread["status"] == "resolved" and thread["root_cause"]
        assert [attempt["evidence_status"] for attempt in thread["attempts"]] == ["verified", "unverified"]
        assert thread["attempts"][1]["validation"] == "unverified"
        assert thread["attempts"][1]["reported_validation"] == "verified"
        assert state["references"]["E004"]["call_ref"] == "E003"
        assert "returncode" not in json.dumps(state)
        assert "pages" not in state
        preference = {field: value for field, value in state["candidates"]["retain"].items()
                      if field != "evidence_status"}
        rejected = {**finding(["E002"], content="Assert an untested diagnosis."), "id": "unsupported"}
        duplicate = {**improved, "id": "duplicate"}
        return SimpleNamespace(content=json.dumps({"summary": "Synthesis",
            "potential_memories": [{**preference, "id": "retain"}, improved, rejected, duplicate]}),
            finish_reason="stop", usage=reply().usage, reasoning_tokens=20)

    model = FinalModel(respond)
    data = finalize(trajectory, saved, model, config())
    assert data["status"] == "complete"
    assert len(model.calls) == data["model_calls"] == 1
    assert json.dumps(saved) == before
    assert [item["content"] for item in data["report"]["potential_memories"]] == [
        "Preserve café output.", improved["content"]]
    assert [item["exclusion"] for item in data["candidate_validation"]] == [
        None, None, "insufficient_evidence", "duplicate_content"]
    assert data["request"]["thinking_tokens"] == 20
    combined = data["combined_statistics"]
    assert combined["model_calls"] == saved["statistics"]["model_calls"] + 1
    assert combined["usage"]["total_tokens"]["reported_sum"] == (
        saved["statistics"]["usage"]["total_tokens"]["reported_sum"] + 1090)


@pytest.mark.parametrize("tamper", ["missing_page", "scope", "rolling_incomplete", "coverage", "state"])
def test_final_rejects_inconsistent_saved_result_before_request(journal, tamper):
    from experiments.rolling_memory.final import finalize

    trajectory, saved = _completed_with_threads(journal()[0])
    if tamper == "missing_page":
        saved["rounds"][0]["pages"].pop(0)
    elif tamper == "scope":
        saved["trajectory"]["task_id"] = "foreign"
    elif tamper == "rolling_incomplete":
        saved["status"] = "incomplete"
    elif tamper == "coverage":
        saved["evidence_coverage"]["processed_ranges"].clear()
    else:
        saved["rolling_state"]["threads"]["output"]["evidence_ids"] = ["not-observed"]
    model = FinalModel(lambda _: pytest.fail("unexpected model request"))
    with pytest.raises(ValueError):
        finalize(trajectory, saved, model, config())
    assert not model.calls


def test_final_budget_and_invalid_response_have_no_retry(journal):
    from experiments.rolling_memory.final import finalize

    trajectory, saved = _completed_with_threads(journal()[0])
    model = FinalModel(lambda _: reply())
    blocked = finalize(trajectory, saved, model, config(context=800, retries=1))
    assert blocked["stop_reason"] == "final_context_budget_exhausted"
    assert blocked["combined_statistics"]["model_calls"] == saved["statistics"]["model_calls"]
    invalid = finalize(trajectory, saved, model, config(retries=1))
    assert invalid["stop_reason"] == "invalid_final_response"
    assert invalid["reason"] == "schema_mismatch"
    assert len(model.calls) == 1
    assert invalid["combined_statistics"]["model_calls"] == saved["statistics"]["model_calls"] + 1


def test_final_cannot_cite_a_read_reference_absent_from_its_input(journal):
    from experiments.rolling_memory.final import finalize

    trajectory, saved = _completed_with_threads(journal()[0])
    event = trajectory.events[-1]
    assert event.evidence_id in saved["evidence_coverage"]["read_ranges"]

    def respond(source):
        assert "E005" not in source["references"]
        return SimpleNamespace(content=json.dumps({"summary": "", "potential_memories": [finding(["E005"])]}),
                               finish_reason="stop")

    model = FinalModel(respond)
    final = finalize(trajectory, saved, model, config())
    assert final["stop_reason"] == "invalid_final_response"
    assert final["issues"][0]["path"] == ["potential_memories", 0, "evidence_refs", 0]
    assert final["reason"] == "unknown_evidence_reference"
    assert len(model.calls) == 1


def test_cli_full_run_adds_final_stage_and_saved_null_cannot_trigger_rolling(journal, monkeypatch, capsys):
    from experiments.rolling_memory import __main__ as cli

    path, _, _ = journal()
    args = ["--session", str(path), "--task-id", "task", "--mode", "mock"]
    assert cli.main(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["experiment_status"] == "complete"
    assert output["final"]["combined_statistics"]["model_calls"] == output["statistics"]["model_calls"] + 1

    saved = path.parent / "saved.json"
    saved.write_text("null")
    monkeypatch.setattr(cli, "run", lambda *_: pytest.fail("invalid saved result must never trigger rolling"))
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--from-result", str(saved)])
    assert error.value.code == 2
    assert "must be a JSON object" in capsys.readouterr().err
