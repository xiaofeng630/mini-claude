"""Rollout reconstruction from actual checkpoints and deliberately incomplete journals."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot.agent import Agent, ModelCall, RunResult
from repopilot.context import ContextSettings
from repopilot.memory.loading import MEMORY_CONTEXT_MARKER
from repopilot.memory.rollout import RolloutFormatError, build_rollouts
from repopilot.model import ModelFormatError, SummaryReply, TextReply, parse_reply
from repopilot.session_log import make_event, read_events
from repopilot.tools import create_default_registry


class Journal:
    def __init__(self, path):
        self.path = path
        self.records = []

    def add(self, kind, **fields):
        event = make_event("session", kind, self.records[-1].get("id") if self.records else None, **fields)
        self.records.append(event)
        return event

    def message(self, role, content=None, **fields):
        return self.add("message", message={"role": role, "content": content, **fields})

    def state(self, task, status="running", **fields):
        return self.add("state", current_task=task, status=status, **fields)

    def build(self):
        self.path.write_text("\n".join(json.dumps(event) for event in self.records) + "\n", encoding="utf-8")
        return build_rollouts(self.path)


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "session.jsonl")


@pytest.fixture
def project(tmp_path, monkeypatch):
    project = tmp_path / "project"
    home = tmp_path / "home"
    project.mkdir()
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    return project


class Model:
    def __init__(self, *replies):
        self.registry = create_default_registry()
        self.replies = list(replies)
        self.inputs = []
        self.summaries = []

    def query(self, messages):
        self.inputs.append(deepcopy(messages))
        reply = self.replies.pop(0) if self.replies else TextReply(
            {"role": "assistant", "content": "Done"}, "Done")
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def summarize(self, source, window):
        self.summaries.append(source)
        return SummaryReply("Earlier investigation completed. Task: this is a summary, not a task.")


def call(identifier="call-1", tool_name="bash", **arguments):
    return parse_reply({"role": "assistant", "content": "Inspecting", "tool_calls": [{
        "id": identifier, "type": "function", "function": {
            "name": tool_name, "arguments": json.dumps(arguments or {"command": "pwd", "progress": "Inspect project"}),
        },
    }]})


def agent(project, model, **kwargs):
    environment = SimpleNamespace(cwd=project, execute=lambda command: SimpleNamespace(returncode=0, output="report"))
    return Agent(model, environment, **kwargs)


def trace(rollout):
    return [event for event in rollout.events if event.kind in {"message", "tool_call", "tool_result"}]


@pytest.mark.parametrize("alter_history", [False, True])
def test_memory_refresh_only_exposes_suffix_when_non_memory_history_is_unchanged(journal, alter_history):
    journal.message("system", "System rules")
    journal.message("user", "Task: First")
    journal.message("user", MEMORY_CONTEXT_MARKER + "Old index")
    journal.message("assistant", "First complete")
    journal.state("First", "submitted")
    snapshot = [
        {"role": "system", "content": "System rules"},
        {"role": "user", "content": "Task: First"},
        {"role": "assistant", "content": "First complete" if not alter_history else "Changed history"},
        {"role": "user", "content": "Task: Second"},
        {"role": "user", "content": MEMORY_CONTEXT_MARKER + "New index"},
    ]
    update = journal.add("context_update", messages=snapshot)
    journal.state("Second")
    _, second = journal.build()
    requests = [event for event in trace(second) if event.content == "Task: Second"]
    assert bool(requests) == (not alter_history)
    if requests:
        assert requests[0].source_event_id == update["id"]
        assert requests[0].source_pointer == "/messages/3"
        assert requests[0].provenance == "snapshot_append"
    else:
        assert any(issue.code == "original_messages_missing" for issue in second.issues)


def codes(rollout):
    return {issue.code for issue in rollout.issues}


def test_normal_actual_agent_task_and_read_only_deterministic_provenance(project):
    path = project / "session.jsonl"
    agent(project, Model()).run("Explain", output=path)
    original = path.read_bytes()
    first = build_rollouts(path)
    assert first == build_rollouts(path)
    assert path.read_bytes() == original
    rollout, = first
    assert rollout.session_id == path.stem and rollout.task == "Explain"
    assert rollout.status == "submitted" and rollout.final_summary == "Done"
    assert rollout.error is None and not rollout.issues
    assert [(event.role, event.content) for event in trace(rollout)][1:] == [
        ("user", f"Project directory: {project}\nTask: Explain"), ("assistant", "Done")]
    records = read_events(path)
    for event in rollout.events:
        assert records[event.source_line - 1]["id"] == event.source_event_id
    assert next(event for event in trace(rollout) if event.role == "assistant").step == 1


def test_multiple_actual_steps_deduplicate_call_records_and_link_results(project):
    path = project / "session.jsonl"
    agent(project, Model(call("a"), call("b"))).run("Inspect", output=path)
    rollout, = build_rollouts(path)
    calls = [event for event in trace(rollout) if event.kind == "tool_call"]
    results = [event for event in trace(rollout) if event.kind == "tool_result"]
    assert len(calls) == len(results) == 2
    assert [event.step for event in calls] == [1, 2]
    assert [event.call_event_id for event in results] == [event.event_id for event in calls]
    assert [event.tool_name for event in results] == ["bash", "bash"]
    assert len({event.event_id for event in rollout.events}) == len(rollout.events)
    assert len({event.source_event_id for event in rollout.events}) < len(rollout.events)
    assert not rollout.issues


def test_tool_results_match_ids_instead_of_position(journal):
    journal.message("user", "Task: Inspect")
    for identifier, name in (("a", "first"), ("b", "second")):
        journal.add("message", message={"role": "assistant", "tool_calls": [{
            "id": identifier, "function": {"name": name, "arguments": "{}"}}]})
    journal.message("tool", "B", tool_call_id="b")
    journal.message("tool", "A", tool_call_id="a")
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    results = [event for event in trace(rollout) if event.kind == "tool_result"]
    assert [(event.content, event.tool_name) for event in results] == [("B", "second"), ("A", "first")]
    assert all(event.call_event_id is not None for event in results)
    assert all(event.step is None for event in results)


def test_explicit_record_links_disambiguate_reused_ids(journal):
    journal.message("user", "Task: Inspect")
    references = []
    for name in ("first", "second"):
        journal.add("message", message={"role": "assistant", "tool_calls": [{
            "id": "reused", "function": {"name": name, "arguments": "{}"}}]})
        references.append(journal.add("tool_call", tool_call_id="reused"))
    for reference in references:
        journal.add("message", message={"role": "tool", "tool_call_id": "reused", "content": "ok"},
                    tool_call_event_id=reference["id"])
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert [e.tool_name for e in rollout.events if e.kind == "tool_result"] == ["first", "second"]
    assert not rollout.issues


def test_legacy_action_only_calls_are_preserved(journal):
    journal.message("user", "Task: Inspect")
    journal.message("assistant")
    record = journal.add("tool_call", tool_call_id="legacy", action={"name": "bash", "command": "pwd"})
    journal.add("message", message={"role": "tool", "tool_call_id": "legacy", "content": "report"},
                tool_call_event_id=record["id"])
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    tool = next(e for e in rollout.events if e.kind == "tool_call")
    assert tool.tool_name == "bash" and json.loads(tool.content) == {"command": "pwd"}
    assert next(e for e in rollout.events if e.kind == "tool_result").call_event_id == tool.event_id


def test_several_tasks_including_repeated_text_are_separate(project):
    path = project / "session.jsonl"
    runner = agent(project, Model())
    for task in ("First", "Second", "Second"):
        runner.run(task, output=path)
    rollouts = build_rollouts(path)
    assert [r.task for r in rollouts] == ["First", "Second", "Second"]
    assert all(r.status == "submitted" and not r.issues for r in rollouts)
    assert len({r.task_id for r in rollouts}) == 3
    assert all(len([e for e in trace(r) if e.role == "user"]) == 1 for r in rollouts)


def test_prompt_refresh_recovers_new_task_saved_only_in_context_update(project):
    path = project / "session.jsonl"
    instructions = project / "AGENTS.md"
    instructions.write_text("Old rule")
    runner = agent(project, Model())
    runner.run("First", output=path)
    instructions.write_text("Changed rule")
    runner.run("Second", output=path)
    records = read_events(path)
    assert not any(e["type"] == "message" and e["message"].get("content") == "Task: Second" for e in records)
    first, second = build_rollouts(path)
    assert [first.task, second.task] == ["First", "Second"]
    recovered = next(e for e in second.events if e.role == "user")
    assert recovered.content == "Task: Second" and recovered.provenance == "snapshot_append"
    assert recovered.source_pointer.startswith("/messages/")
    assert not second.issues


def test_skill_expiry_context_refresh_does_not_duplicate_old_results(project):
    path = project / "session.jsonl"
    skill = project / ".repopilot/skills/review/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: review\ndescription: Review files\n---\nInspect carefully")
    runner = agent(project, Model(call("load", "load_skill", name="review")))
    runner.run("Review", output=path)
    runner.run("Next", output=path)
    first, second = build_rollouts(path)
    assert [first.task, second.task] == ["Review", "Next"]
    assert len([e for e in first.events if e.kind == "tool_result"]) == 1
    assert not any(e.kind == "tool_result" for e in second.events)
    assert all(not r.issues for r in (first, second))


def test_actual_tool_limit_microcompaction_and_summary_keep_original_evidence(project):
    path = project / "session.jsonl"
    model = Model()
    runner = agent(project, model, max_context_tokens=100000,
                   context_settings=ContextSettings(keep_recent_turns=0))
    result = runner._start_task("Inspect", None)
    result.model_calls.append(ModelCall(1, 0, None))
    reply = call()
    payload = json.dumps({"returncode": 0, "output": "ORIGINAL REPORT\n" * 10000})
    result.messages.extend([reply.message, {"role": "tool", "tool_call_id": "call-1", "content": payload}])
    result.steps = 1
    runner._limit_tool_output(result, "bash", path)
    result.save(path)
    runner._prepare_context(result, path, 0, force=True)
    runner._compact(result, "automatic", path)
    result.status, result.summary = "submitted", "Done"
    result.save(path)
    rollout, = build_rollouts(path)
    tool, = [e for e in rollout.events if e.kind == "tool_result"]
    assert tool.content == payload
    assert [r.task for r in build_rollouts(path)] == ["Inspect"]
    assert not any("Earlier investigation" in e.content for e in rollout.events)
    assert {"tool_output_limit", "microcompaction", "compaction", "context_update"} <= {e.kind for e in rollout.events}
    assert not rollout.issues
    assert len(model.summaries) == 1


def test_compaction_between_tasks_does_not_merge_them(project):
    path = project / "session.jsonl"
    model = Model(TextReply({"role": "assistant", "content": "A" * 24000}, "A" * 24000))
    runner = agent(project, model, max_context_tokens=6000, context_settings=ContextSettings(keep_recent_turns=0))
    runner.run("First", output=path)
    runner.run("Second", output=path)
    first, second = build_rollouts(path)
    assert first.task == "First" and second.task == "Second"
    assert any(e.content == "A" * 24000 for e in first.events)
    assert not any(e.content == "A" * 24000 for e in second.events)
    assert any(e.kind == "compaction" for e in second.events)
    assert all(not r.issues for r in (first, second))


@pytest.mark.parametrize("failure,status", [(RuntimeError("model unavailable"), "error"), (KeyboardInterrupt(), "interrupted")])
def test_task_failures_and_interruptions_have_recorded_status(project, failure, status):
    path = project / "session.jsonl"
    runner = agent(project, Model(failure))
    if status == "error":
        with pytest.raises(RuntimeError):
            runner.run("Inspect", output=path)
    else:
        runner.run("Inspect", output=path)
    rollout, = build_rollouts(path)
    assert rollout.status == status and rollout.task == "Inspect"
    assert (rollout.error is not None) == (status == "error")
    assert not rollout.issues
    if status == "interrupted":
        assert any("[RepoPilot]" in e.content for e in rollout.events)


def test_resume_continues_same_rollout_and_keeps_error_checkpoint(project):
    path = project / "session.jsonl"
    with pytest.raises(RuntimeError):
        agent(project, Model(RuntimeError("outage"))).run("Inspect", output=path)
    agent(project, Model()).run("", resume=path, output=path)
    rollout, = build_rollouts(path)
    assert rollout.task == "Inspect" and rollout.status == "submitted" and rollout.error is None
    assert [e.data["status"] for e in rollout.events if e.kind == "state"] == ["running", "error", "running", "submitted"]


def test_invalid_model_response_is_metadata_not_an_executed_call(project):
    path = project / "session.jsonl"
    invalid = ModelFormatError({"role": "assistant", "tool_calls": [{"id": "bad"}]}, "invalid tool")
    agent(project, Model(invalid)).run("Inspect", output=path)
    rollout, = build_rollouts(path)
    assert any(e.kind == "invalid_model_response" for e in rollout.events)
    assert not any(e.kind == "tool_call" for e in rollout.events)
    assert len([e for e in rollout.events if e.role == "user"]) == 2
    assert not rollout.issues


def test_metadata_and_backward_timestamps_preserve_file_order(journal):
    journal.message("user", "Task: Inspect")
    journal.message("assistant", "first")["timestamp"] = "2099-01-01"
    journal.add("future_event", payload={"x": 1})["timestamp"] = "1900-01-01"
    journal.message("assistant", "second")
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert [e.content for e in rollout.events if e.role == "assistant"] == ["first", "second"]
    assert [e.source_line for e in rollout.events] == sorted(e.source_line for e in rollout.events)
    assert next(e for e in rollout.events if e.kind == "future_event").data["payload"] == {"x": 1}


@pytest.mark.parametrize("text", ["", " \n\n\t"])
def test_empty_log(tmp_path, text):
    path = tmp_path / "empty.jsonl"
    path.write_text(text)
    assert build_rollouts(path) == []


@pytest.mark.parametrize("text", ['{}\ninvalid', '{}\n[]', '{}\nnull'])
def test_malformed_jsonl_is_not_silently_dropped(tmp_path, text):
    path = tmp_path / "bad.jsonl"
    path.write_text(text)
    with pytest.raises(RolloutFormatError, match=r"bad.jsonl:2:"):
        build_rollouts(path)


def test_missing_fields_duplicate_ids_and_invalid_messages_remain_diagnosable(journal):
    journal.records.append({})
    journal.message("user", "Task: Inspect")
    record = journal.add("message", message=None)
    journal.add("message", message={"role": "user"})["id"] = record["id"]
    journal.add("message", message={"role": "assistant", "tool_calls": "invalid"}, model_call_event_id=[])
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert {"missing_event_id", "missing_session_id", "missing_event_type", "invalid_message",
            "missing_message_content", "duplicate_event_id", "invalid_tool_calls"} <= codes(rollout)
    assert len({e.event_id for e in rollout.events}) == len(rollout.events)


def test_missing_session_and_event_ids_have_stable_line_provenance(tmp_path):
    path = tmp_path / "fallback.jsonl"
    path.write_text('\n{"type":"message","message":{"role":"user","content":"Task: Inspect"}}\n'
                    '{"type":"state","status":"submitted","current_task":"Inspect"}\n')
    rollout, = build_rollouts(path)
    assert rollout.session_id == "fallback"
    assert rollout.events[0].source_line == 2 and rollout.events[0].source_event_id is None
    assert build_rollouts(path) == [rollout]


def test_mixed_session_ids_are_rejected(journal):
    journal.message("user", "Task: Inspect")
    journal.state("Inspect", "submitted")["session_id"] = "other"
    with pytest.raises(RolloutFormatError, match="multiple session IDs"):
        journal.build()


def test_unfinished_and_missing_tool_evidence_are_not_invented(journal):
    journal.message("user", "Task: Inspect")
    journal.add("message", message=call().message)
    journal.message("tool", "orphan", tool_call_id="unknown")
    rollout, = journal.build()
    assert rollout.status == "unknown"
    assert {"missing_final_state", "missing_tool_call", "missing_tool_result"} <= codes(rollout)
    assert next(e for e in rollout.events if e.kind == "tool_result").call_event_id is None


def test_tools_are_not_linked_across_task_boundaries(journal):
    journal.message("user", "Task: First")
    journal.add("message", message=call().message)
    journal.state("First", "error")
    journal.message("user", "Task: Second")
    journal.message("tool", "orphan", tool_call_id="call-1")
    journal.state("Second", "submitted")
    first, second = journal.build()
    assert "missing_tool_result" in codes(first) and "missing_tool_call" in codes(second)


def test_incomplete_context_snapshot_is_metadata_not_fabricated_messages(journal):
    record = journal.add("compaction", record={"summary": "Task: invented", "archived_messages": [
        {"role": "user", "content": "Task: discarded history"}]})
    update = journal.add("context_update", change_event_id=record["id"], before_messages=[
        {"role": "tool", "tool_call_id": "absent", "content": "possibly truncated"}], messages=[
        {"role": "user", "content": "Task: summary-looking text"}])
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert rollout.task == "Inspect" and not trace(rollout)
    assert {"missing_task_message", "original_messages_missing"} <= codes(rollout)
    assert next(e for e in rollout.events if e.kind == "context_update").data == update


def test_changed_task_in_state_without_message_is_separate_and_flagged(journal):
    journal.message("user", "Task: First")
    journal.state("First", "submitted")
    journal.message("assistant", "second answer")
    journal.state("Second", "submitted")
    first, second = journal.build()
    assert [first.task, second.task] == ["First", "Second"]
    assert "missing_task_message" in codes(second)
    assert any(e.content == "second answer" for e in second.events)


def test_compacted_tool_message_keeps_missing_original_state_and_does_not_read_archive(journal):
    journal.message("user", "Task: Inspect")
    journal.message("tool", json.dumps({"output": "preview", "output_compacted": "micro",
                                       "output_file": "/does/not/exist"}), tool_call_id="unknown")
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert "original_tool_output_missing" in codes(rollout)
    assert "/does/not/exist" in next(e.content for e in rollout.events if e.kind == "tool_result")


def test_legacy_single_object_snapshot_is_explicitly_unsupported(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"status": "submitted", "messages": []}))
    with pytest.raises(RolloutFormatError, match="legacy session snapshot"):
        build_rollouts(path)


def test_import_does_not_load_agent_or_llm_library():
    result = subprocess.run([sys.executable, "-c", "import sys; import repopilot.memory.rollout; "
                             "assert 'litellm' not in sys.modules; assert 'repopilot.agent' not in sys.modules"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_ambiguous_call_ids_are_left_unresolved(journal):
    journal.message("user", "Task: Inspect")
    journal.add("message", message=call("same").message)
    journal.add("message", message=call("same").message)
    journal.message("tool", "unknown owner", tool_call_id="same")
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert "ambiguous_tool_call" in codes(rollout)
    assert next(e for e in rollout.events if e.kind == "tool_result").call_event_id is None


def test_missing_explicit_reference_does_not_fall_back_to_a_different_call(journal):
    journal.message("user", "Task: Inspect")
    journal.add("message", message=call().message)
    journal.add("message", message={"role": "tool", "content": "unknown", "tool_call_id": "call-1"},
                tool_call_event_id="missing-original-record")
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert "missing_tool_call" in codes(rollout)
    assert next(e for e in rollout.events if e.kind == "tool_result").call_event_id is None


def test_torn_continuation_does_not_inherit_an_old_completed_outcome(journal):
    journal.message("user", "Task: Inspect")
    journal.state("Inspect", "error", error="old outage", summary="old summary")
    journal.message("assistant", "partial resumed answer")
    rollout, = journal.build()
    assert rollout.status == "unknown" and rollout.final_summary is None and rollout.error is None
    assert "missing_final_state" in codes(rollout)


def test_interrupted_tool_keeps_call_link_and_next_task_is_distinct(project):
    path = project / "session.jsonl"
    runner = agent(project, Model(call()))

    def interrupted(command):
        raise KeyboardInterrupt

    runner.environment.execute = interrupted
    runner.run("Inspect", output=path)
    runner.run("Explain", output=path)
    first, second = build_rollouts(path)
    tool, = [e for e in first.events if e.kind == "tool_result"]
    assert first.status == "interrupted" and tool.call_event_id is not None
    assert json.loads(tool.content)["returncode"] == 130
    assert second.task == "Explain" and second.status == "submitted"
    assert not first.issues and not second.issues


@pytest.mark.parametrize("message", [None, [], {"role": []}, {"role": "assistant", "tool_calls": {}},
                                     {"role": "assistant", "tool_calls": [None, {"id": []}]}])
def test_malformed_message_fields_do_not_crash(journal, message):
    journal.message("user", "Task: Inspect")
    journal.add("message", message=message)
    journal.add([], record=[])
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert rollout.issues and rollout.status == "submitted"


def test_source_pointers_resolve_to_exact_original_message_or_record(project):
    path = project / "session.jsonl"
    agent(project, Model(call())).run("Inspect", output=path)
    rollout, = build_rollouts(path)
    records = read_events(path)
    for event in rollout.events:
        source = records[event.source_line - 1]
        for token in event.source_pointer.split("/")[1:]:
            source = source[int(token)] if isinstance(source, list) else source[token]
        assert event.data == source


def test_ambiguous_embedded_calls_are_not_paired_to_a_record_by_position(journal):
    journal.message("user", "Task: Inspect")
    journal.add("message", message=call("same").message)
    journal.add("message", message=call("same").message)
    record = journal.add("tool_call", tool_call_id="same")
    journal.add("message", message={"role": "tool", "content": "unknown owner", "tool_call_id": "same"},
                tool_call_event_id=record["id"])
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    assert "ambiguous_tool_call_record" in codes(rollout) and "ambiguous_tool_call" in codes(rollout)
    assert next(e for e in rollout.events if e.kind == "tool_result").call_event_id is None


def test_raw_tool_record_can_disambiguate_same_id_calls_by_exact_payload(journal):
    journal.message("user", "Task: Inspect")
    first, second = call("same", command="pwd", progress="Inspect"), call("same", command="ls", progress="List")
    for reply in (first, second):
        journal.add("message", message=reply.message)
    for reply in (first, second):
        record = journal.add("tool_call", tool_call_id="same", tool=reply.message["tool_calls"][0])
        journal.add("message", message={"role": "tool", "content": "ok", "tool_call_id": "same"},
                    tool_call_event_id=record["id"])
    journal.state("Inspect", "submitted")
    rollout, = journal.build()
    calls = [e for e in rollout.events if e.kind == "tool_call"]
    assert [e.call_event_id for e in rollout.events if e.kind == "tool_result"] == [e.event_id for e in calls]
    assert not rollout.issues


def test_orphan_tool_evidence_before_a_task_boundary_is_not_merged_into_that_task(journal):
    journal.message("tool", "earlier evidence", tool_call_id="orphan")
    journal.message("user", "Task: New task")
    journal.state("New task", "submitted")
    earlier, current = journal.build()
    assert earlier.task is None and "missing_tool_call" in codes(earlier)
    assert current.task == "New task" and not any(e.kind == "tool_result" for e in current.events)


def test_event_ids_survive_append_even_when_early_session_id_is_missing(tmp_path):
    path = tmp_path / "fragment.jsonl"
    path.write_text(json.dumps({"type": "message", "message": {"role": "user", "content": "Task: Inspect"}}) + "\n")
    original_ids = [e.event_id for e in build_rollouts(path)[0].events]
    with path.open("a") as stream:
        stream.write(json.dumps({"id": "end", "session_id": "actual-session", "type": "state",
                                 "current_task": "Inspect", "status": "submitted"}) + "\n")
    rollout, = build_rollouts(path)
    assert rollout.session_id == "actual-session"
    assert [e.event_id for e in rollout.events][:len(original_ids)] == original_ids
