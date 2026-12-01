"""Offline indexes: explicit ownership, bounded metadata, and original evidence."""

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from repopilot.memory.extraction_agent import (
    TaskBoundary, TrajectoryError, TrajectoryIndexer, resolve_evidence,
)
from repopilot.memory.rollout import RolloutFormatError
from repopilot.session_log import make_event


class Journal:
    def __init__(self, path, session="session"):
        self.path, self.session, self.records = path, session, []
        self.task_id = None

    def add(self, kind, **fields):
        event = make_event(self.session, kind, self.records[-1]["id"] if self.records else None, **fields)
        if self.task_id:
            event["task_id"] = self.task_id
        self.records.append(event)
        return event

    def start(self, task_id):
        self.task_id = task_id
        return self.add("task_start")

    def message(self, message, **fields):
        return self.add("message", message=message, **fields)

    def call(self, identifier="call", command="cat src/main.py", step=1, name="bash", arguments=None):
        model = self.add("model_call", record={"step": step})
        call = {"id": identifier, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments if arguments is not None else
                                                  {"command": command, "progress": "读取文件"}, ensure_ascii=False)}}
        self.message({"role": "assistant", "tool_calls": [call]}, model_call_event_id=model["id"])
        return self.add("tool_call", tool_call_id=identifier, tool=call)

    def result(self, call, payload=None, **fields):
        return self.message({"role": "tool", "tool_call_id": call["tool_call_id"],
                             "content": json.dumps(payload if payload is not None else
                                                   {"returncode": 0, "output": "文件正文"}, ensure_ascii=False)},
                            tool_call_event_id=call["id"], **fields)

    def write(self):
        self.path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in self.records),
                             encoding="utf-8")
        return self.path

    def build(self, task="t1"):
        self.write()
        return TrajectoryIndexer().build(self.path, task)


@pytest.fixture
def journal(tmp_path):
    result = Journal(tmp_path / "session.jsonl")
    result.start("t1")
    return result


def codes(index):
    return {issue.code for issue in index.issues}


def test_long_command_output_and_progress_are_refs_not_copied(journal):
    command = "python - <<'PY'\n" + "print('SOURCE_SENTINEL')\n" * 10000 + "PY"
    progress = "读取进度" * 1000
    output = "OUTPUT_SENTINEL 源码\n" * 30000
    journal.result(journal.call(arguments={"command": command, "progress": progress}),
                   {"returncode": 0, "output": output})
    path = journal.write()
    before = path.read_bytes()
    files = set(path.parent.iterdir())
    index = TrajectoryIndexer().build(path, "t1")
    event, = index.events
    encoded = json.dumps(index.to_dict(), ensure_ascii=False)
    assert len(encoded) < 3000
    assert "SOURCE_SENTINEL" not in encoded and "OUTPUT_SENTINEL" not in encoded
    assert len(event.progress) <= 200 and event.progress_truncated
    assert event.command_summary.startswith("python (") and event.command_chars == len(command)
    assert event.operation is None and event.target_files == []
    assert json.loads(resolve_evidence(path, event.input_ref)) == {"command": command, "progress": progress}
    assert json.loads(resolve_evidence(path, event.output_refs[0]))["output"] == output
    assert event.status == "succeeded" and event.output_complete
    assert before == path.read_bytes() and files == set(path.parent.iterdir())


def test_same_session_tasks_reused_step_and_call_id_are_isolated(journal):
    journal.message({"role": "user", "content": "Task: identical text"})
    journal.result(journal.call(command="cat one.py"))
    journal.add("state", status="submitted", current_task="identical text")
    journal.start("t2")
    journal.message({"role": "user", "content": "Task: identical text"})
    journal.result(journal.call(command="cat two.py"))
    path = journal.write()
    indexer = TrajectoryIndexer()
    first, second = (indexer.build(path, task) for task in ("t1", "t2"))
    assert first.events[0].step == second.events[0].step == 1
    assert first.events[0].target_files == ["one.py"]
    assert second.events[0].target_files == ["two.py"]
    assert first.events[0].event_id != second.events[0].event_id
    assert first.events[0].output_refs[0].line <= first.boundary.end_line < second.boundary.start_line
    assert second == indexer.build(path, "t2")


def test_distinct_sessions_same_steps_and_record_ids(tmp_path):
    identifiers = []
    for session in ("s1", "s2"):
        journal = Journal(tmp_path / f"{session}.jsonl", session)
        journal.start("t1")
        journal.result(journal.call())
        for number, record in enumerate(journal.records):
            record["id"] = f"id{number}"
            record["parent_id"] = f"id{number - 1}" if number else None
        journal.records[2]["model_call_event_id"] = "id1"
        journal.records[4]["tool_call_event_id"] = "id3"
        index = journal.build()
        assert index.events[0].step == 1
        identifiers.append(index.events[0].event_id)
    assert len(set(identifiers)) == 2


def test_legacy_requires_authoritative_boundary_not_task_text(tmp_path):
    journal = Journal(tmp_path / "old.jsonl")
    journal.message({"role": "user", "content": "Task: first"})
    journal.result(journal.call())
    journal.message({"role": "user", "content": "Task: quoted text must not split"})
    journal.add("state", current_task="different state text", status="submitted")
    path = journal.write()
    indexer = TrajectoryIndexer()
    assert indexer.list_tasks(path) == []
    with pytest.raises(TrajectoryError, match="explicit TaskBoundary"):
        indexer.build(path, "first")
    boundary = TaskBoundary("session", "caller-task", 1, len(journal.records))
    index = indexer.build(path, boundary)
    assert len(index.events) == 1 and not codes(index)


@pytest.mark.parametrize("fields", [
    ("", "t", 1, 2), ("s", "", 1, 2), ("s", "t", 0, 2),
    ("s", "t", 2, 1), ("s", "t", True, 2), ("s", "t", 1, None),
])
def test_invalid_boundaries(fields):
    with pytest.raises(TrajectoryError):
        TaskBoundary(*fields)


def test_conflicting_cross_task_out_of_range_and_unknown_selection(journal):
    journal.result(journal.call())
    journal.start("t2")
    journal.result(journal.call())
    path = journal.write()
    indexer = TrajectoryIndexer()
    for boundary in [TaskBoundary("other", "t1", 1, 5),
                     TaskBoundary("session", "t1", 1, 999),
                     TaskBoundary("session", "t1", 1, len(journal.records)),
                     TaskBoundary("session", "false-id", 2, 3), "not-a-task", 1]:
        with pytest.raises(TrajectoryError):
            indexer.build(path, boundary)


def test_interleaved_results_explicit_links_and_physical_event_order(journal):
    first = journal.call("same-id", "cat first.py", step=9)
    second = journal.call("same-id", "cat second.py", step=2)
    journal.result(second, {"returncode": 1, "output": "bad"})
    journal.result(first)
    for index, record in enumerate(journal.records):
        record["timestamp"] = str(100 - index)
    index = journal.build()
    assert [event.step for event in index.events] == [9, 2]
    assert [event.status for event in index.events] == ["succeeded", "failed"]
    assert index.events[0].output_refs[0].line > index.events[1].output_refs[0].line
    assert not codes(index)


def test_ambiguous_call_ids_without_explicit_reference_are_not_guessed(journal):
    first = journal.call("same", "cat first")
    journal.call("same", "cat second")
    result = journal.result(first)
    result.pop("tool_call_event_id")
    index = journal.build()
    assert len(index.events) == 3
    assert [event.status for event in index.events[:2]] == ["missing_result"] * 2
    assert index.events[2].kind == "orphan_result"
    assert {"ambiguous_tool_call", "orphan_tool_result", "missing_tool_result"} <= codes(index)


def test_duplicate_results_keep_all_evidence_and_report_ambiguity(journal):
    call = journal.call()
    journal.result(call)
    journal.result(call, {"returncode": 1, "output": "retry?"})
    index = journal.build()
    assert index.events[0].status == "ambiguous_result"
    assert index.events[0].returncode is None and len(index.events[0].output_refs) == 2
    assert "duplicate_tool_result" in codes(index)


def test_result_before_call_is_not_attached(journal):
    call = journal.call()
    result = journal.result(call)
    journal.records.remove(result)
    journal.records.insert(1, result)
    index = journal.build()
    assert index.events[0].kind == "orphan_result"
    assert index.events[1].status == "missing_result"
    assert "result_before_call" in codes(index)


def test_no_cross_task_links_even_with_explicit_old_call_reference(journal):
    old = journal.call()
    journal.start("t2")
    journal.result(old)
    index = journal.build("t2")
    assert len(index.events) == 1 and index.events[0].kind == "orphan_result"
    assert index.events[0].step is None and "missing_tool_call" in codes(index)


def test_utf8_crlf_blank_lines_exact_offsets_and_evidence_mutation(journal):
    journal.result(journal.call(command="cat '文件.py'"))
    raw = b"\r\n" + b"\r\n".join(json.dumps(row, ensure_ascii=False).encode() for row in journal.records) + b"\r\n"
    journal.path.write_bytes(raw)
    index = TrajectoryIndexer().build(journal.path, "t1")
    event, = index.events
    assert event.source_line == 4 and event.target_files == ["文件.py"]
    assert json.loads(resolve_evidence(journal.path, event.input_ref))["command"] == "cat '文件.py'"
    assert event.input_ref.byte_offset == sum(len(line) for line in raw.splitlines(keepends=True)[:3])
    journal.path.write_bytes(raw + b"\n")
    assert resolve_evidence(journal.path, event.input_ref)
    journal.path.write_bytes(raw.replace("文件.py".encode(), "坏件.py".encode()))
    with pytest.raises(TrajectoryError, match="Evidence bytes changed"):
        resolve_evidence(journal.path, event.input_ref)


@pytest.mark.parametrize("payload,status,code", [
    ({"returncode": 0}, "succeeded", 0), ({"returncode": 2}, "failed", 2),
    ({"returncode": 130}, "interrupted", 130), ({"is_error": True}, "failed", None),
    ({"isError": False}, "succeeded", None), ({"status": "loaded"}, "succeeded", None),
    ({"output": "traceback is just text"}, "unknown", None),
    ({"returncode": True}, "unknown", None), ({"status": {}}, "unknown", None),
])
def test_execution_status_from_structured_fields_only(journal, payload, status, code):
    journal.result(journal.call(), payload)
    event, = journal.build().events
    assert (event.status, event.returncode) == (status, code)


@pytest.mark.parametrize("command,kind,paths", [
    ("cat 'a b.py'", "read", ["a b.py"]), ("touch new.py", "touch", ["new.py"]),
    ("cp src.py dest.py", "copy", ["src.py", "dest.py"]),
    ("mv src.py dest.py", "move", ["src.py", "dest.py"]),
    ("rm -- -file.py", "delete", ["-file.py"]),
    ("cat a.py && rm b.py", None, []), ("python -c 'open(\"a.py\",\"w\")'", None, []),
    ("cat $HOME/a", None, []), ("cat *.py", None, []), ("cat $(pwd)/a", None, []),
    ("head -n 5 file.py", None, []), ("bash script.sh", None, []),
    ("cat file.py > out.py", None, []), ("cat 'unclosed", None, []),
    ("cat file.py # comment.py", None, []),
])
def test_only_reliably_parsed_shell_operations(journal, command, kind, paths):
    journal.result(journal.call(command=command))
    event, = journal.build().events
    assert (event.operation, event.target_files) == (kind, paths)


def test_access_permission_path_is_not_a_file_operation_target(journal):
    journal.result(journal.call(name="bash_with_access", arguments={
        "command": "python script.py", "path": "/permission/root", "access": "write"}))
    event, = journal.build().events
    assert event.operation is None and event.target_files == []


def test_download_target_and_opaque_mcp_tool(journal):
    journal.result(journal.call("d", name="download_file", arguments={"url": "https://example.test/a", "path": "a.bin"}))
    journal.result(journal.call("m", name="mcp__edit", arguments={"path": "not-inferred.py"}))
    first, second = journal.build().events
    assert first.operation == "download" and first.target_files == ["a.bin"]
    assert second.operation is None and second.target_files == []


def test_standalone_action_only_has_explicit_incomplete_input(journal):
    call = journal.add("tool_call", tool_call_id="old", action={"name": "bash", "command": "cat old.py"})
    journal.result(call)
    index = journal.build()
    event, = index.events
    assert event.input_ref.pointer == "/action" and not event.input_complete
    assert event.step is None and event.target_files == ["old.py"]
    assert "original_tool_input_missing" in codes(index)
    assert resolve_evidence(journal.path, event.input_ref)["command"] == "cat old.py"


def test_standalone_raw_tool_call_input_reference(journal):
    call = journal.call()
    journal.records = [record for record in journal.records if record.get("message", {}).get("role") != "assistant"]
    journal.result(call)
    event, = journal.build().events
    assert event.input_ref.pointer == "/tool/function/arguments" and event.input_complete
    assert json.loads(resolve_evidence(journal.path, event.input_ref))["command"] == "cat src/main.py"


def test_snapshot_suffix_reuses_parser_without_duplicating_previous_task(tmp_path):
    journal = Journal(tmp_path / "session.jsonl")
    journal.start("t1")
    system = {"role": "system", "content": "rules"}
    user = {"role": "user", "content": "Task: old"}
    journal.message(system)
    journal.message(user)
    journal.result(journal.call("old"))
    old_context = [row["message"] for row in journal.records if row["type"] == "message"]
    journal.add("state", status="submitted")
    journal.start("t2")
    call = {"id": "new", "function": {"name": "bash", "arguments": '{"command":"cat new.py"}'}}
    journal.add("context_update", messages=[*old_context, {"role": "user", "content": "Task: new"},
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "new", "content": '{"returncode":0,"output":"ok"}'}])
    index = journal.build("t2")
    event, = index.events
    assert event.target_files == ["new.py"] and event.status == "succeeded"
    assert event.input_ref.line == event.output_refs[0].line
    assert event.input_ref.pointer.startswith("/messages/")
    assert json.loads(resolve_evidence(journal.path, event.input_ref))["command"] == "cat new.py"
    assert event.step is None


def test_summary_snapshot_is_not_original_execution_evidence(journal):
    journal.add("compaction", record={"summary": "some history"})
    journal.add("context_update", messages=[{"role": "assistant", "tool_calls": [
        {"id": "invented", "function": {"name": "bash", "arguments": '{"command":"cat fake"}'}}]}])
    index = journal.build()
    assert index.events == [] and "original_messages_missing" in codes(index)


def test_compacted_only_output_stays_missing_and_does_not_open_archive(journal):
    journal.result(journal.call(), {"returncode": 0, "output": "preview", "output_compacted": "limit",
                                  "output_file": "/never/open/this"})
    index = journal.build()
    assert not index.events[0].output_complete
    assert "original_tool_output_missing" in codes(index)
    assert "/never/open/this" not in json.dumps(index.to_dict())


@pytest.mark.parametrize("raw", ["{broken\n", "[]\n", '{"messages":[],"status":"error"}\n',
                                  '{"session_id":"a"}\n{"session_id":"b"}\n'])
def test_invalid_journals_raise_without_partial_index(tmp_path, raw):
    path = tmp_path / "broken.jsonl"
    path.write_text(raw)
    with pytest.raises(RolloutFormatError):
        TrajectoryIndexer().build(path, TaskBoundary("a", "t1", 1, 1))


def test_empty_journal(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(TrajectoryError, match="empty"):
        TrajectoryIndexer().list_tasks(path)


def test_incomplete_bad_fields_and_missing_ids_remain_diagnostic(journal):
    call = journal.call()
    journal.records[2]["message"]["tool_calls"][0]["function"]["arguments"] = "not-json"
    call["tool"]["function"]["arguments"] = "not-json"
    result = journal.result(call)
    result["message"].pop("content")
    journal.add("message", message="bad-shape")
    journal.add("tool_call", tool_call_id=None, action={"name": "bash"})
    journal.records[-1].pop("id")
    index = journal.build()
    assert {"invalid_tool_arguments", "missing_tool_output", "invalid_message", "missing_event_id",
            "missing_tool_call_id", "missing_tool_result"} <= codes(index)
    assert resolve_evidence(journal.path, index.events[-1].input_ref) == {"name": "bash"}


def test_duplicate_record_ids_are_diagnostic_and_not_evidence_addresses(journal):
    journal.result(journal.call())
    journal.records[1]["id"] = journal.records[0]["id"]
    index = journal.build()
    assert "duplicate_event_id" in codes(index)
    assert resolve_evidence(journal.path, index.events[0].input_ref)


def test_duplicate_task_start_rejected(journal):
    journal.start("t1")
    with pytest.raises(TrajectoryError, match="duplicate"):
        journal.build()


def test_ambiguous_model_reference_does_not_assign_a_step(journal):
    model = journal.add("model_call", record={"step": 99})
    journal.result(journal.call())
    journal.records[2]["id"] = model["id"]
    journal.records[3]["model_call_event_id"] = model["id"]
    index = journal.build()
    assert index.events[0].step is None
    assert "ambiguous_model_call" in codes(index)


def test_cli_statistics_examples_and_legacy_selection(journal):
    journal.result(journal.call())
    path = journal.write()
    script = Path(__file__).resolve().parents[1] / "scripts" / "inspect_trajectory_index.py"

    def run(*args):
        return subprocess.run([sys.executable, str(script), str(path), *args], capture_output=True, text=True)

    listed = run("--list-tasks")
    assert listed.returncode == 0 and json.loads(listed.stdout)["tasks"][0]["task_id"] == "t1"
    inspected = run("--task", "t1", "--examples", "1")
    assert inspected.returncode == 0, inspected.stderr
    report = json.loads(inspected.stdout)
    assert report["statistics"]["event_count"] == 1 and len(report["examples"]) == 1
    explicit = run("--task", "t1", "--session-id", "session", "--start-line", "1", "--end-line", str(len(journal.records)))
    assert explicit.returncode == 0
    assert run("--task", "unknown").returncode == 2
    assert run("--task", "t1", "--start-line", "1").returncode == 2
    assert run("--task", "t1", "--examples", "999").returncode == 2


def test_indexer_import_does_not_load_llm_or_memory_pipeline():
    result = subprocess.run([sys.executable, "-c", "import sys; from repopilot.memory.extraction_agent import TrajectoryIndexer; "
        "assert not any(name in sys.modules for name in ['litellm', 'repopilot.model', 'repopilot.memory.pipeline', "
        "'repopilot.memory.extractor', 'repopilot.memory.consolidator', 'repopilot.memory.raw_store'])"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_actual_agent_markers_repeated_tasks_and_resume_identity(tmp_path, monkeypatch):
    from repopilot.agent import Agent, RunResult
    from repopilot.model import TextReply
    from repopilot.session_log import read_events, read_session

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    model = SimpleNamespace(query=lambda messages: TextReply({"role": "assistant", "content": "Done"}, "Done"))
    agent = Agent(model, SimpleNamespace(cwd=tmp_path))
    path = tmp_path / "real.jsonl"
    first = agent.run("same text", output=path).task_id
    second = agent.run("same text", output=path).task_id
    assert first != second
    assert [boundary.task_id for boundary in TrajectoryIndexer().list_tasks(path)] == [first, second]
    events = read_events(path)
    assert [event["task_id"] for event in events if event["type"] == "task_start"] == [first, second]
    assert read_session(path)["task_id"] == second
    assert all("task_id" not in message for message in agent._session.messages)

    failed = RunResult("error", 0, [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": f"Project directory: {tmp_path}\nTask: failed"},
    ], project_directory=str(tmp_path), current_task="failed", task_id="persisted")
    resume_path = tmp_path / "resume.jsonl"
    with patch("repopilot.agent.append_events", side_effect=OSError("write failed")):
        with pytest.raises(OSError):
            failed.save(resume_path)
    failed.save(resume_path)
    resumed, _ = RunResult.load_for_resume(resume_path, tmp_path)
    resumed.save(resume_path)
    assert resumed.task_id == "persisted"
    assert sum(row["type"] == "task_start" for row in read_events(resume_path)) == 1
    # A legacy resume cannot honestly claim a new task began at the resume point.
    failed.task_id = None
    legacy_path = tmp_path / "legacy.jsonl"
    failed._last_event_id = None
    failed._logged_messages = []
    failed.save(legacy_path)
    legacy, _ = RunResult.load_for_resume(legacy_path, tmp_path)
    legacy.save(legacy_path)
    assert legacy.task_id is None and TrajectoryIndexer().list_tasks(legacy_path) == []
