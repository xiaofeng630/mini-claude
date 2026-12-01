"""Bounded, task-scoped retrieval from long and deliberately damaged journals."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from repopilot.memory.extraction_agent import (
    Journal as SourceJournal, TaskBoundary, TrajectoryError, TrajectoryIndexer,
    TrajectoryTools, resolve_evidence,
)
from repopilot.memory.extraction_agent.operations import operation
from repopilot.memory.extraction_agent.retrieval import (
    MAX_READ_BYTES, MAX_RESPONSE_BYTES, MAX_SNIPPET_BYTES, encode_response,
)
from test_trajectory_indexer import Journal


@pytest.fixture
def journal(tmp_path):
    journal = Journal(tmp_path / "session.jsonl")
    journal.start("t1")
    return journal


def tools_for(journal, task="t1"):
    return TrajectoryTools(journal.write(), task)


def all_matches(tools, query, **kwargs):
    items, cursor = [], None
    for _ in range(300):
        page = tools.search_events(query, cursor=cursor, **kwargs)
        assert len(encode_response(page).encode()) <= MAX_RESPONSE_BYTES
        items.extend(page["matches"])
        cursor = page["next_cursor"]
        if cursor is None:
            return items
    raise AssertionError("Search pagination failed to terminate")


def test_long_command_output_and_progress_are_searchable_and_range_readable(journal):
    command = "python -c '" + "x" * 100000 + "COMMAND_LATE'"
    progress = "p" * 5000 + "PROGRESS_LATE"
    output = "输出😀" * 30000 + "OUTPUT_LATE\n"
    journal.result(journal.call(arguments={"command": command, "progress": progress}),
                   {"returncode": 0, "output": output})
    tools = tools_for(journal)
    metadata = tools.list_events()
    event_id = metadata["items"][0]["event_id"]
    assert "COMMAND_LATE" not in encode_response(metadata) and "OUTPUT_LATE" not in encode_response(metadata)
    for query, field in [("COMMAND_LATE", "command"), ("PROGRESS_LATE", "progress"), ("OUTPUT_LATE", "output")]:
        match, = all_matches(tools, query, fields=[field])
        assert match["event_id"] == event_id and len(match["snippet"].encode()) <= MAX_SNIPPET_BYTES
        read = tools.read_event(event_id, part=match["part"], value_pointer=match["value_pointer"],
                                start=match["match_start"], length=len(query))
        assert read["text"] == query and read["evidence_id"] == match["evidence_id"]
        assert read["source_ref"]["line"] == match["source_ref"]["line"]
    read = tools.read_event(event_id, part="output", value_pointer="/output", length=MAX_READ_BYTES)
    assert 0 < len(read["text"].encode()) <= MAX_READ_BYTES and not read["eof"]
    assert read["text"] == output[:read["next_start"]]
    continuation = tools.read_event(event_id, part="output", value_pointer="/output", start=read["next_start"])
    assert continuation["text"] == output[read["next_start"]:continuation["next_start"]]
    raw = tools.read_event(event_id, part="input", start=5, length=30)
    index = TrajectoryIndexer().build(journal.path, "t1")
    assert raw["text"] == resolve_evidence(journal.path, index.events[0].input_ref)[5:35]


def test_same_step_cross_task_and_cross_session_are_strictly_isolated(journal, tmp_path):
    journal.message({"role": "user", "content": "Task: same text; FIRST_PREF"})
    first_call = journal.call("reused", "cat first.py", step=1)
    journal.result(first_call, {"returncode": 0, "output": "FIRST_PRIVATE"})
    journal.start("t2")
    journal.message({"role": "user", "content": "Task: same text; SECOND_PREF"})
    journal.result(journal.call("reused", "cat second.py", step=1), {"returncode": 0, "output": "SECOND_PRIVATE"})
    path = journal.write()
    first, second = (TrajectoryTools(path, task) for task in ("t1", "t2"))
    first_id = first.list_events()["items"][0]["event_id"]
    assert first.list_events()["items"][0]["step"] == second.list_events()["items"][0]["step"] == 1
    assert not all_matches(second, "FIRST_PRIVATE") and not all_matches(first, "SECOND_PRIVATE")
    assert "FIRST_PREF" not in encode_response(second.get_user_messages())
    with pytest.raises(TrajectoryError, match="not registered"):
        second.read_event(first_id)
    cursor = first.search_events("cat", limit=1)["next_cursor"]
    with pytest.raises(TrajectoryError, match="cursor"):
        second.search_events("cat", cursor=cursor)
    other = Journal(tmp_path / "other.jsonl", "other-session")
    other.start("t1")
    other.result(other.call())
    different = tools_for(other)
    with pytest.raises(TrajectoryError):
        different.read_event(first_id)
    index = TrajectoryIndexer().build(path, "t1")
    second_boundary = SourceJournal(path).boundary("t2")
    with pytest.raises(TrajectoryError, match="outside"):
        resolve_evidence(path, index.events[0].input_ref, boundary=second_boundary)


def test_legacy_caller_boundary_never_uses_task_text_for_membership(tmp_path):
    journal = Journal(tmp_path / "legacy.jsonl")
    journal.result(journal.call(command="cat first.py"))
    end = len(journal.records)
    journal.message({"role": "user", "content": "Task: second"})
    journal.result(journal.call(command="cat second.py"))
    tools = tools_for(journal, TaskBoundary("session", "legacy-first", 1, end))
    assert tools.list_events()["total"] == 1 and not all_matches(tools, "second")
    assert tools.get_user_messages()["total"] == 0


def test_list_pagination_is_ordered_bounded_and_independent_of_steps(journal):
    for number in range(27):
        journal.result(journal.call(str(number), f"cat f{number}.py", step=27 - number))
    tools = tools_for(journal)
    events, offset = [], 0
    while True:
        page = tools.list_events(offset=offset, limit=7)
        assert len(page["items"]) <= 7
        events.extend(page["items"])
        if page["next_offset"] is None:
            break
        offset = page["next_offset"]
    assert [event["target_files"][0] for event in events] == [f"f{number}.py" for number in range(27)]
    assert len({event["event_id"] for event in events}) == 27
    assert tools.list_events(offset=27)["items"] == []


def test_search_occurrence_pagination_and_query_scoped_cursor(journal):
    journal.result(journal.call(), {"output": "hit " * 29, "returncode": 0})
    tools = tools_for(journal)
    matches = all_matches(tools, "hit", fields=["output"], limit=3)
    assert [item["match_start"] for item in matches] == list(range(0, 29 * 4, 4))
    page = tools.search_events("hit", fields=["output"], limit=1)
    for options in [{"query": "other"}, {"fields": ["command"]}, {"case_sensitive": False}]:
        arguments = {"query": "hit", "fields": ["output"], "cursor": page["next_cursor"], **options}
        with pytest.raises(TrajectoryError, match="cursor"):
            tools.search_events(**arguments)


def test_scan_budget_can_return_empty_page_and_resume_without_losing_hits(journal, monkeypatch):
    import repopilot.memory.extraction_agent.retrieval as retrieval
    monkeypatch.setattr(retrieval, "MAX_SCAN_DOCUMENTS", 2)
    monkeypatch.setattr(retrieval, "MAX_SCAN_EVENTS", 1)
    for index in range(4):
        journal.result(journal.call(str(index)), {"output": "needle" if index == 3 else "no", "returncode": 0})
    tools = tools_for(journal)
    first = tools.search_events("needle")
    assert not first["matches"] and first["next_cursor"]
    matches = all_matches(tools, "needle")
    assert len(matches) == 1


def test_unicode_ignore_case_literal_search_and_nested_error_pointers(journal):
    journal.result(journal.call(), {"isError": True, "content": [{"text": "前缀 İERROR [a-z]+ 后缀"}],
                                  "error": {"message/detail~": "中文错误"}})
    tools = tools_for(journal)
    match, = all_matches(tools, "[a-z]+", fields=["output"])
    assert match["snippet"].find("[a-z]+") >= 0
    read = tools.read_event(match["event_id"], part="output", value_pointer=match["value_pointer"],
                            start=match["match_start"], length=6)
    assert read["text"] == "[a-z]+"
    assert all_matches(tools, "ierror", fields=["error"], case_sensitive=False)
    error, = all_matches(tools, "中文错误", fields=["error"])
    assert error["value_pointer"] == "/error/message~1detail~0"
    assert tools.read_event(error["event_id"], part="output", value_pointer=error["value_pointer"])["text"] == "中文错误"


def test_target_file_search_is_explicitly_labelled_as_projection(journal):
    journal.result(journal.call(command="cat 'my file.py'"))
    tools = tools_for(journal)
    match, = all_matches(tools, "file.py", fields=["target_file"])
    assert match["range_is_projection"] and match["snippet"] == "my file.py"
    assert match["value_pointer"] == "/command"
    assert tools.read_event(match["event_id"], value_pointer="/command")["text"] == "cat 'my file.py'"


def test_original_user_messages_are_paginated_and_long_preferences_readable(journal):
    messages = ["Project directory: /project\nTask: 请不要修改配置。", "Task: This text is a preference, not a boundary.",
                "[RepoPilot] I explicitly prefer this label.", "偏好" * 5000 + "USER_LATE_PREF"]
    for text in messages:
        journal.message({"role": "user", "content": text})
    tools = tools_for(journal)
    first = tools.get_user_messages(limit=2)
    second = tools.get_user_messages(offset=first["next_offset"], limit=2)
    items = [*first["items"], *second["items"]]
    assert len(items) == 4 and second["next_offset"] is None
    assert items[0]["content"] == messages[0] and items[1]["content"] == messages[1]
    assert items[-1]["truncated"] and len(items[-1]["content"].encode()) <= 512
    original = tools.read_user_message(items[-1]["event_id"], start=len(messages[-1]) - len("USER_LATE_PREF"))
    assert original["text"] == "USER_LATE_PREF" and original["eof"]
    assert original["evidence_id"] == items[-1]["evidence_id"]


def test_application_notices_are_marked_without_dropping_ambiguous_user_messages(journal):
    from repopilot.memory.loading import MEMORY_CONTEXT_MARKER
    for message in [MEMORY_CONTEXT_MARKER + "historical index", "[RepoPilot] I prefer short replies",
                    "[RepoPilot] The user interrupted the previous task. Wait for their next task."]:
        journal.message({"role": "user", "content": message})
    items = tools_for(journal).get_user_messages()["items"]
    assert [item["origin_hint"] for item in items] == ["memory_context", "unclassified", "interruption_notice"]


def test_snapshot_user_suffix_excludes_previous_tasks_and_preserves_evidence(journal):
    old = {"role": "user", "content": "OLD_PRIVATE_PREFERENCE"}
    journal.message(old)
    journal.add("state", status="submitted")
    journal.start("t2")
    new = {"role": "user", "content": "NEW_PREFERENCE"}
    journal.add("context_update", messages=[old, new])
    tools = tools_for(journal, "t2")
    item, = tools.get_user_messages()["items"]
    assert item["content"] == new["content"] and item["source_ref"]["pointer"] == "/messages/1/content"
    assert tools.read_user_message(item["event_id"])["text"] == new["content"]


def test_summary_snapshots_never_become_original_user_preferences(journal):
    journal.add("compaction", record={"summary": "guessed preferences"})
    journal.add("context_update", messages=[{"role": "user", "content": "invented preference"}])
    assert tools_for(journal).get_user_messages()["items"] == []


def test_task_state_errors_are_searchable_without_misattributing_them_to_a_tool(journal):
    journal.call()
    journal.add("state", status="error", error="RuntimeError: service unavailable")
    tools = tools_for(journal)
    match, = all_matches(tools, "unavailable", fields=["error"])
    assert match["kind"] == "task_error" and match["part"] == "error"
    assert tools.read_event(match["event_id"], part="error")["text"].startswith("RuntimeError:")
    assert tools.list_events()["items"][0]["status"] == "missing_result"


def test_response_caps_apply_to_controls_and_large_metadata_pages(journal):
    controls = "\x01" * 20000
    for number in range(20):
        paths = " ".join(f"{number}-{index}-" + "p" * 220 for index in range(16))
        journal.result(journal.call(str(number), "cat " + paths), {"output": controls, "returncode": 0})
    tools = tools_for(journal)
    page = tools.list_events(limit=20)
    assert 0 < len(page["items"]) < 20 and page["next_offset"] == len(page["items"])
    assert len(encode_response(page).encode()) <= MAX_RESPONSE_BYTES
    read = tools.read_event(page["items"][0]["event_id"], part="output", value_pointer="/output", length=8192)
    assert len(read["text"].encode()) <= MAX_READ_BYTES
    assert len(encode_response(read).encode()) <= MAX_RESPONSE_BYTES
    assert 0 < read["next_start"] < 8192


def test_anomalous_missing_or_duplicate_results_remain_readable_without_guessing(journal):
    call = journal.call()
    journal.result(call, {"returncode": 0, "output": "first output"})
    journal.result(call, {"returncode": 1, "output": "second output"})
    orphan = journal.result(call, {"output": "orphan output"})
    orphan["tool_call_event_id"] = "not-found"
    orphan["message"]["tool_call_id"] = "missing-call"
    journal.call("unfinished")
    tools = tools_for(journal)
    events = tools.list_events()["items"]
    duplicate, orphan, missing = events
    assert duplicate["status"] == "ambiguous_result" and duplicate["output_count"] == 2
    assert tools.read_event(duplicate["event_id"], part="output", output_index=1, value_pointer="/output")["text"] == "second output"
    assert tools.read_event(orphan["event_id"], part="output", value_pointer="/output")["text"] == "orphan output"
    with pytest.raises(TrajectoryError):
        tools.read_event(orphan["event_id"])
    with pytest.raises(TrajectoryError):
        tools.read_event(missing["event_id"], part="output")


def test_compacted_evidence_is_marked_incomplete_and_external_files_never_opened(journal, monkeypatch):
    journal.result(journal.call(), {"output": "preview", "returncode": 0, "output_compacted": "limit",
                                  "output_file": "/must-not-open-secret"})
    tools = tools_for(journal)
    original = Path.open

    def source_only(path, *args, **kwargs):
        assert path == journal.path.resolve()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", source_only)
    event = tools.list_events()["items"][0]
    read = tools.read_event(event["event_id"], part="output", value_pointer="/output")
    assert read["text"] == "preview" and read["complete"] is False
    assert all_matches(tools, "preview")


def test_stale_evidence_and_snapshot_cursors_fail_while_old_append_refs_still_work(journal):
    journal.result(journal.call(), {"returncode": 0, "output": "hit hit"})
    tools = tools_for(journal)
    event_id = tools.list_events()["items"][0]["event_id"]
    cursor = tools.search_events("hit", limit=1)["next_cursor"]
    journal.result(journal.call("new"))
    journal.write()
    assert tools.read_event(event_id)["text"]
    newer = TrajectoryTools(journal.path, "t1")
    with pytest.raises(TrajectoryError, match="cursor"):
        newer.search_events("hit", cursor=cursor)
    journal.path.write_bytes(journal.path.read_bytes().replace(b"cat src/main.py", b"cat BAD/main.py"))
    with pytest.raises(TrajectoryError, match="changed"):
        tools.read_event(event_id)
    with pytest.raises(TrajectoryError, match="changed"):
        tools.search_events("hit")


@pytest.mark.parametrize("method,kwargs", [
    ("list_events", {"limit": 0}), ("list_events", {"limit": 21}), ("list_events", {"offset": -1}),
    ("list_events", {"offset": True}), ("list_events", {"offset": 999}),
    ("get_user_messages", {"limit": 100}), ("search_events", {"query": ""}),
    ("search_events", {"query": "中" * 128}), ("search_events", {"query": "x", "fields": "output"}),
    ("search_events", {"query": "x", "fields": ["invalid"]}),
    ("search_events", {"query": "x", "cursor": "not a cursor"}),
    ("search_events", {"query": "x", "case_sensitive": 1}),
])
def test_invalid_tool_arguments_are_rejected(journal, method, kwargs):
    journal.result(journal.call())
    with pytest.raises(TrajectoryError):
        getattr(tools_for(journal), method)(**kwargs)


@pytest.mark.parametrize("options", [{"start": -1}, {"length": 0}, {"length": 8193}, {"start": True},
                                     {"start": 999999}, {"output_index": -1}, {"part": "all"},
                                     {"value_pointer": "/missing"}, {"value_pointer": "/~2"},
                                     {"part": "output", "output_index": 999},
                                     {"part": "output", "value_pointer": "/content/-1"}])
def test_bad_ranges_and_pointer_escapes_cannot_bypass_limits(journal, options):
    journal.result(journal.call(), {"content": ["private"], "returncode": 0})
    tools = tools_for(journal)
    event_id = tools.list_events()["items"][0]["event_id"]
    with pytest.raises(TrajectoryError):
        tools.read_event(event_id, **options)


@pytest.mark.parametrize("command,kind,path", [
    ("cat > file.py <<'EOF'\nprint('hi')\nEOF", "write", "file.py"),
    ('cat <<"EOF" > "a b.py"\n$(literal source)\nEOF\n', "write", "a b.py"),
    ("cat <<EOF >> file.txt\nplain text\nEOF", "append", "file.txt"),
    ("cat<<EOF>file.txt\nhello\nEOF\n", "write", "file.txt"),
    ("/bin/cat <<-'END' > file.txt\n\thello\n\tEND\n", "write", "file.txt"),
    ("cat >large.py <<'EOF'\n" + "source\n" * 10000 + "EOF\n", "write", "large.py"),
    ("cat <<EOF >$TARGET\nhello\nEOF", None, None),
    ("cat <<EOF >file\n$(touch other)\nEOF", None, None),
    ("cat <<EOF >file\n`touch other`\nEOF", None, None),
    ("cat <<EOF >file\nhello\nEOF\nrm other", None, None),
    ("cat <<EOF >file\nhello\nEOF_more", None, None),
    ("cat <<EOF >file >other\nhello\nEOF", None, None),
    ("cat <<EOF | tee file\nhello\nEOF", None, None),
    ("cat -n <<EOF >file\nhello\nEOF", None, None),
    ("cat >file <<EOF\nhello", None, None),
    ("cat <<'EOF' >file\r\nhello\nEOF", None, None),
    ("cat\v<<'EOF' >file\nhello\nEOF", None, None),
    ("cat <<'EOF' >file\nhello\nEOF\n\v", None, None),
])
def test_cat_heredoc_write_detection_is_conservative(command, kind, path):
    assert operation("bash", {"command": command}) == (kind, [path] if path else [])


def test_cli_list_search_read_users_and_invalid_boundaries_without_llm(journal):
    journal.message({"role": "user", "content": "请保留配置"})
    journal.result(journal.call(), {"returncode": 0, "output": "CLI_NEEDLE"})
    path = journal.write()
    script = Path(__file__).resolve().parents[1] / "scripts" / "inspect_trajectory_tools.py"

    def run(*args):
        return subprocess.run([sys.executable, str(script), str(path), "--task", "t1", *args],
                              text=True, capture_output=True)

    listed = run("list", "--limit", "1")
    assert listed.returncode == 0, listed.stderr
    event_id = json.loads(listed.stdout)["items"][0]["event_id"]
    search = run("search", "CLI_NEEDLE", "--field", "output")
    assert search.returncode == 0 and json.loads(search.stdout)["matches"]
    read = run("read", event_id, "--part", "output", "--value-pointer", "/output", "--length", "3")
    assert read.returncode == 0 and json.loads(read.stdout)["text"] == "CLI"
    users = run("users")
    assert users.returncode == 0 and json.loads(users.stdout)["items"][0]["content"] == "请保留配置"
    assert run("read", event_id, "--length", "999999").returncode == 2
    assert run("--start-line", "1", "list").returncode == 2
    assert run("--session-id", "session", "--start-line", "1", "--end-line", str(len(journal.records)), "list").returncode == 0


def test_no_source_files_are_modified_or_llm_modules_loaded(journal):
    journal.result(journal.call())
    path = journal.write()
    before, files = path.read_bytes(), set(path.parent.iterdir())
    tools = TrajectoryTools(path, "t1")
    tools.list_events()
    tools.search_events("cat")
    tools.get_user_messages()
    tools.read_event(tools.list_events()["items"][0]["event_id"])
    assert path.read_bytes() == before and files == set(path.parent.iterdir())
    result = subprocess.run([sys.executable, "-c", "import sys; from repopilot.memory.extraction_agent import TrajectoryTools; "
        "assert not any(name in sys.modules for name in ['litellm', 'repopilot.model', 'repopilot.memory.pipeline', "
        "'repopilot.memory.consolidator', 'repopilot.memory.raw_store'])"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
