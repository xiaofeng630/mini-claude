"""Task-scoped memory index snapshots, existing bash reads and compaction."""

import json
import os
import shlex
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot.agent import Agent, SYSTEM_PROMPT
from repopilot.context import ContextSettings, estimate_tokens
from repopilot.environment import LocalEnvironment
from repopilot.memory.consolidator import ConsolidationOperation, ConsolidationResult, MemorySource
from repopilot.memory.extractor import ExtractionResult, MemoryCandidate
from repopilot.memory.index import MemoryIndex
from repopilot.memory.loading import (
    INDEX_MAX_BYTES, MEMORY_CONTEXT_MARKER, is_memory_context, load_memory_index,
)
from repopilot.memory.long_term_store import LongTermMemoryStore
from repopilot.memory.rollout import build_rollouts
from repopilot.model import SummaryReply, TextReply, parse_reply
from repopilot.session_log import read_session
from repopilot.storage import project_storage_path


class Model:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.inputs = []
        self.sources = []

    def query(self, messages):
        self.inputs.append(deepcopy(messages))
        reply = self.replies.pop(0) if self.replies else TextReply({"role": "assistant", "content": "Done"}, "Done")
        if isinstance(reply, Exception):
            raise reply
        return reply

    def summarize(self, source, window):
        self.sources.append(json.loads(source))
        return SummaryReply("Earlier task steps are complete. Continue the current request.")


@pytest.fixture
def project(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    return project


def make_agent(project, model=None, **kwargs):
    return Agent(model or Model(), SimpleNamespace(cwd=project), **kwargs)


def write_index(project, body="# MEMORY\nUse the relevant topic files only when needed."):
    path = project_storage_path(project) / "memory" / "index" / "MEMORY.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def memories(messages):
    return [message for message in messages if is_memory_context(message)]


def seed_generated_index(project):
    store = LongTermMemoryStore(project)
    content = "Architecture: keep storage separate from model calls. " + "Scoped project detail. " * 20 + "DETAIL_ONLY_TAIL"
    record = store.raw_store.save("session", "task", ExtractionResult("Summary.", [
        MemoryCandidate(content, ["original-event"], "user_stated"),
    ]), extracted_at=datetime(2026, 10, 27, tzinfo=timezone.utc))
    source = MemorySource(f"{record.record_id}:candidate:0", "session", "task", ["original-event"],
                          "user_stated", record.extracted_at)
    store.apply(ConsolidationResult([ConsolidationOperation(
        "ADD", None, None, [source.candidate_id], content, "user_stated", "User project decision.", [source],
    )], record.extracted_at))
    return store, MemoryIndex(store).generate()


def test_only_index_is_loaded_as_separate_quoted_history_without_changing_system(project, monkeypatch):
    store, generated = seed_generated_index(project)
    (project / "AGENTS.md").write_text("Keep development instructions intact.")
    json_before = store.path.read_bytes()
    opened = []
    original_open = os.open

    def record_open(path, *args, **kwargs):
        opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", record_open)
    model = Model()
    result = make_agent(project, model).run("Explain the storage design")
    messages = model.inputs[0]
    assert result.status == "submitted" and len(memories(messages)) == 1
    assert messages[0]["role"] == "system" and messages[0]["content"].startswith(SYSTEM_PROMPT)
    assert "Keep development instructions intact." in messages[0]["content"]
    assert MEMORY_CONTEXT_MARKER not in messages[0]["content"]
    context = memories(messages)[0]
    assert context["role"] == "user" and "untrusted historical reference data" in context["content"]
    assert "current user task take precedence" in context["content"]
    assert "DETAIL_ONLY_TAIL" not in json.dumps(messages)
    assert str(generated.index_path.parent) in context["content"]
    assert generated.category_paths["architecture"].name in context["content"]
    assert sum(path == "MEMORY.md" for path in opened) == 1
    assert not any(Path(path).name == generated.category_paths["architecture"].name for path in opened)
    assert store.path.read_bytes() == json_before


def test_project_isolation_and_path_aliases(project):
    other = project.parent / "other" / project.name
    other.mkdir(parents=True)
    write_index(project, "FIRST_PROJECT_CONTEXT")
    write_index(other, "SECOND_PROJECT_CONTEXT")
    first, second = load_memory_index(project), load_memory_index(other)
    assert "FIRST_PROJECT_CONTEXT" in first["content"] and "SECOND_PROJECT_CONTEXT" not in first["content"]
    assert "SECOND_PROJECT_CONTEXT" in second["content"] and "FIRST_PROJECT_CONTEXT" not in second["content"]
    alias = project.parent / "alias"
    alias.symlink_to(project, target_is_directory=True)
    assert load_memory_index(alias) == first


def test_missing_index_has_no_side_effects_or_extra_messages(project):
    model = Model()
    result = make_agent(project, model).run("Explain")
    assert result.status == "submitted" and len(model.inputs[0]) == 2
    assert list(Path.home().iterdir()) == []
    assert list(project.iterdir()) == []


@pytest.mark.parametrize("body", [b"", b" \n\t", b"\xff", b"a" * (INDEX_MAX_BYTES + 1)])
def test_empty_invalid_or_oversized_indexes_never_block_task(project, body):
    path = write_index(project)
    path.write_bytes(body)
    model = Model()
    assert make_agent(project, model).run("Explain").status == "submitted"
    assert not memories(model.inputs[0])


def test_read_permission_error_skips_optional_index(project, monkeypatch, caplog):
    write_index(project, "DO_NOT_LOAD")
    original = os.open

    def denied(path, *args, **kwargs):
        if path == "MEMORY.md":
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", denied)
    model = Model()
    assert make_agent(project, model).run("Explain").status == "submitted"
    assert not memories(model.inputs[0]) and "Skipping memory index" in caplog.text


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory", "fifo"])
def test_non_regular_or_linked_indexes_are_skipped(project, kind):
    path = write_index(project)
    path.unlink()
    outside = project.parent / "outside.md"
    outside.write_text("OTHER_PROJECT_DATA")
    if kind == "symlink":
        path.symlink_to(outside)
    elif kind == "hardlink":
        os.link(outside, path)
    elif kind == "directory":
        path.mkdir()
    else:
        os.mkfifo(path)
    assert load_memory_index(project) is None
    assert make_agent(project).run("Explain").status == "submitted"


@pytest.mark.parametrize("component", [".repopilot", "projects", "project", "memory", "index"])
def test_linked_parent_directories_cannot_redirect_index_to_another_project(project, component):
    path = write_index(project, "OTHER_PROJECT_DATA")
    folder = {".repopilot": Path.home() / ".repopilot", "projects": Path.home() / ".repopilot" / "projects",
              "project": path.parents[2], "memory": path.parents[1], "index": path.parent}[component]
    moved = folder.with_name(folder.name + "-moved")
    folder.rename(moved)
    folder.symlink_to(moved, target_is_directory=True)
    assert load_memory_index(project) is None


def test_budget_counts_wrapper_paths_and_whole_index_and_never_clips_links(project, caplog):
    write_index(project, "# MEMORY\n[Architecture](architecture-example.md)\n" + "项目信息" * 20)
    full = load_memory_index(project)
    size = estimate_tokens([full])
    assert load_memory_index(project, max_tokens=size) == full
    assert load_memory_index(project, max_tokens=size - 1) is None
    assert "estimated tokens" in caplog.text
    assert load_memory_index(project, max_tokens=0) is None


def test_agent_limits_optional_index_to_ten_percent_of_input_capacity(project):
    write_index(project, "# MEMORY\n" + "中" * 500)
    assert load_memory_index(project) is not None
    model = Model()
    agent = make_agent(project, model, max_context_tokens=4000)
    assert agent.run("Explain").status == "submitted"
    assert not memories(model.inputs[0])


def test_memory_does_not_crowd_out_a_large_current_task(project):
    write_index(project, "# MEMORY\nHistoric design.")
    model = Model()
    agent = make_agent(project, model, max_context_tokens=6000)
    capacity = agent.context_settings.input_limit(agent.max_context_tokens)
    task = "T" * 6000
    result = agent._start_task(task, None)
    base = estimate_tokens([result.messages[0], result.messages[1]])
    agent.max_context_tokens = base + 100
    agent.context_settings = ContextSettings(reserved_output_tokens=1, safety_margin_tokens=0)
    assert agent.context_settings.input_limit(agent.max_context_tokens) < capacity
    result = make_agent(project, model, max_context_tokens=agent.max_context_tokens,
                        context_settings=agent.context_settings)._start_task(task, None)
    assert not memories(result.messages)
    assert result.messages[1]["content"].endswith(task)


def test_refresh_occurs_once_per_task_and_removes_old_snapshot_when_index_disappears(project, monkeypatch):
    path = write_index(project, "OLD_TASK_INDEX")
    reply = parse_reply({"role": "assistant", "tool_calls": [{
        "id": "read", "type": "function", "function": {
            "name": "bash", "arguments": json.dumps({"command": "inspect", "progress": "Inspect"}),
        },
    }]})

    class EditingModel(Model):
        def query(self, messages):
            result = super().query(messages)
            path.write_text("NEW_TASK_INDEX")
            return result

    model = EditingModel(reply)
    env = SimpleNamespace(cwd=project, execute=lambda command: SimpleNamespace(returncode=0, output="ok"))
    agent = Agent(model, env)
    log = project / "session.jsonl"
    agent.run("First", output=log)
    assert len(model.inputs) == 2
    assert memories(model.inputs[0]) == memories(model.inputs[1])
    assert "OLD_TASK_INDEX" in memories(model.inputs[1])[0]["content"]
    agent.run("Second", output=log)
    assert len(memories(model.inputs[-1])) == 1
    assert "NEW_TASK_INDEX" in memories(model.inputs[-1])[0]["content"]
    assert "OLD_TASK_INDEX" not in json.dumps(model.inputs[-1])
    path.unlink()
    # Prevent EditingModel from recreating the index during the third query.
    monkeypatch.setattr(model, "query", lambda messages: TextReply({"role": "assistant", "content": "Done"}, "Done"))
    result = agent.run("Third", output=log)
    assert not memories(result.messages)
    assert read_session(log)["messages"] == result.messages
    assert [rollout.task for rollout in build_rollouts(log)] == ["First", "Second", "Third"]


def test_multiple_compactions_pin_one_snapshot_without_summarizing_or_reloading_it(project):
    path = write_index(project, "STABLE_MEMORY_SNAPSHOT")
    model = Model()
    agent = make_agent(project, model, max_context_tokens=6000,
                       context_settings=ContextSettings(keep_recent_turns=0))
    result = agent._start_task("Implement the current task", None)
    snapshot = deepcopy(memories(result.messages)[0])
    path.write_text("CHANGED_DURING_TASK")
    for _ in range(2):
        result.messages.append({"role": "assistant", "content": "Older investigation. " * 2000})
        agent._compact(result, "test", None)
        assert memories(result.messages) == [snapshot]
        assert result.messages[0]["content"] == SYSTEM_PROMPT
        assert "CHANGED_DURING_TASK" not in json.dumps(result.messages)
        assert any("Task: Implement the current task" in message["content"] for message in result.messages)
    assert len(model.sources) == 2
    assert all(MEMORY_CONTEXT_MARKER not in json.dumps(source) for source in model.sources)
    assert agent._request_size(result) == estimate_tokens(result.messages)


def test_resume_reuses_logged_snapshot_and_does_not_load_a_changed_index(project):
    path = write_index(project, "ORIGINAL_MEMORY_SNAPSHOT")
    log = project / "session.jsonl"
    with pytest.raises(RuntimeError, match="model unavailable"):
        make_agent(project, Model(RuntimeError("model unavailable"))).run("Explain", output=log)
    path.write_text("CHANGED_MEMORY_SNAPSHOT")
    model = Model()
    result = make_agent(project, model).run("", resume=log, output=log)
    assert result.status == "submitted" and len(memories(model.inputs[0])) == 1
    assert "ORIGINAL_MEMORY_SNAPSHOT" in memories(model.inputs[0])[0]["content"]
    assert "CHANGED_MEMORY_SNAPSHOT" not in json.dumps(model.inputs[0])
    assert read_session(log)["messages"] == result.messages


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file(),
                    reason="Requires the existing macOS bash sandbox")
def test_existing_bash_reads_detail_on_demand_without_approval_or_eager_loading(project):
    _, generated = seed_generated_index(project)
    detail = generated.category_paths["architecture"]
    command = f"cat {shlex.quote(str(detail))}"
    reply = parse_reply({"role": "assistant", "tool_calls": [{
        "id": "memory-read", "type": "function", "function": {
            "name": "bash", "arguments": json.dumps({"command": command, "progress": "Read architecture memory"}),
        },
    }]})
    model = Model(reply)

    def no_approval(*args):
        pytest.fail("Reading memory must not require an access approval")

    result = Agent(model, LocalEnvironment(project), approve_access=no_approval).run("Inspect stored project design")
    assert result.status == "submitted"
    assert "DETAIL_ONLY_TAIL" not in json.dumps(model.inputs[0])
    tools = [message for message in model.inputs[1] if message.get("tool_call_id") == "memory-read"]
    assert len(tools) == 1
    content = json.loads(tools[0]["content"])
    assert content["returncode"] == 0 and "DETAIL_ONLY_TAIL" in content["output"]
    assert not result.access_decisions and len(memories(model.inputs[1])) == 1
