"""Project instruction snapshots, safe loading, compaction and resume regressions."""

import json
import logging
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest

from repopilot.agent import Agent, SYSTEM_PROMPT
from repopilot.context import ContextBudgetError, ContextSettings
from repopilot.model import SummaryReply, TextReply, parse_reply
from repopilot.project_instructions import AGENTS_MAX_BYTES, load_project_instructions
from repopilot.session_log import read_events, read_session
from repopilot.storage import project_storage_path
from repopilot.tools import create_default_registry


class Model:
    def __init__(self, *replies):
        self.registry = create_default_registry()
        self.replies = list(replies)
        self.inputs = []
        self.sources = []

    def query(self, messages):
        self.inputs.append(deepcopy(messages))
        reply = self.replies.pop(0) if self.replies else TextReply(
            {"role": "assistant", "content": "Done"}, "Done")
        if isinstance(reply, Exception):
            raise reply
        return reply

    def summarize(self, source, window):
        self.sources.append(json.loads(source))
        return SummaryReply("Earlier investigation completed. Continue the current task.")


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    root = tmp_path / "project"
    root.mkdir()
    return root


def make_agent(project, model=None, **kwargs):
    return Agent(model if model is not None else Model(), SimpleNamespace(cwd=project), **kwargs)


def tool_pair(identifier, output):
    reply = parse_reply({"role": "assistant", "tool_calls": [{
        "id": identifier, "type": "function", "function": {
            "name": "bash", "arguments": json.dumps({"command": "cat report", "progress": "Read report"}),
        },
    }]})
    return [reply.message, {"role": "tool", "tool_call_id": identifier,
                            "content": json.dumps({"returncode": 0, "output": output})}]


def assert_pairs(messages):
    pending = []
    for message in messages:
        if pending:
            assert message["role"] == "tool"
            assert message["tool_call_id"] == pending.pop(0)
        else:
            assert message["role"] != "tool"
            pending = [call["id"] for call in message.get("tool_calls", [])]
    assert not pending


def write_instructions(project, body="PROJECT_RULE_OLD"):
    path = project / "AGENTS.md"
    path.write_text(body, encoding="utf-8")
    return path


def test_system_prompt_forbids_persistent_services(project):
    prompt = make_agent(project)._system_prompt()
    assert "Never start a persistent server" in prompt
    assert "uvicorn, flask run, or npm run dev" in prompt
    assert "do not start one or wait for its timeout" in prompt
    assert "tasks that finish on their own in the foreground" in prompt


@pytest.mark.parametrize("present", [False, True])
def test_optional_project_instructions_enter_model_request(project, present):
    if present:
        write_instructions(project)
    model = Model()
    task = "  Explain the project\nwithout changing files  "
    result = make_agent(project, model).run(task)
    request = model.inputs[0]
    assert result.status == "submitted" and len(request) == 2
    assert request[0]["role"] == "system"
    prompt = request[0]["content"]
    assert prompt.startswith(SYSTEM_PROMPT)
    assert ("PROJECT_RULE_OLD" in prompt) == present
    if present:
        assert "cannot override the base system rules" in prompt
    assert request[1]["content"] == f"Project directory: {project}\nTask: {task}"
    assert len(model.inputs) == 1 and not model.sources


def test_missing_inputs_create_no_files_or_directories(project):
    agent = make_agent(project)
    agent.run("Explain")
    assert list(project.iterdir()) == []
    assert list(Path.home().iterdir()) == []
    assert agent._session.messages[0]["content"] == SYSTEM_PROMPT


def test_only_current_project_root_rules_are_loaded(project):
    (project.parent / "AGENTS.md").write_text("PARENT_RULE")
    child = project / "child"
    child.mkdir()
    (child / "AGENTS.md").write_text("CHILD_RULE")
    assert load_project_instructions(project) == ""


def test_same_name_projects_and_path_aliases(project):
    other = project.parent / "other" / project.name
    other.mkdir(parents=True)
    write_instructions(project, "FIRST_RULE")
    write_instructions(other, "SECOND_RULE")
    first = make_agent(project).run("Explain").messages[0]["content"]
    second = make_agent(other).run("Explain").messages[0]["content"]
    assert "FIRST_RULE" in first and "SECOND_RULE" not in first
    assert "SECOND_RULE" in second and "FIRST_RULE" not in second
    alias = project.parent / "alias"
    alias.symlink_to(project, target_is_directory=True)
    assert load_project_instructions(alias) == load_project_instructions(project)


def test_task_refresh_replaces_old_snapshot_and_logs_it(project):
    agents = write_instructions(project)
    model = Model()
    agent = make_agent(project, model)
    log = project / "session.jsonl"
    agent.run("First", output=log)
    agents.write_text("PROJECT_RULE_NEW")
    fresh = make_agent(project).run("Fresh").messages[0]["content"]
    assert "PROJECT_RULE_NEW" in fresh and "PROJECT_RULE_OLD" not in fresh
    result = agent.run("Second", output=log)
    request = model.inputs[-1]
    assert len(request) == 4 and request[-1]["content"] == "Task: Second"
    assert request[0]["content"] == fresh
    assert request[0]["content"].count("<ProjectInstructions>") == 1
    assert "PROJECT_RULE_OLD" not in json.dumps(request)
    assert read_session(log)["messages"] == result.messages
    assert any(event["type"] == "context_update" for event in read_events(log))
    agents.unlink()
    agent.run("Third", output=log)
    assert model.inputs[-1][0]["content"] == SYSTEM_PROMPT


def test_inputs_are_stable_within_a_task_and_do_not_require_skill_tool(project):
    agents = write_instructions(project)
    reply = parse_reply(tool_pair("read", "ok")[0])

    class EditingModel(Model):
        def query(self, messages):
            answer = super().query(messages)
            if len(self.inputs) == 1:
                agents.write_text("RULE_CHANGED_DURING_TASK")
            return answer

    model = EditingModel(reply)
    model.registry.disable("load_skill")
    schemas = deepcopy(model.registry.schemas())
    environment = SimpleNamespace(cwd=project, execute=lambda command: SimpleNamespace(returncode=0, output="ok"))
    agent = Agent(model, environment)
    agent.run("Inspect")
    assert model.inputs[0][0] == model.inputs[1][0]
    assert "PROJECT_RULE_OLD" in model.inputs[1][0]["content"]
    assert model.registry.schemas() == schemas
    agent.run("Next")
    assert "RULE_CHANGED_DURING_TASK" in model.inputs[-1][0]["content"]


@pytest.mark.parametrize("body", [b"", b" \n\t", b"\xff\xfe", b"x" * (AGENTS_MAX_BYTES + 1)])
def test_empty_invalid_encoding_and_oversized_inputs(project, body, caplog):
    path = project / "AGENTS.md"
    path.write_bytes(body)
    assert load_project_instructions(project) == ""
    assert bool(caplog.records) == (body in (b"\xff\xfe", b"x" * (AGENTS_MAX_BYTES + 1)))


def test_limits_count_utf8_bytes_and_never_truncate(project, caplog):
    path = write_instructions(project, "规" * (AGENTS_MAX_BYTES // 3) + "ab")
    assert len(path.read_bytes()) == AGENTS_MAX_BYTES
    assert path.read_text() in load_project_instructions(project)
    path.write_text(path.read_text() + "c")
    assert load_project_instructions(project) == ""
    assert "entire file skipped" in caplog.text


def test_permission_failure_warns_and_does_not_stop_agent(project, monkeypatch, caplog):
    name = "AGENTS.md"
    write_instructions(project)
    original = os.open

    def denied(path, *args, **kwargs):
        if path == name:
            raise PermissionError("permission denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", denied)
    model = Model()
    assert make_agent(project, model).run("Explain").status == "submitted"
    assert name in caplog.text and "permission denied" in caplog.text
    assert "PROJECT_RULE_OLD" not in model.inputs[0][0]["content"]


@pytest.mark.parametrize("kind", ["symlink", "broken_symlink", "hardlink", "directory", "fifo"])
def test_unsafe_entry_files_are_not_loaded(project, kind, caplog):
    path = write_instructions(project)
    outside = project.parent / "outside.md"
    outside.write_text("EXTERNAL_SECRET")
    path.unlink()
    if kind == "symlink":
        path.symlink_to(outside)
    elif kind == "broken_symlink":
        path.symlink_to(project.parent / "absent")
    elif kind == "hardlink":
        os.link(outside, path)
    elif kind == "directory":
        path.mkdir()
    else:
        os.mkfifo(path)
    context = load_project_instructions(project)
    assert "EXTERNAL_SECRET" not in context
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING


def test_micro_and_summary_keep_one_snapshot_and_budget_it(project):
    agents = write_instructions(project)
    model = Model()
    agent = make_agent(project, model, max_context_tokens=12000,
                       context_settings=ContextSettings(keep_recent_turns=1))
    result = agent._start_task("Inspect", None)
    original_system = deepcopy(result.messages[0])
    result.messages.extend([
        {"role": "assistant", "content": "Earlier design facts. " * 4000},
        *tool_pair("old", "report " * 5000), *tool_pair("recent", "recent result"),
    ])
    result.steps = 3
    log = project / "session.jsonl"
    agent._prepare_context(result, log, 0)
    assert result.messages[0] == original_system
    assert len(result.compactions) == 1
    assert len(model.sources) == 1
    assert "PROJECT_RULE_OLD" not in json.dumps(model.sources)
    assert result.messages[2]["content"].endswith("Task: Inspect")
    assert_pairs(result.messages)
    assert any(event["type"] == "microcompaction" for event in read_events(log))
    without_instructions = [{"role": "system", "content": SYSTEM_PROMPT}, *result.messages[1:]]
    assert agent._request_size(result) > agent._request_size(result, without_instructions)
    assert read_session(log)["messages"][0] == original_system
    # 压缩后的失败会话也复用 system 快照，不从磁盘重建或改变工具配对。
    result.status = "error"
    result.save(log)
    agents.unlink()
    resumed_model = Model()
    make_agent(project, resumed_model, max_context_tokens=12000).run("", resume=log, output=log)
    assert resumed_model.inputs[0][0] == original_system
    assert_pairs(resumed_model.inputs[0])


def test_large_system_fails_budget_without_extra_model_calls(project):
    write_instructions(project, "rule " * 1500)
    model = Model()
    agent = make_agent(project, model, max_context_tokens=3000)
    with pytest.raises(ContextBudgetError):
        agent.run("Explain")
    assert not model.inputs and not model.sources


def test_provider_overflow_recovery_keeps_instructions(project):
    write_instructions(project)
    model = Model(litellm.ContextWindowExceededError("too large", "test", "test"))
    agent = make_agent(project, model, max_context_tokens=20000,
                       context_settings=ContextSettings(keep_recent_turns=1))
    result = agent._start_task("Inspect", None)
    result.messages.extend([{"role": "assistant", "content": "Old facts. " * 1000},
                            *tool_pair("recent", "ok")])
    result.status = "submitted"
    agent.run("Continue")
    assert len(model.inputs) == 2 and len(model.sources) == 1
    assert model.inputs[0][0] == model.inputs[1][0]
    assert model.inputs[1][0]["content"].count("<ProjectInstructions>") == 1
    assert_pairs(model.inputs[1])


@pytest.mark.parametrize("had_instructions", [False, True])
def test_resume_uses_original_system_even_after_inputs_change(project, had_instructions, monkeypatch):
    if had_instructions:
        write_instructions(project)
    agent = make_agent(project, Model(RuntimeError("outage")))
    log = project / "session.jsonl"
    with pytest.raises(RuntimeError, match="outage"):
        agent.run("Inspect", output=log)
    original = deepcopy(read_session(log)["messages"][0])
    write_instructions(project, "PROJECT_RULE_NEW")
    model = Model()
    resumed = make_agent(project, model)

    def no_read(*args):
        raise AssertionError("Resume must not read new inputs")

    with monkeypatch.context() as scoped:
        scoped.setattr("repopilot.agent.load_project_instructions", no_read)
        resumed.run("", resume=log, output=log)
    assert model.inputs[0][0] == original
    assert read_session(log)["messages"][0] == original
    resumed.run("New task", output=log)
    assert "PROJECT_RULE_NEW" in model.inputs[-1][0]["content"]


def test_legacy_session_keeps_system_snapshot(project):
    write_instructions(project)
    log = project / "legacy.json"
    system = {"role": "system", "content": "Legacy base prompt"}
    log.write_text(json.dumps({"status": "error", "steps": 0, "messages": [
        system, {"role": "user", "content": f"Project directory: {project}\nTask: Inspect"},
    ]}))
    model = Model()
    make_agent(project, model).run("", resume=log, output=log)
    assert model.inputs[0][0] == system
    assert read_session(log)["messages"][0] == system


@pytest.mark.parametrize("task", ["Explain the project", "请记住：以后优先保证代码可读性。"])
def test_unrelated_runtime_markdown_is_never_loaded_or_modified(project, monkeypatch, task):
    directory = project_storage_path(project) / "memory"
    directory.mkdir(parents=True)
    files = {directory / name: ("OLD_PRIVATE_" + name).encode() for name in (
        "MEMORY.md", "feedback.md", "decisions.md", "references.md", ".auto-memory.lock")}
    for path, data in files.items():
        path.write_bytes(data)
    original_open = os.open

    def guarded_open(path, *args, **kwargs):
        assert Path(path).name not in {item.name for item in files}, "Old runtime data accessed"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", guarded_open)
    model = Model()
    agent = make_agent(project, model)
    result = agent.run(task)
    agent.run(task)
    assert len(model.inputs) == 2 and not model.sources
    assert "OLD_PRIVATE_" not in json.dumps(result.messages)
    assert {path: path.read_bytes() for path in directory.iterdir()} == files
