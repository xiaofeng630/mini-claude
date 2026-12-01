"""连续格式错误的有限重试、有效回复清零和 Session 错误检查点。"""

import json

import pytest

from repopilot.model import ModelFormatError, TokenUsage
from repopilot.session_log import read_events, read_session
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from repopilot.agent import Agent
from repopilot.model import TextReply, parse_reply
from repopilot.tools import create_default_registry


class Model:
    def __init__(self, *, replies=None):
        self.registry = create_default_registry()
        self.replies = list(replies or [])
        self.inputs = []

    def query(self, messages):
        self.inputs.append(deepcopy(messages))
        reply = self.replies.pop(0) if self.replies else TextReply(
            {"role": "assistant", "content": "Done"}, "Done")
        if isinstance(reply, BaseException):
            raise reply
        return reply


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    return root


def make_agent(project, model):
    environment = SimpleNamespace(cwd=project, execute=lambda command: SimpleNamespace(output="ok", returncode=0))
    return Agent(model, environment)


def call(name="bash", identifier="command", **arguments):
    if not arguments:
        arguments = {"command": "cat report", "progress": "Read report"}
    return parse_reply({"role": "assistant", "tool_calls": [{
        "id": identifier, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]})



def invalid_reply():
    """模拟无效工具参数，保留已计费用量；主循环不能执行这个工具调用。"""
    return ModelFormatError({"role": "assistant", "content": None, "tool_calls": [{
        "id": "malformed", "type": "function",
        "function": {"name": "bash", "arguments": "invalid JSON"},
    }]}, "Tool arguments must be valid JSON", TokenUsage(3, 1, 4))


def test_three_consecutive_format_errors_stop_without_a_fourth_request_and_save_session(project, capsys):
    model = Model(replies=[invalid_reply(), invalid_reply(), invalid_reply()])
    agent = make_agent(project, model)
    agent.environment.execute = lambda *args: pytest.fail("Malformed tool calls must not execute")
    log = project / "session.jsonl"

    with pytest.raises(ModelFormatError, match="3 consecutive times"):
        agent.run("检查项目", output=log)

    assert len(model.inputs) == 3
    saved = read_session(log)
    assert saved["status"] == "error" and saved["steps"] == 3
    assert saved["error"] == "ModelFormatError: Model returned invalid responses 3 consecutive times"
    assert len(saved["model_calls"]) == 3 and saved["token_totals"]["total_tokens"] == 12
    assert saved["messages"][-1]["role"] == "user"
    assert all(not message.get("tool_calls") for message in saved["messages"])
    failures = [event for event in read_events(log) if event["type"] == "invalid_model_response"]
    assert [event["step"] for event in failures] == [1, 2, 3]
    assert capsys.readouterr().out.count("asking it to retry") == 2


def test_two_format_errors_then_normal_answer_complete_normally(project):
    model = Model(replies=[invalid_reply(), invalid_reply()])
    result = make_agent(project, model).run("检查项目")
    assert result.status == "submitted" and result.summary == "Done" and result.steps == 3
    assert len(model.inputs) == 3 and result.error is None


def test_valid_tool_reply_resets_consecutive_count_before_later_format_errors(project):
    model = Model(replies=[invalid_reply(), invalid_reply(), call(), invalid_reply(), invalid_reply()])
    result = make_agent(project, model).run("检查项目")
    assert result.status == "submitted" and result.steps == 6 and result.error is None
    assert len(model.inputs) == 6
    results = [message for message in result.messages if message["role"] == "tool"]
    assert len(results) == 1 and results[0]["tool_call_id"] == "command"
    assert json.loads(results[0]["content"]) == {"returncode": 0, "output": "ok"}


def test_normal_answer_resets_count_between_tasks(project):
    model = Model(replies=[invalid_reply(), invalid_reply()])
    agent = make_agent(project, model)
    agent.run("第一次检查")
    model.replies = [invalid_reply(), invalid_reply()]
    result = agent.run("第二次检查")
    assert result.status == "submitted" and result.steps == 6
    assert len(model.inputs) == 6


def test_explicit_resume_after_limit_has_a_fresh_bounded_attempt_budget(project):
    model = Model(replies=[invalid_reply(), invalid_reply(), invalid_reply()])
    agent = make_agent(project, model)
    log = project / "session.jsonl"
    with pytest.raises(ModelFormatError):
        agent.run("检查项目", output=log)
    model.replies = [invalid_reply(), invalid_reply()]
    result = agent.run("", resume=log, output=log)
    assert result.status == "submitted" and result.steps == 6
    saved = read_session(log)
    assert len(model.inputs) == 6 and len(saved["model_calls"]) == 6
    assert saved["status"] == "submitted" and saved["error"] is None
    assert saved["token_totals"]["total_tokens"] == 20

