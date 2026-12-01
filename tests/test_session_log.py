"""The journal keeps original events while the model context can be replaced."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.agent import Agent, RunResult
from repopilot.context import ContextSettings
from repopilot.environment import Observation
from repopilot.model import ModelReply, SummaryReply, TextReply, TokenUsage
from repopilot.session_log import read_events, read_session
from repopilot.storage import new_session_path


class Environment:
    def __init__(self, cwd: Path):
        self.cwd = cwd

    def execute(self, command: str) -> Observation:
        assert command == "printf report"
        return Observation("report", 0)


class Model:
    def __init__(self):
        self.calls = 0

    def query(self, messages: list[dict]):
        self.calls += 1
        if self.calls == 1:
            return ModelReply({"role": "assistant", "tool_calls": [{
                "id": "read-1", "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"printf report"}'},
            }]}, "printf report", "read-1", TokenUsage(10, 2, 12))
        if self.calls == 2:
            assert json.loads(messages[-1]["content"])["output"] == "report"
            return TextReply({"role": "assistant", "content": "A" * 8000}, "A" * 8000,
                             TokenUsage(20, 4, 24))
        assert "Earlier report" in messages[1]["content"]
        assert "A" * 100 not in messages[1]["content"]
        return TextReply({"role": "assistant", "content": "Done"}, "Done",
                         TokenUsage(30, 3, 33))

    def summarize(self, conversation: str, max_context_tokens: int):
        return SummaryReply("Earlier report and answer.", TokenUsage(40, 5, 45))


with TemporaryDirectory() as directory:
    root = Path(directory)
    repo = root / "project"
    repo.mkdir()
    home = root / "home"
    home.mkdir()
    path = new_session_path(repo, home)
    assert path.suffix == ".jsonl"
    agent = Agent(Model(), Environment(repo), max_context_tokens=3000,
                  context_settings=ContextSettings(keep_recent_turns=0))
    agent.run("Read report", output=path)
    result = agent.run("Continue", output=path)
    assert result.status == "submitted" and result.compactions
    events = read_events(path)
    assert len(events) == len(path.read_text().splitlines())
    assert len({event["id"] for event in events}) == len(events)
    assert all(event["session_id"] == path.stem for event in events)
    assert [event["parent_id"] for event in events] == [None] + [event["id"] for event in events[:-1]]

    calls = {event["tool_call_id"]: event for event in events if event["type"] == "tool_call"}
    assert calls["read-1"]["action"]["command"] == "printf report"
    tool_result = next(event for event in events if event["type"] == "message"
                       and event["message"].get("tool_call_id") == "read-1")
    assert tool_result["tool_call_event_id"] == calls["read-1"]["id"]
    assert json.loads(tool_result["message"]["content"])["output"] == "report"

    responses = [event for event in events if event["type"] == "message"
                 and event["message"].get("role") == "assistant"]
    assert any(event["message"].get("content") == "A" * 8000 for event in responses)
    assert any(event["type"] == "context_update" for event in events)
    state = read_session(path)
    assert state["messages"] == result.messages
    assert all("A" * 100 not in str(message) for message in state["messages"])
    assert state["token_totals"]["total_tokens"] == 12 + 24 + 45 + 33
    assert [event["record"]["usage"]["total_tokens"] for event in events
            if event["type"] == "model_call"] == [12, 24, 33]
    assert path.stat().st_mode & 0o777 == 0o600

    message_count = sum(event["type"] == "message" for event in events)
    result.save(path)
    assert sum(event["type"] == "message" for event in read_events(path)) == message_count


class ErrorAfterCompaction:
    def __init__(self):
        self.calls = 0

    def query(self, messages: list[dict]):
        self.calls += 1
        if self.calls == 1:
            return TextReply({"role": "assistant", "content": "B" * 8000}, "B" * 8000)
        assert "Earlier task" in messages[1]["content"]
        raise RuntimeError("model unavailable")

    def summarize(self, conversation: str, max_context_tokens: int):
        return SummaryReply("Earlier task was answered.")


with TemporaryDirectory() as directory:
    repo = Path(directory) / "project"
    repo.mkdir()
    path = Path(directory) / "session.jsonl"
    agent = Agent(ErrorAfterCompaction(), Environment(repo), max_context_tokens=3000,
                  context_settings=ContextSettings(keep_recent_turns=0))
    agent.run("First task", output=path)
    try:
        agent.run("Second task", output=path)
    except RuntimeError as error:
        assert str(error) == "model unavailable"
    else:
        raise AssertionError("Expected the second model call to fail")
    resumed, task = RunResult.load_for_resume(path, repo)
    assert task == "Second task" and resumed.compactions
    assert "Earlier task" in resumed.messages[1]["content"]
    assert any(event["type"] == "message" and event["message"].get("content") == "B" * 8000
               for event in read_events(path))

with TemporaryDirectory() as directory:
    repo = Path(directory) / "project"
    repo.mkdir()
    path = Path(directory) / "old.json"
    old = {
        "status": "error", "steps": 0, "project_directory": str(repo),
        "messages": [
            {"role": "system", "content": "Test"},
            {"role": "user", "content": f"Project directory: {repo}\nTask: Old task"},
        ],
    }
    path.write_text(json.dumps(old))
    resumed, task = RunResult.load_for_resume(path, repo)
    assert task == "Old task"
    resumed.save(path)
    assert json.loads(path.with_name("old.json.legacy").read_text()) == old
    assert read_session(path)["messages"] == old["messages"]
    assert read_events(path)[0]["type"] == "message"

print("PASS: append-only session IDs, tool links, usage, replay, and preserved pre-compaction history")
