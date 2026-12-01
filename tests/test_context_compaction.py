import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import litellm
from typer.testing import CliRunner

from repopilot import cli
from repopilot.session_log import read_session
from repopilot.agent import Agent, RunResult
from repopilot.context import ContextSettings, estimate_tokens, summary_source
from repopilot.environment import LocalEnvironment, Observation
from repopilot.model import LitellmModel, ModelReply, SummaryReply, TextReply, TokenUsage


# 本文件专测摘要路径；渐进清理与近期保留由 test_progressive_context.py 覆盖。
FULL_ONLY = ContextSettings(keep_recent_turns=0, micro_output_max_chars=16000, micro_error_max_chars=16000)


class CompactionModel:
    def __init__(self):
        self.queries = 0
        self.sources = []

    def query(self, messages):
        self.queries += 1
        if self.queries == 1:
            return TextReply({"role": "assistant", "content": "A" * 8000}, "A" * 8000,
                             TokenUsage(100, 2000, 2100))
        assert len(messages) == 3
        assert "First answer and second task" in messages[1]["content"]
        assert "A" * 100 not in messages[1]["content"]
        return TextReply({"role": "assistant", "content": "Second answer"}, "Second answer",
                         TokenUsage(400, 10, 410))

    def summarize(self, conversation, max_context_tokens):
        self.sources.append((conversation, max_context_tokens))
        return SummaryReply("First answer and second task are related.", TokenUsage(900, 30, 930))


with TemporaryDirectory() as directory:
    repo = Path(directory) / "project"
    repo.mkdir()
    record_path = Path(directory) / "session.json"
    model = CompactionModel()
    agent = Agent(model, LocalEnvironment(repo), max_context_tokens=3000, context_settings=FULL_ONLY)
    first = agent.run("First task", output=record_path)
    assert first.status == "submitted" and not first.compactions
    second = agent.run("Second task", output=record_path)
    assert second.status == "submitted" and second.summary == "Second answer"
    assert len(second.compactions) == 1
    compacted = second.compactions[0]
    assert compacted.reason == "automatic"
    assert compacted.estimated_tokens_after < compacted.estimated_tokens_before
    assert compacted.archived_messages[1]["content"] == "A" * 8000
    source = json.loads(model.sources[0][0])
    assert source[-1]["role"] == "assistant"
    assert second.messages[-2]["content"] == "Task: Second task"
    assert estimate_tokens(source) < 3000
    assert second.token_totals["total_tokens"] == 2100 + 930 + 410
    saved = read_session(record_path)
    assert saved["compactions"][0]["archived_messages"][1]["content"] == "A" * 8000
    assert saved["messages"] == second.messages

    saved["status"] = "error"
    saved["messages"].append({"role": "user", "content": "Retry this task"})
    record_path.write_text(json.dumps(saved))
    resumed, request = RunResult.load_for_resume(record_path, repo)
    assert request == "Second task"
    assert len(resumed.compactions) == 1
    assert resumed.token_totals == second.token_totals


class LargeToolEnvironment:
    def __init__(self, cwd):
        self.cwd = cwd

    def execute(self, command):
        assert command == "show report"
        return Observation("D" * 7000, 0)


class ToolModel:
    def __init__(self):
        self.queries = 0

    def query(self, messages):
        self.queries += 1
        if self.queries == 1:
            return ModelReply({"role": "assistant", "tool_calls": [{
                "id": "report-1", "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"show report"}'},
            }]}, "show report", "report-1", progress="Read the report")
        assert len(messages) == 3 and "Report was read" in messages[1]["content"]
        return TextReply({"role": "assistant", "content": "Report checked"}, "Report checked")

    def summarize(self, conversation, max_context_tokens):
        assert any(item.get("tool_call_id") == "report-1" for item in json.loads(conversation))
        return SummaryReply("Report was read and the task is ready to finish.")


with TemporaryDirectory() as directory:
    repo = Path(directory)
    result = Agent(ToolModel(), LargeToolEnvironment(repo), max_context_tokens=3000, context_settings=FULL_ONLY).run("Read report")
    assert result.summary == "Report checked"
    assert result.compactions[0].archived_messages[-1]["tool_call_id"] == "report-1"
    assert json.loads(result.compactions[0].archived_messages[-1]["content"])["output"] == "D" * 7000


class LimitModel:
    def __init__(self):
        self.queries = 0

    def query(self, messages):
        self.queries += 1
        if self.queries == 1:
            return TextReply({"role": "assistant", "content": "Earlier answer " * 300}, "Earlier answer")
        if self.queries == 2:
            raise litellm.ContextWindowExceededError("Too much context", "test", "openai")
        assert "Recovered context" in messages[1]["content"]
        return TextReply({"role": "assistant", "content": "Recovered"}, "Recovered")

    def summarize(self, conversation, max_context_tokens):
        return SummaryReply("Recovered context")


with TemporaryDirectory() as directory:
    repo = Path(directory)
    agent = Agent(LimitModel(), LocalEnvironment(repo), max_context_tokens=100000, context_settings=FULL_ONLY)
    agent.run("First task")
    result = agent.run("Second task")
    assert result.summary == "Recovered"
    assert result.compactions[0].reason == "provider_limit"


class FailingSummaryModel:
    def query(self, messages):
        return TextReply({"role": "assistant", "content": "B" * 8000}, "B" * 8000)

    def summarize(self, conversation, max_context_tokens):
        raise RuntimeError("summary unavailable")


with TemporaryDirectory() as directory:
    repo = Path(directory)
    agent = Agent(FailingSummaryModel(), LocalEnvironment(repo), max_context_tokens=3000, context_settings=FULL_ONLY)
    result = agent.run("First task")
    try:
        agent.run("Second task")
    except RuntimeError as error:
        assert str(error) == "summary unavailable"
    else:
        raise AssertionError("A failed summary must not replace the conversation")
    assert result.messages[2]["content"] == "B" * 8000
    assert result.messages[-1]["content"] == "Task: Second task"
    assert not result.compactions


original_completion = litellm.completion
try:
    def fake_completion(**kwargs):
        assert "tools" not in kwargs
        assert kwargs["model"] == "openai/test"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Structured summary"))],
            usage={"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
        )

    litellm.completion = fake_completion
    reply = LitellmModel("openai/test", "https://example.com/v1", "secret").summarize("history", 3000)
    assert reply.summary == "Structured summary"
    assert reply.usage == TokenUsage(30, 4, 34)
finally:
    litellm.completion = original_completion


class CLIModel:
    summaries = 0

    def __init__(self, model, api_base, api_key):
        assert api_key == "test-key"

    def query(self, messages):
        if "Task: First" in messages[-1].get("content", ""):
            return TextReply({"role": "assistant", "content": "C" * 8000}, "C" * 8000)
        assert "CLI summary" in messages[1]["content"]
        return TextReply({"role": "assistant", "content": "Done"}, "Done")

    def summarize(self, conversation, max_context_tokens):
        type(self).summaries += 1
        return SummaryReply("CLI summary")


with TemporaryDirectory() as directory:
    repo = Path(directory) / "project"
    home = Path(directory) / "home"
    repo.mkdir()
    home.mkdir()
    settings = home / ".repopilot" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({
        "model": "openai/test", "api_base": "https://example.com/v1",
        "api_key": "test-key", "max_context_tokens": 3000,
        "context": {"keep_recent_turns": 0},
    }))
    old_cwd = Path.cwd()
    old_model = cli.LitellmModel
    try:
        os.chdir(repo)
        cli.LitellmModel = CLIModel
        response = CliRunner().invoke(cli.app, [], input="First\nSecond\n/exit\n",
                                      env={"HOME": str(home)})
        assert response.exit_code == 0, response.output
        assert "Context compacted" in response.output
        assert CLIModel.summaries == 1
        assert "Session tokens" not in response.output
    finally:
        cli.LitellmModel = old_model
        os.chdir(old_cwd)

print("PASS: automatic compaction, recovery, accounting, and tool-free summaries")
