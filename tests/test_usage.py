import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import litellm

from repopilot.session_log import read_events, read_session
from repopilot.agent import Agent, RunResult
from repopilot.environment import LocalEnvironment
from repopilot.model import LitellmModel, ModelFormatError, TokenUsage, parse_reply


def response(message: dict, usage: dict | None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(model_dump=lambda **_: message))],
        usage=usage,
    )


finish = {"role": "assistant", "tool_calls": [
    {"id": "done", "function": {"name": "finish", "arguments": '{"summary":"done"}'}}
]}
first_usage = {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "total_tokens": 120,
    "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 30},
}
second_usage = SimpleNamespace(
    prompt_tokens=150,
    completion_tokens=10,
    total_tokens=160,
    prompt_tokens_details=SimpleNamespace(cached_tokens=50, cache_write_tokens=None),
)
responses = iter([
    response({"role": "assistant", "content": ""}, first_usage),
    response(finish, second_usage),
])
original_completion = litellm.completion
try:
    litellm.completion = lambda **_: next(responses)
    with TemporaryDirectory() as directory:
        repo = Path(directory) / "repo"
        repo.mkdir()
        output = Path(directory) / "run.json"
        result = Agent(LitellmModel("openai/test", "http://localhost", "key"), LocalEnvironment(repo)).run(
            "Summarize", output=output
        )
        assert result.status == "submitted" and result.steps == 2
        assert result.token_totals == {
            "prompt_tokens": 250,
            "completion_tokens": 30,
            "total_tokens": 280,
            "cache_read_tokens": 50,
            "cache_write_tokens": 30,
        }
        saved = read_session(output)
        assert saved["token_totals"] == result.token_totals
        assert [call["step"] for call in saved["model_calls"]] == [1, 2]
        assert saved["model_calls"][0]["usage"]["cache_read_tokens"] == 0
        assert saved["model_calls"][1]["usage"]["cache_write_tokens"] is None
        assert all(call["duration_seconds"] >= 0 for call in saved["model_calls"])
        assert any(event["type"] == "invalid_model_response" for event in read_events(output))

        interrupted = read_session(output)
        interrupted["status"] = "error"
        interrupted["messages"] = interrupted["messages"][:2] + [{"role": "user", "content": "Continue"}]
        output.write_text(json.dumps(interrupted))
        resumed, _ = RunResult.load_for_resume(output, repo)
        assert resumed.model_calls == result.model_calls
        assert resumed.token_totals == result.token_totals

        for call in interrupted["model_calls"]:
            for name in ("finish_reason", "max_output_tokens", "reasoning_tokens"):
                del call[name]
        output.write_text(json.dumps(interrupted))
        resumed, _ = RunResult.load_for_resume(output, repo)
        assert resumed.model_calls == result.model_calls

        old = interrupted.copy()
        old.pop("model_calls")
        old.pop("token_totals")
        output.write_text(json.dumps(old))
        resumed, _ = RunResult.load_for_resume(output, repo)
        assert resumed.model_calls == []
        assert all(value is None for value in resumed.token_totals.values())
finally:
    litellm.completion = original_completion

assert TokenUsage.from_response(SimpleNamespace(usage=None)) is None
assert TokenUsage.from_response(SimpleNamespace(usage={"prompt_tokens": 4})) == TokenUsage(prompt_tokens=4)
try:
    parse_reply({"tool_calls": [{"function": {"name": "bash", "arguments": "{"}}]}, TokenUsage(prompt_tokens=4))
except ModelFormatError as error:
    assert error.usage == TokenUsage(prompt_tokens=4)
else:
    raise AssertionError("Malformed tool arguments must preserve reported usage")
print("PASS: model usage, malformed replies, run totals, and old-record compatibility")
