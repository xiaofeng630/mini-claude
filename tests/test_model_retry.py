from types import SimpleNamespace

import litellm

from repopilot.model import LitellmModel, ModelFormatError
from repopilot.model_types import ToolCall


class CompletionSequence:
    def __init__(self, *outcomes):
        self.outcomes = outcomes
        self.calls = 0

    def __call__(self, **kwargs):
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(model_dump=lambda **_: outcome))])


finish = {"tool_calls": [{"id": "done", "function": {"name": "finish", "arguments": '{"summary": "done"}'}}]}
model = LitellmModel("openai/test", "http://localhost", "test-key")
original_completion = litellm.completion
try:
    completion = CompletionSequence(litellm.InternalServerError("Connection error", "openai", "test"), finish)
    litellm.completion = completion
    reply = model.query([])
    assert reply == ToolCall("finish", "done", {"summary": "done"}, finish)
    assert completion.calls == 2

    completion = CompletionSequence(*(litellm.APIConnectionError("Connection error", "openai", "test") for _ in range(3)))
    litellm.completion = completion
    try:
        model.query([])
    except litellm.APIConnectionError:
        assert completion.calls == 3
    else:
        raise AssertionError("Connection errors must propagate after three attempts")

    completion = CompletionSequence({"content": ""}, finish)
    litellm.completion = completion
    try:
        model.query([])
    except ModelFormatError:
        assert completion.calls == 1
    else:
        raise AssertionError("Invalid tool calls must not trigger a connection retry")
finally:
    litellm.completion = original_completion

print("PASS: transient model errors retry; exhausted errors and malformed replies do not")
