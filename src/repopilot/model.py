import json
import time
from dataclasses import dataclass, field

import litellm


BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the project directory",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}
FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Finish the task and report the result",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
}


class ModelFormatError(ValueError):
    def __init__(self, message: dict, reason: str):
        self.message = message
        super().__init__(reason)


@dataclass(frozen=True)
class ModelReply:
    message: dict
    command: str
    tool_call_id: str


@dataclass(frozen=True)
class FinishReply:
    message: dict
    summary: str


def parse_reply(message: dict) -> ModelReply | FinishReply:
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise ModelFormatError(message, "Expected exactly one bash or finish tool call")
    name = calls[0]["function"]["name"]
    arguments = json.loads(calls[0]["function"]["arguments"])
    if name == "bash":
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ModelFormatError(message, "bash tool call needs a command")
        return ModelReply(message, command, calls[0]["id"])
    if name == "finish":
        summary = arguments.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ModelFormatError(message, "finish tool call needs a summary")
        return FinishReply(message, summary)
    raise ModelFormatError(message, f"Unknown tool: {name}")


@dataclass
class LitellmModel:
    model_name: str
    api_base: str
    api_key: str = field(repr=False)

    def query(self, messages: list[dict]) -> ModelReply | FinishReply:
        for attempt in range(3):
            try:
                response = litellm.completion(
                    model=self.model_name,
                    api_base=self.api_base,
                    api_key=self.api_key,
                    messages=messages,
                    tools=[BASH_TOOL, FINISH_TOOL],
                )
            except (litellm.APIConnectionError, litellm.InternalServerError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
            else:
                return parse_reply(response.choices[0].message.model_dump(mode="json", exclude_none=True))
