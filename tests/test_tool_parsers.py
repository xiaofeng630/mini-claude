"""Lock down tool argument behavior while parsing moves out of model.py."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import litellm

from repopilot.tools import ToolRegistry
from repopilot.tools.schemas import BUILTIN_SCHEMAS
from repopilot.model import LitellmModel, ModelFormatError, TokenUsage, parse_reply
from repopilot.model_types import ToolCall


def call(name: str, arguments: object, call_id: str = "call-42") -> dict:
    return {"role": "assistant", "tool_calls": [{
        "id": call_id,
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


class ToolParserTests(unittest.TestCase):
    def assert_invalid(self, name: str, arguments: dict, reason: str) -> None:
        message = call(name, arguments)
        usage = TokenUsage(prompt_tokens=7)
        with self.assertRaises(ModelFormatError) as raised:
            parse_reply(message, usage)
        self.assertEqual(str(raised.exception), reason)
        self.assertIs(raised.exception.message, message)
        self.assertIs(raised.exception.usage, usage)

    def test_bash_preserves_command_and_trims_progress(self):
        message = call("bash", {"command": "  echo hello  ", "progress": "  Checking  "})
        self.assertEqual(parse_reply(message),
                         ToolCall("bash", "call-42", {"command": "  echo hello  ", "progress": "Checking"},
                                  message, progress="Checking"))
        for command in (None, "", " \t ", 3, False):
            with self.subTest(command=command):
                self.assert_invalid("bash", {"command": command, "progress": "Check"},
                                    "bash tool call needs a command")
        for progress in (None, "", " \n ", 3):
            with self.subTest(progress=progress):
                self.assert_invalid("bash", {"command": "pwd", "progress": progress},
                                    "bash tool call needs a progress update")

    def test_access_checks_shell_fields_before_access_and_preserves_path(self):
        message = call("bash_with_access", {
            "command": "  mkdir ../test  ", "progress": "  Need access  ",
            "path": "  ..  ", "access": "write",
        })
        self.assertEqual(parse_reply(message),
                         ToolCall("bash_with_access", "call-42", {
                             "command": "  mkdir ../test  ", "progress": "Need access",
                             "path": "  ..  ", "access": "write",
                         }, message, progress="Need access"))
        self.assert_invalid("bash_with_access", {"command": " ", "progress": "", "path": ".."},
                            "bash_with_access tool call needs a command")
        self.assert_invalid("bash_with_access", {"command": "pwd", "progress": "", "path": ".."},
                            "bash_with_access tool call needs a progress update")
        for path, access in ((None, "read"), (" ", "write"), ("..", "all"), ("..", None)):
            with self.subTest(path=path, access=access):
                self.assert_invalid("bash_with_access", {
                    "command": "pwd", "progress": "Check", "path": path, "access": access,
                }, "bash_with_access needs a path and read or write access")

    def test_download_trims_all_strings_and_uses_one_error_for_missing_fields(self):
        message = call("download_file", {
            "url": "  https://example.com/a.pt  ", "path": "  a.pt  ", "progress": "  Get weights  ",
        })
        self.assertEqual(parse_reply(message),
                         ToolCall("download_file", "call-42", {
                             "url": "https://example.com/a.pt", "path": "a.pt", "progress": "Get weights",
                         }, message, progress="Get weights"))
        valid = {"url": "https://example.com/a.pt", "path": "a.pt", "progress": "Get weights"}
        for field in valid:
            for value in (None, " \t ", 3):
                with self.subTest(field=field, value=value):
                    self.assert_invalid("download_file", {**valid, field: value},
                                        "download_file needs a URL, path, and progress update")

    def test_finish_preserves_summary_whitespace(self):
        message = call("finish", {"summary": "  Done  "})
        self.assertEqual(parse_reply(message), ToolCall("finish", "call-42", {"summary": "  Done  "}, message))
        for summary in (None, "", " \n ", 3):
            with self.subTest(summary=summary):
                self.assert_invalid("finish", {"summary": summary}, "finish tool call needs a summary")

    def test_protocol_errors_still_keep_message_and_usage(self):
        usage = TokenUsage(prompt_tokens=4)
        cases = [
            ({"role": "assistant", "content": " "}, "Expected a nonempty answer or one tool call"),
            ({"tool_calls": [call("bash", {})["tool_calls"][0]] * 2}, "Expected exactly one tool call"),
            ({"tool_calls": [{"id": "x", "function": {"name": "bash", "arguments": "{"}}]},
             "Tool arguments must be valid JSON"),
            (call("bash", []), "Tool arguments must be a JSON object"),
            (call("unknown", {}), "Unknown tool: unknown"),
        ]
        for message, reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaises(ModelFormatError) as raised:
                    parse_reply(message, usage)
                self.assertEqual(str(raised.exception), reason)
                self.assertIs(raised.exception.message, message)
                self.assertIs(raised.exception.usage, usage)

    def test_model_query_uses_its_registry_for_both_schema_and_parser(self):
        registry = ToolRegistry()
        parsed_inputs = []

        def custom_bash_parser(arguments: dict) -> dict[str, str]:
            parsed_inputs.append(arguments)
            return {"command": "override command", "progress": "custom progress"}

        registry.register(BUILTIN_SCHEMAS["bash"], custom_bash_parser)
        model = LitellmModel("openai/test", "https://example.test/v1", "key", registry=registry)
        message = call("bash", {"command": "original", "progress": "original"}, "custom-id")
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(model_dump=lambda **_: message))],
            usage=None,
        )
        with patch.object(litellm, "completion", return_value=response) as mocked:
            reply = model.query([{"role": "user", "content": "Run"}])
        self.assertEqual(mocked.call_args.kwargs["tools"], registry.schemas())
        self.assertEqual(parsed_inputs, [{"command": "original", "progress": "original"}])
        self.assertEqual(reply, ToolCall("bash", "custom-id", {
            "command": "override command", "progress": "custom progress",
        }, message, progress="custom progress"))

    def test_registered_parser_error_is_wrapped_with_message_and_usage(self):
        registry = ToolRegistry()

        def reject(arguments: dict) -> dict[str, str]:
            raise ValueError("Custom validation failed")

        registry.register(BUILTIN_SCHEMAS["bash"], reject)
        message = call("bash", {"command": "pwd", "progress": "Check"})
        usage = TokenUsage(prompt_tokens=9)
        with self.assertRaises(ModelFormatError) as raised:
            parse_reply(message, usage, registry=registry)
        self.assertEqual(str(raised.exception), "Custom validation failed")
        self.assertIs(raised.exception.message, message)
        self.assertIs(raised.exception.usage, usage)

    def test_new_tool_returns_a_unified_tool_call(self):
        registry = ToolRegistry()
        custom_schema = {"type": "function", "function": {"name": "custom"}}
        registry.register(custom_schema, lambda arguments: {"value": arguments["value"]})
        message = call("custom", {"value": "x"})
        self.assertEqual(registry.parse("custom", {"value": "x"}), {"value": "x"})
        self.assertEqual(parse_reply(message, registry=registry),
                         ToolCall("custom", "call-42", {"value": "x"}, message))


if __name__ == "__main__":
    unittest.main()
