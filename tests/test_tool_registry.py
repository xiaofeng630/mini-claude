"""Behavior checks for the extracted tool schemas and model integration."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import litellm

from repopilot.model import LitellmModel, TokenUsage
from repopilot.model_types import ToolCall
from repopilot.tools import ToolRegistry, create_default_registry
from repopilot.tools.schemas import BUILTIN_SCHEMAS


def schema(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Test tool",
            "parameters": {"type": "object", "properties": {"value": {"type": "string"}}},
        },
    }


def completion(message: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(model_dump=lambda **_: message))],
        usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    )


class ToolRegistryTests(unittest.TestCase):
    @staticmethod
    def custom_parser(arguments: dict) -> dict[str, str]:
        return {"value": arguments["value"]}

    def test_default_registry_contains_the_builtin_tools(self):
        registry = create_default_registry()
        names = [item["function"]["name"] for item in registry.schemas()]
        self.assertEqual(names, ["bash", "bash_with_access", "download_file", "finish", "load_skill"])
        self.assertEqual(set(names), set(BUILTIN_SCHEMAS))
        for name in names:
            self.assertEqual(registry.get(name), BUILTIN_SCHEMAS[name])

    def test_registry_defensively_copies_nested_schema_data(self):
        original = schema("custom")
        registry = ToolRegistry()
        registry.register(original, self.custom_parser)
        original["function"]["parameters"]["properties"]["value"]["type"] = "integer"
        self.assertEqual(registry.get("custom")["function"]["parameters"]["properties"]["value"]["type"],
                         "string")
        fetched = registry.get("custom")
        fetched["function"]["description"] = "Changed"
        listed = registry.schemas()
        listed[0]["function"]["description"] = "Changed again"
        self.assertEqual(registry.get("custom")["function"]["description"], "Test tool")

    def test_duplicate_and_unknown_names_raise(self):
        registry = ToolRegistry()
        registry.register(schema("custom"), self.custom_parser)
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(schema("custom"), self.custom_parser)
        with self.assertRaisesRegex(ValueError, "Unknown tool"):
            registry.get("missing")

    def test_custom_tool_needs_parser_before_schema_is_published(self):
        registry = ToolRegistry()
        custom_schema = schema("web_search")
        with self.assertRaisesRegex(ValueError, "Tool web_search requires an argument parser"):
            registry.register(custom_schema)
        self.assertEqual(registry.schemas(), [])
        with self.assertRaisesRegex(ValueError, "Unknown tool: web_search"):
            registry.get("web_search")
        with self.assertRaisesRegex(ValueError, "Unknown tool: web_search"):
            registry.parse("web_search", {"value": "Python"})

        # 失败的注册不占用名称，补齐解析器后可正常注册。
        registry.register(custom_schema, self.custom_parser)
        self.assertEqual(registry.schemas(), [custom_schema])
        self.assertEqual(registry.parse("web_search", {"value": "Python"}), {"value": "Python"})

    def test_noncallable_parser_does_not_leave_partial_registration(self):
        registry = ToolRegistry()
        with self.assertRaisesRegex(ValueError, "callable argument parser"):
            registry.register(schema("custom"), "not a function")
        self.assertEqual(registry.schemas(), [])
        registry.register(schema("custom"), self.custom_parser)
        self.assertEqual(len(registry.schemas()), 1)

    def test_default_registries_are_independent(self):
        first = LitellmModel("openai/test", "https://example.test/v1", "key")
        second = LitellmModel("openai/test", "https://example.test/v1", "key")
        first.registry.register(schema("custom"), self.custom_parser)
        self.assertEqual(len(first.registry.schemas()), 6)
        self.assertEqual(len(second.registry.schemas()), 5)

    def test_model_sends_injected_registry_and_preserves_usage(self):
        registry = ToolRegistry()
        registry.register(schema("finish"))
        model = LitellmModel("openai/test", "https://example.test/v1", "key", registry=registry)
        response = completion({"role": "assistant", "tool_calls": [{
            "id": "finish-1", "function": {"name": "finish", "arguments": '{"summary":"Done"}'},
        }]})
        with patch.object(litellm, "completion", return_value=response) as mocked:
            reply = model.query([{"role": "user", "content": "Finish"}])
        self.assertEqual(mocked.call_args.kwargs["tools"], registry.schemas())
        self.assertEqual(reply, ToolCall("finish", "finish-1", {"summary": "Done"},
                                         response.choices[0].message.model_dump(), TokenUsage(7, 3, 10)))

    def test_custom_tool_with_parser_is_decoded_by_model(self):
        registry = ToolRegistry()
        registry.register(schema("custom"), self.custom_parser)
        model = LitellmModel("openai/test", "https://example.test/v1", "key", registry=registry)
        response = completion({"role": "assistant", "tool_calls": [{
            "id": "custom-1", "function": {"name": "custom", "arguments": '{"value":"x"}'},
        }]})
        with patch.object(litellm, "completion", return_value=response):
            self.assertEqual(model.query([{"role": "user", "content": "Use custom"}]),
                             ToolCall("custom", "custom-1", {"value": "x"},
                                      response.choices[0].message.model_dump(), TokenUsage(7, 3, 10)))


if __name__ == "__main__":
    unittest.main()
