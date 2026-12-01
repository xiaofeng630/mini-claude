"""Independent checks for tool execution contracts and registration."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.environment import Observation
from repopilot.model_types import ToolCall
from repopilot.tools import ToolRegistry, create_default_executor, create_default_registry
from repopilot.tools.builtins import execute_bash, execute_finish
from repopilot.tools.executor import ToolExecutor
from repopilot.tools.schemas import BUILTIN_SCHEMAS
from repopilot.tools.types import AccessAudit, DownloadAudit, ToolContext, ToolResult


class Environment:
    def __init__(self, cwd: Path):
        self.cwd = cwd
        self.commands = []

    def execute(self, command):
        self.commands.append(command)
        return Observation("output", 7)


def schema(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


class ToolExecutorTests(unittest.TestCase):
    def test_bash_uses_context_environment_and_preserves_observation(self):
        with TemporaryDirectory() as directory:
            environment = Environment(Path(directory))
            context = ToolContext(environment)
            executor = ToolExecutor()
            executor.register("bash", execute_bash)
            call = ToolCall("bash", "call-1", {"command": "  echo hi  "},
                            {"role": "assistant"})
            self.assertEqual(executor.execute(call, context),
                             ToolResult({"returncode": 7, "output": "output"}))
            self.assertEqual(environment.commands, ["  echo hi  "])

    def test_registration_is_atomic_and_registry_validation_rejects_missing_executor(self):
        executor = ToolExecutor()
        with self.assertRaisesRegex(ValueError, "must be callable"):
            executor.register("bash", None)
        self.assertEqual(executor.names(), frozenset())
        executor.register("bash", execute_bash)
        with self.assertRaisesRegex(ValueError, "Duplicate tool executor: bash"):
            executor.register("bash", execute_bash)
        registry = ToolRegistry()
        registry.register(schema("bash"), lambda arguments: arguments)
        registry.register(schema("finish"), lambda arguments: arguments)
        with self.assertRaisesRegex(ValueError, r"No executor for advertised tool\(s\): finish"):
            executor.validate_registry(registry)
        executor.register("finish", lambda arguments, context: ToolResult({"status": "finished"}))
        executor.validate_registry(registry)

    def test_unknown_tool_and_audit_result(self):
        with TemporaryDirectory() as directory:
            executor = ToolExecutor()
            with self.assertRaisesRegex(ValueError, "No executor for tool: custom"):
                executor.execute(ToolCall("custom", "id", {}, {}), ToolContext(Environment(Path(directory))))
        result = ToolResult({"status": "finished"}, True, "Done", [
            AccessAudit("/tmp", "write", "mkdir /tmp/test", False),
            DownloadAudit("https://example.com/a", "a", True),
        ])
        self.assertTrue(result.is_terminal)
        self.assertEqual(result.summary, "Done")
        self.assertEqual(len(result.events), 2)

    def test_default_registry_and_executor_cover_the_same_tools(self):
        registry = create_default_registry()
        executor = create_default_executor()
        self.assertEqual(registry.schemas(), list(BUILTIN_SCHEMAS.values()))
        self.assertEqual(executor.names(),
                         frozenset(schema["function"]["name"] for schema in registry.schemas()))
        executor.validate_registry(registry)
        result = execute_finish({"summary": "  Done  "}, ToolContext(Environment(Path.cwd())))
        self.assertEqual(result, ToolResult({"status": "finished", "summary": "  Done  "},
                                            is_terminal=True, summary="  Done  "))


if __name__ == "__main__":
    unittest.main()
