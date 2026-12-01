"""Run the Agent with the unified ToolCall returned by parse_reply."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.agent import Agent
from repopilot.environment import Observation
from repopilot.model import TokenUsage, parse_reply
from repopilot.model_types import ToolCall
from repopilot.session_log import read_events
from repopilot.tools import create_default_executor, create_default_registry
from repopilot.tools.types import ToolResult


def tool(name: str, call_id: str, arguments: dict[str, str], usage=None) -> ToolCall:
    message = {"role": "assistant", "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}
    if name == "custom":
        return ToolCall(name, call_id, arguments, message, usage)
    reply = parse_reply(message, usage)
    assert isinstance(reply, ToolCall)
    return reply


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = list(replies)

    def query(self, messages):
        return self.replies.pop(0)


class FakeEnvironment:
    def __init__(self, cwd: Path, *, download_result: Observation | None = None,
                 interrupt: bool = False):
        self.cwd = cwd
        self.executions = []
        self.downloads = []
        self.download_result = download_result or Observation("downloaded", 0)
        self.interrupt = interrupt

    def execute(self, command, *, extra_path=None, access=None):
        self.executions.append((command, extra_path, access))
        if self.interrupt:
            raise KeyboardInterrupt
        return Observation("command output", 0)

    def download(self, url, path):
        self.downloads.append((url, path))
        return self.download_result


class AgentToolCallTests(unittest.TestCase):
    def test_timed_out_bash_result_is_returned_to_model_and_run_continues(self):
        class TimedOutEnvironment(FakeEnvironment):
            def execute(self, command, *, extra_path=None, access=None):
                self.executions.append((command, extra_path, access))
                return Observation("Command timed out after 300 seconds.\n", 124)

        class RecoveryModel:
            def __init__(self):
                self.calls = 0

            def query(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return tool("bash", "bash-timeout", {"command": "run-server", "progress": "Start"})
                self_test.assertEqual(json.loads(messages[-1]["content"]), {
                    "returncode": 124, "output": "Command timed out after 300 seconds.\n",
                })
                return tool("finish", "finish-1", {"summary": "Server startup timed out"})

        self_test = self
        with TemporaryDirectory() as directory:
            environment = TimedOutEnvironment(Path(directory))
            model = RecoveryModel()
            result = Agent(model, environment).run("Start server")
            self.assertEqual(model.calls, 2)
            self.assertEqual(environment.executions, [("run-server", None, None)])
            self.assertEqual((result.status, result.steps), ("submitted", 2))

    def test_visible_tool_must_have_an_executor_before_running(self):
        class RegisteredModel(ScriptedModel):
            def __init__(self, registry, *replies):
                super().__init__(*replies)
                self.registry = registry

        with TemporaryDirectory() as directory:
            root = Path(directory)
            registry = create_default_registry()
            registry.register({"type": "function", "function": {"name": "custom"}},
                              lambda arguments: arguments)
            model = RegisteredModel(registry, tool("custom", "custom-1", {"value": "x"}))
            with self.assertRaisesRegex(ValueError, "No executor for advertised tool\\(s\\): custom"):
                Agent(model, FakeEnvironment(root))

            executor = create_default_executor()
            executor.register("custom", lambda arguments, context: ToolResult(
                {"value": arguments["value"]}, is_terminal=True, summary="Custom done"))
            result = Agent(model, FakeEnvironment(root), executor=executor).run("Custom")
            self.assertEqual((result.status, result.summary), ("submitted", "Custom done"))
            self.assertEqual(json.loads(result.messages[-1]["content"]), {"value": "x"})

            registry = create_default_registry()
            agent = Agent(RegisteredModel(registry), FakeEnvironment(root))
            registry.register({"type": "function", "function": {"name": "late"}},
                              lambda arguments: arguments)
            with self.assertRaisesRegex(ValueError, "No executor for advertised tool\\(s\\): late"):
                agent.run("Late registration")

    def test_registry_change_during_run_is_rejected_before_next_model_call(self):
        class MutatingModel:
            def __init__(self):
                self.registry = create_default_registry()
                self.calls = 0

            def query(self, messages):
                self.calls += 1
                if self.calls == 1:
                    self.registry.register({"type": "function", "function": {"name": "late"}},
                                           lambda arguments: arguments)
                    return tool("bash", "bash-1", {"command": "echo ready", "progress": "Run"})
                raise AssertionError("A second model request should not be sent")

        with TemporaryDirectory() as directory:
            model = MutatingModel()
            environment = FakeEnvironment(Path(directory))
            agent = Agent(model, environment)
            with self.assertRaisesRegex(ValueError, "No executor for advertised tool\\(s\\): late"):
                agent.run("Run")
            self.assertEqual(model.calls, 1)
            self.assertEqual(environment.executions, [("echo ready", None, None)])
            self.assertEqual(agent._session.status, "error")

    def test_bash_and_finish_preserve_results_usage_and_log_links(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            environment = FakeEnvironment(root)
            model = ScriptedModel(
                tool("bash", "bash-1", {"command": "printf ok", "progress": "Check"},
                     TokenUsage(10, 2, 12)),
                tool("finish", "finish-1", {"summary": "  Done  "}, TokenUsage(5, 1, 6)),
            )
            path = root / "session.jsonl"
            result = Agent(model, environment).run("Check", output=path)
            self.assertEqual(environment.executions, [("printf ok", None, None)])
            self.assertEqual((result.status, result.steps, result.summary),
                             ("submitted", 2, "  Done  "))
            self.assertEqual(result.token_totals["total_tokens"], 18)
            results = {message["tool_call_id"]: json.loads(message["content"])
                       for message in result.messages if message["role"] == "tool"}
            self.assertEqual(results["bash-1"], {"returncode": 0, "output": "command output"})
            self.assertEqual(results["finish-1"], {"status": "finished", "summary": "  Done  "})
            events = read_events(path)
            call = next(event for event in events if event["type"] == "tool_call"
                        and event["tool_call_id"] == "bash-1")
            self.assertEqual(call["action"]["name"], "bash")
            self.assertEqual(call["action"]["command"], "printf ok")
            result_event = next(event for event in events if event["type"] == "message"
                                and event["message"].get("tool_call_id") == "bash-1")
            self.assertEqual(result_event["tool_call_event_id"], call["id"])

    def test_access_approval_and_denial(self):
        for approved in (True, False):
            with self.subTest(approved=approved), TemporaryDirectory() as directory:
                root = Path(directory)
                environment = FakeEnvironment(root)
                requests = []

                def approve(path, access, command):
                    requests.append((path, access, command))
                    return approved

                model = ScriptedModel(
                    tool("bash_with_access", "access-1", {
                        "command": "mkdir ../test", "path": "..", "access": "write",
                        "progress": "Create sibling directory",
                    }),
                    tool("finish", "finish-1", {"summary": "Done"}),
                )
                result = Agent(model, environment, approve_access=approve).run("Create test")
                parent = root.parent.resolve()
                self.assertEqual(requests, [(parent, "write", "mkdir ../test")])
                self.assertEqual(result.access_decisions[0].approved, approved)
                self.assertEqual(environment.executions,
                                 [("mkdir ../test", parent, "write")] if approved else [])
                response = next(message for message in result.messages
                                if message.get("tool_call_id") == "access-1")
                self.assertEqual(json.loads(response["content"])["returncode"], 0 if approved else 126)

    def test_download_success_and_failure(self):
        for returncode in (0, 28):
            with self.subTest(returncode=returncode), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                environment = FakeEnvironment(root, download_result=Observation("download result", returncode))
                model = ScriptedModel(
                    tool("download_file", "download-1", {
                        "url": "https://example.com/model.pt", "path": "model.pt", "progress": "Get model",
                    }),
                    tool("finish", "finish-1", {"summary": "Done"}),
                )
                log_path = root / "session.jsonl"
                result = Agent(model, environment).run("Get model", output=log_path)
                self.assertEqual(environment.downloads,
                                 [("https://example.com/model.pt", root / "model.pt")])
                self.assertEqual(result.download_decisions[0].path, str(root / "model.pt"))
                self.assertEqual(result.steps, 2 if returncode == 0 else 1)
                if returncode:
                    self.assertEqual(result.status, "submitted")
                    self.assertIn("Download did not complete", result.summary)
                    self.assertEqual(sum(event["type"] == "download_decision"
                                         for event in read_events(log_path)), 1)
                else:
                    self.assertEqual(result.summary, "Done")

    def test_interrupt_keeps_tool_result_and_unknown_tool_never_executes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            environment = FakeEnvironment(root, interrupt=True)
            result = Agent(ScriptedModel(tool("bash", "bash-1", {
                "command": "long task", "progress": "Working",
            })), environment).run("Work")
            self.assertEqual(result.status, "interrupted")
            response = next(message for message in result.messages
                            if message.get("tool_call_id") == "bash-1")
            self.assertEqual(json.loads(response["content"])["returncode"], 130)

            environment = FakeEnvironment(root)
            agent = Agent(ScriptedModel(tool("custom", "custom-1", {"value": "x"})), environment)
            with self.assertRaisesRegex(ValueError, "Unsupported tool: custom"):
                agent.run("Custom")
            self.assertEqual(environment.executions, [])
            self.assertEqual(agent._session.status, "error")

    def test_interrupted_access_and_download_keep_audit_decisions(self):
        class InterruptEnvironment(FakeEnvironment):
            def execute(self, command, *, extra_path=None, access=None):
                raise KeyboardInterrupt

            def download(self, url, path):
                raise KeyboardInterrupt

        cases = (
            ("bash_with_access", {"command": "mkdir ../test", "path": "..",
                                  "access": "write", "progress": "Create sibling"}, "access_decision"),
            ("download_file", {"url": "https://example.com/a.pt", "path": "a.pt",
                               "progress": "Download"}, "download_decision"),
        )
        for name, arguments, event_type in cases:
            with self.subTest(name=name), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                path = root / "session.jsonl"
                result = Agent(ScriptedModel(tool(name, "tool-1", arguments)),
                               InterruptEnvironment(root),
                               approve_access=lambda path, access, command: True).run("Interrupt", output=path)
                self.assertEqual(result.status, "interrupted")
                self.assertEqual(sum(event["type"] == event_type for event in read_events(path)), 1)
                response = next(message for message in result.messages
                                if message.get("tool_call_id") == "tool-1")
                self.assertEqual(json.loads(response["content"])["returncode"], 130)
                events = read_events(path)
                call = next(event for event in events if event["type"] == "tool_call"
                            and event["tool_call_id"] == "tool-1")
                tool_message = next(event for event in events if event["type"] == "message"
                                    and event["message"].get("tool_call_id") == "tool-1")
                self.assertEqual(tool_message["tool_call_event_id"], call["id"])

    def test_approved_access_exception_records_decision_and_error(self):
        class FailingEnvironment(FakeEnvironment):
            def execute(self, command, *, extra_path=None, access=None):
                self.executions.append((command, extra_path, access))
                raise RuntimeError("shell failed")

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "session.jsonl"
            agent = Agent(ScriptedModel(tool("bash_with_access", "access-1", {
                "command": "mkdir ../test", "path": "..", "access": "write",
                "progress": "Create sibling directory",
            })), FailingEnvironment(root), approve_access=lambda path, access, command: True)
            with self.assertRaisesRegex(RuntimeError, "shell failed"):
                agent.run("Create test", output=path)
            self.assertEqual(agent._session.status, "error")
            self.assertEqual(len(agent._session.access_decisions), 1)
            events = read_events(path)
            self.assertEqual(sum(event["type"] == "access_decision" for event in events), 1)
            self.assertEqual(events[-1]["status"], "error")


if __name__ == "__main__":
    unittest.main()
