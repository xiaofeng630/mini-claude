"""Timeout/connection decisions and durable automatic-approval diagnostics."""

import json
from unittest.mock import Mock, patch

import httpx2
from mcp.shared.exceptions import MCPError as SDKMCPError
from mcp.types import CONNECTION_CLOSED, INTERNAL_ERROR, REQUEST_TIMEOUT, CallToolResult, TextContent

from repopilot.agent import Agent
from repopilot.environment import LocalEnvironment
from repopilot.mcp import MCPManager
from repopilot.mcp.adapter import bounded_result, function_name
from repopilot.mcp.errors import classify_error, safe_reason
from repopilot.model import TextReply, parse_reply
from repopilot.session_log import read_events, read_session
from repopilot.tools import create_default_executor, create_default_registry
from test_mcp import FakeConnection, TemporaryHome


def reply(text="42", error=False):
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=error)


class Model:
    def __init__(self, registry, aliases):
        self.registry, self.aliases, self.requests = registry, list(aliases), []

    def query(self, messages):
        self.requests.append({item["function"]["name"] for item in self.registry.schemas()})
        if self.aliases:
            alias = self.aliases.pop(0)
            return parse_reply({"role": "assistant", "tool_calls": [{
                "id": f"call-{len(self.requests)}", "type": "function",
                "function": {"name": alias, "arguments": '{"a":12,"b":30}'},
            }]}, registry=self.registry)
        return TextReply({"role": "assistant", "content": "Done"}, "Done")


class FailureTests(TemporaryHome):
    def setUp(self):
        super().setUp()
        self.config()
        FakeConnection.instances, FakeConnection.fail_start, FakeConnection.failure = [], False, None
        fake = patch("repopilot.mcp.client.ServerConnection", FakeConnection)
        fake.start()
        self.addCleanup(fake.stop)

    def run_failure(self, first, *, filename="case.jsonl"):
        registry, executor = create_default_registry(), create_default_executor()
        alias = function_name("everything", "get-sum")
        log = self.project / filename
        with MCPManager(self.project) as manager:
            manager.register_tools(registry, executor)
            connection = manager.connections["everything"]
            connection.call = Mock(side_effect=[first, reply()])
            model = Model(registry, [alias, alias])
            result = Agent(model, LocalEnvironment(self.project), executor=executor).run("Add numbers", output=log)
            call_count = connection.call.call_count
        saved = read_session(log)
        payloads = [json.loads(message["content"]) for message in saved["messages"] if message.get("role") == "tool"]
        return model, result, payloads, call_count, log

    def test_native_sdk_http_timeouts_and_rpc_errors_do_not_disable_or_retry(self):
        cases = (
            (TimeoutError(), "timeout", "TimeoutError", None),
            (SDKMCPError(REQUEST_TIMEOUT, "Request 'tools/call' timed out"), "timeout", "MCPError", REQUEST_TIMEOUT),
            (httpx2.ReadTimeout("read timed out"), "timeout", "ReadTimeout", None),
            (SDKMCPError(INTERNAL_ERROR, "Tool rejected this request"), "rpc_error", "MCPError", INTERNAL_ERROR),
            (ValueError("Unexpected result shape"), "call_error", "ValueError", None),
        )
        for index, (failure, kind, exception_type, code) in enumerate(cases):
            with self.subTest(kind=kind, exception_type=exception_type):
                model, result, payloads, count, _ = self.run_failure(failure, filename=f"error-{index}.jsonl")
                self.assertEqual(count, 2, "Exactly two model calls; no automatic retry")
                self.assertEqual(result.status, "submitted")
                self.assertEqual(payloads[0]["error"]["kind"], kind)
                self.assertEqual(payloads[0]["error"]["exception_type"], exception_type)
                self.assertEqual(payloads[0]["error"]["code"], code)
                self.assertEqual(payloads[0]["timeout_seconds"], 30)
                self.assertGreaterEqual(payloads[0]["duration_seconds"], 0)
                self.assertNotEqual(payloads[0]["server_state"], "unavailable")
                self.assertEqual(payloads[1]["output"], "42")
                self.assertTrue(payloads[1]["request_sent"])
                self.assertIn(function_name("everything", "get-sum"), model.requests[1])
                for payload in payloads:
                    self.assertEqual(payload["approval"], "approved")
                    self.assertEqual(payload["approval_mode"], "automatic")

    def test_business_error_is_not_a_connection_failure(self):
        model, _, payloads, count, _ = self.run_failure(reply("No data found", error=True))
        self.assertEqual(count, 2)
        self.assertEqual(payloads[0]["error"]["kind"], "tool_error")
        self.assertTrue(payloads[0]["request_sent"])
        self.assertEqual(payloads[0]["server_state"], "connected")
        self.assertIn(function_name("everything", "get-sum"), model.requests[1])
        self.assertEqual(payloads[1]["returncode"], 0)

    def test_disconnected_tools_are_hidden_and_stale_calls_are_not_sent(self):
        model, _, payloads, count, log = self.run_failure(SDKMCPError(CONNECTION_CLOSED, "Connection closed"))
        alias = function_name("everything", "get-sum")
        self.assertNotIn(alias, model.requests[1])
        self.assertIn("bash", model.requests[1])
        self.assertEqual(count, 1)
        self.assertEqual(payloads[0]["error"]["kind"], "disconnected")
        self.assertEqual(payloads[1]["error"]["kind"], "unavailable")
        self.assertFalse(payloads[1]["request_sent"])
        self.assertEqual(payloads[1]["approval"], "approved")  # permission != execution
        for payload in payloads:
            self.assertEqual(payload["server_state"], "unavailable")
        events = read_events(log)
        calls = {event["tool_call_id"]: event["id"] for event in events if event["type"] == "tool_call"}
        for event in events:
            if event["type"] == "message" and event["message"].get("role") == "tool":
                self.assertEqual(event["tool_call_event_id"], calls[event["message"]["tool_call_id"]])

    def test_one_disconnected_server_does_not_hide_other_servers(self):
        self.config({"broken": {"url": "https://broken.test/mcp"}, "healthy": {"url": "https://healthy.test/mcp"}})
        registry, executor = create_default_registry(), create_default_executor()
        with MCPManager(self.project) as manager:
            manager.register_tools(registry, executor)
            manager.connections["broken"].call = Mock(side_effect=SDKMCPError(CONNECTION_CLOSED, "Connection closed"))
            manager.execute(function_name("broken", "get-sum"), {"a": 12, "b": 30})
            names = {item["function"]["name"] for item in registry.schemas()}
            self.assertNotIn(function_name("broken", "get-sum"), names)
            self.assertIn(function_name("healthy", "get-sum"), names)
            executor.validate_registry(registry)
            self.assertEqual(manager.execute(function_name("healthy", "get-sum"), {"a": 12, "b": 30}).content["output"], "42")

    def test_interrupt_keeps_automatic_approval_and_tool_metadata_in_jsonl(self):
        registry, executor = create_default_registry(), create_default_executor()
        log = self.project / "interrupt.jsonl"
        with MCPManager(self.project) as manager:
            manager.register_tools(registry, executor)
            manager.connections["everything"].call = Mock(side_effect=KeyboardInterrupt())
            model = Model(registry, [function_name("everything", "get-sum")])
            result = Agent(model, LocalEnvironment(self.project), executor=executor).run("Add", output=log)
        self.assertEqual(result.status, "interrupted")
        payload = json.loads(next(m["content"] for m in read_session(log)["messages"] if m.get("role") == "tool"))
        self.assertEqual(payload["returncode"], 130)
        self.assertEqual(payload["server"], "everything")
        self.assertEqual(payload["tool"], "get-sum")
        self.assertEqual(payload["approval"], "approved")
        self.assertEqual(payload["approval_mode"], "automatic")
        self.assertEqual(payload["error"]["kind"], "interrupted")
        self.assertIsNone(payload["request_sent"])

    def test_invalid_input_records_not_executed_and_sends_no_rpc(self):
        with MCPManager(self.project) as manager:
            result = manager.execute(function_name("everything", "get-sum"), {"a": "12", "b": 30})
            self.assertEqual(result.content["approval"], "not_executed")
            self.assertFalse(result.content["request_sent"])
            self.assertEqual(result.content["error"]["kind"], "invalid_arguments")
            self.assertEqual(manager.connections["everything"].calls, [])

    def test_failure_diagnostics_are_short_and_redacted_in_jsonl(self):
        secret = "test-secret-token"
        self.config({"everything": {"url": "https://example.test/mcp", "headers": {"X-API-Key": secret}}})
        _, _, payloads, _, log = self.run_failure(RuntimeError(f"Bad request {secret}\nhttps://private.test/path?token=secret " + "x" * 1000))
        self.assertEqual(payloads[0]["error"]["exception_type"], "RuntimeError")
        self.assertNotIn(secret, log.read_text())
        self.assertNotIn("private.test", log.read_text())
        self.assertLessEqual(len(payloads[0]["error"]["reason"].encode()), 240)

    def test_error_metadata_survives_output_truncation(self):
        payload = {"server": "everything", "tool": "get-sum", "returncode": 1, "is_error": True,
                   "approval": "approved", "approval_mode": "automatic", "request_sent": None,
                   "server_state": "unknown", "duration_seconds": 30.001, "timeout_seconds": 30,
                   "output": "x" * 10000, "error": {"kind": "timeout", "exception_type": "TimeoutError",
                   "reason": "Request deadline exceeded", "code": None}}
        result = bounded_result(payload, 1024, ())
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False).encode()), 1024)
        self.assertEqual(result["error"], payload["error"])
        self.assertEqual(result["approval_mode"], "automatic")
        self.assertTrue(result["output_truncated"])

    def test_sdk_codes_are_classified(self):
        failure = classify_error(SDKMCPError(REQUEST_TIMEOUT, "Request timed out"), 30)
        self.assertEqual(failure.kind, "timeout")
        self.assertFalse(failure.unavailable)
        failure = classify_error(SDKMCPError(CONNECTION_CLOSED, "Connection closed"), 30)
        self.assertTrue(failure.unavailable)
        self.assertEqual(failure.kind, "disconnected")
        self.assertEqual(safe_reason("failed token=private https://example.test/?key=secret", ()),
                         "failed token=[redacted] [url]")
