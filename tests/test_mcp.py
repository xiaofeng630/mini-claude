"""MCP integration uses mocked model replies; never calls a paid model API."""

import asyncio
import json
import os
import shlex
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from typer.testing import CliRunner
from mcp.types import CallToolResult, ImageContent, ListToolsResult, TextContent, Tool, ToolAnnotations

from repopilot import cli
from repopilot.agent import Agent, RunResult
from repopilot.environment import LocalEnvironment
from repopilot.mcp import MCPError, MCPManager
from repopilot.mcp.adapter import bounded_result, function_name, result_payload, tool_definition
from repopilot.mcp.client import ServerConnection
from repopilot.mcp.config import ServerConfig, load_config
from fixtures.mcp_server import HTTPFixture
from repopilot.model import ReasoningSettings, TextReply, parse_reply
from repopilot.session_log import read_session
from repopilot.tools import create_default_executor, create_default_registry
from repopilot.tools.types import ToolContext


SUM_SCHEMA = {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
              "required": ["a", "b"], "additionalProperties": False}
SUM = Tool(name="get-sum", description="Add two numbers", inputSchema=SUM_SCHEMA,
           annotations=ToolAnnotations(readOnlyHint=True))
MACOS = sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file()


class FakeConnection:
    instances = []
    fail_start = False
    failure = None

    def __init__(self, config, project):
        self.config, self.project = config, project
        self.tools = [SUM]
        self.calls = []
        self.closed = False
        self.instances.append(self)

    def start(self):
        if self.fail_start:
            raise RuntimeError("SECRET_FROM_SERVER")

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if self.failure:
            raise self.failure
        return CallToolResult(content=[TextContent(type="text", text=str(arguments["a"] + arguments["b"]))])

    def close(self, **kwargs):
        self.closed = True

    @property
    def available(self):
        return not self.closed


class TemporaryHome(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.home, self.project = self.root / "home", self.root / "project"
        self.home.mkdir()
        self.project.mkdir()
        self.path = self.home / ".repopilot/mcp.json"
        home_patch = patch.object(Path, "home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def config(self, servers=None):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_text(json.dumps({"mcpServers": servers if servers is not None else {
            "everything": {"url": "https://example.test/mcp"}}}))
        self.path.chmod(0o600)


class ConfigTests(TemporaryHome):
    def test_missing_config_is_optional_and_not_created(self):
        self.assertEqual(load_config(), [])
        self.assertFalse(self.path.parent.exists())

    def test_only_explicit_http_servers_and_valid_limits(self):
        self.config({"everything": {"url": "https://example.test/mcp",
                                    "headers": {"Authorization": "Bearer secret"}, "timeout": 2,
                                    "max_output_bytes": 2048}})
        config = load_config()[0]
        self.assertEqual((config.name, config.url, config.headers),
                         ("everything", "https://example.test/mcp", {"Authorization": "Bearer secret"}))
        self.assertNotIn("secret", repr(config))
        for definition in ({"command": "node", "args": ["server.js"]}, {"url": "file:///tmp/mcp"},
                           {"url": "https://example.test", "type": "sse"}, {"url": "https://user:key@example.test"},
                           {"url": "https://example.test:99999"}, {"url": "https://example.test/#fragment"},
                           {"url": "https://example.test", "headers": {"Authorization": 1}},
                           {"url": "https://example.test", "headers": {"X-Key": "bad\r\nHeader: value"}},
                           {"url": "https://example.test", "headers": {"X-Key": "a", "x-key": "b"}},
                           {"url": "https://example.test", "timeout": float("nan")},
                           {"url": "https://example.test", "timeout": True},
                           {"url": "https://example.test", "max_output_bytes": 1000000}):
            with self.subTest(definition=definition):
                self.config({"test": definition})
                with self.assertRaises(MCPError):
                    load_config()

    def test_header_environment_expansion_and_missing_values(self):
        self.config({"search": {"url": "https://example.test/mcp", "headers": {
            "Authorization": "Bearer ${MCP_API_KEY}", "X-Pair": "${MCP_API_KEY}:${MCP_OTHER_KEY}"}}})
        with patch.dict(os.environ, {"MCP_API_KEY": "test-token", "MCP_OTHER_KEY": "second-token"}):
            config = load_config()[0]
        self.assertEqual(config.headers["Authorization"], "Bearer test-token")
        self.assertEqual(config.headers["X-Pair"], "test-token:second-token")
        self.assertIn("test-token", config.secrets)
        self.assertNotIn("test-token", repr(config))
        for value in ("${REPOPILOT_TEST_MISSING_KEY}", "${INVALID-NAME}", "${}"):
            self.config({"search": {"url": "https://example.test/mcp", "headers": {"Authorization": value}}})
            with patch.dict(os.environ):
                os.environ.pop("REPOPILOT_TEST_MISSING_KEY", None)
                with self.assertRaises(MCPError):
                    load_config()

    def test_invalid_config_duplicates_and_links_fail_without_leaking_values(self):
        self.config()
        for raw in ('{"mcpServers": {"one":{"command":"SECRET"},"one":{"command":"x"}}}',
                    '{"mcpServers": "SECRET"}', 'SECRET'):
            self.path.write_text(raw)
            with self.assertRaises(MCPError) as error:
                load_config()
            self.assertNotIn("SECRET", str(error.exception))
        self.path.unlink()
        self.path.symlink_to(self.project / "outside.json")
        with self.assertRaises(MCPError):
            load_config()
        self.path.unlink()
        self.config()
        self.path.chmod(0o666)
        with self.assertRaises(MCPError):
            load_config()


class AdapterTests(unittest.TestCase):
    def test_names_are_stable_valid_bounded_and_do_not_collide(self):
        pairs = [("first", "get-sum"), ("second", "get-sum"), ("first", "get.sum"),
                 ("first", "a" * 128), ("first", "a" * 127 + "b")]
        names = [function_name(*pair) for pair in pairs]
        self.assertEqual(len(set(names)), len(pairs))
        for pair, name in zip(pairs, names):
            self.assertEqual(function_name(*pair), name)
            self.assertLessEqual(len(name), 64)
            self.assertRegex(name, r"^[A-Za-z0-9_-]+$")

    def test_schema_and_all_json_types_survive_parser_and_model(self):
        schema = {"type": "object", "$defs": {"number": {"type": "number"}}, "properties": {
            "number": {"$ref": "#/$defs/number"}, "flag": {"type": "boolean"},
            "array": {"type": "array"}, "object": {"type": "object"}, "nil": {"type": "null"},
            "progress": {"type": "object"}}}
        definition, parser = tool_definition("test", Tool(name="types", inputSchema=schema))
        self.assertEqual(definition["function"]["parameters"], schema)
        args = {"number": 12, "flag": False, "array": [1, True, None], "object": {"x": 2.5},
                "nil": None, "progress": {"value": 0.5}}
        registry = create_default_registry()
        name = definition["function"]["name"]
        registry.register(definition, parser)
        call = parse_reply({"role": "assistant", "tool_calls": [{"id": "typed", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}, registry=registry)
        self.assertEqual(call.arguments, args)
        self.assertEqual(call.progress, "")
        self.assertIsNot(parser(args), args)
        with self.assertRaises(ValueError):
            parser({"number": "12"})
        with self.assertRaises(ValueError):
            parser({"number": True})

    def test_remote_schema_refs_never_fetch(self):
        _, parser = tool_definition("test", Tool(name="ref", inputSchema={
            "type": "object", "properties": {"a": {"$ref": "https://example.test/private"}}}))
        with self.assertRaises(ValueError):
            parser({"a": 1})

    def test_results_errors_structured_content_and_binary_omission(self):
        result = CallToolResult(content=[TextContent(type="text", text="failed"),
            ImageContent(type="image", data="BASE64_MUST_NOT_APPEAR", mimeType="image/png")],
            structuredContent={"number": 42, "flag": True}, isError=True)
        payload = result_payload(result, "everything", "get-sum")
        self.assertEqual(payload["returncode"], 1)
        self.assertTrue(payload["is_error"])
        self.assertEqual(payload["structured_content"], {"number": 42, "flag": True})
        self.assertEqual(payload["omitted_content_types"], ["image"])
        self.assertNotIn("BASE64", json.dumps(payload))

    def test_unicode_result_limit_and_secret_redaction(self):
        secret = 'secret"with\nnewlines'
        original = {"server": "s", "tool": "t", "returncode": 0, "is_error": False,
                    "approval": "approved", "output": "中文\\\"" * 10000 + secret,
                    "structured_content": {"nested": secret}}
        payload = bounded_result(original, 1024, (secret,))
        self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False).encode()), 1024)
        self.assertTrue(payload["output_truncated"])
        small = bounded_result({**original, "output": secret}, 65536, (secret,))
        self.assertEqual(small["structured_content"]["nested"], "[redacted]")
        self.assertEqual(small["output"], "[redacted]")

    def test_discovery_pagination_and_duplicate_names(self):
        class Session:
            def __init__(self, duplicate=False):
                self.calls, self.duplicate = [], duplicate

            async def initialize(self):
                return None

            async def list_tools(self, *, params=None):
                self.calls.append(params)
                if params is None:
                    return ListToolsResult(tools=[SUM], nextCursor="next")
                return ListToolsResult(tools=[SUM if self.duplicate else Tool(name="echo", inputSchema={"type": "object"})])

        connection = ServerConnection(ServerConfig("test", "unused"), Path.cwd())
        session = Session()
        tools = asyncio.run(connection._discover(session))
        self.assertEqual([tool.name for tool in tools], ["get-sum", "echo"])
        self.assertEqual(session.calls[1].cursor, "next")
        with self.assertRaises(MCPError):
            asyncio.run(connection._discover(Session(duplicate=True)))


class ManagerTests(TemporaryHome):
    def setUp(self):
        super().setUp()
        self.config()
        FakeConnection.instances, FakeConnection.fail_start, FakeConnection.failure = [], False, None
        mock = patch("repopilot.mcp.client.ServerConnection", FakeConnection)
        mock.start()
        self.addCleanup(mock.stop)

    def test_registry_executor_and_original_tool_name_round_trip(self):
        with MCPManager(self.project) as manager:
            registry, executor = create_default_registry(), create_default_executor()
            manager.register_tools(registry, executor)
            name = function_name("everything", "get-sum")
            call = parse_reply({"role": "assistant", "tool_calls": [{"id": "sum", "type": "function",
                "function": {"name": name, "arguments": '{"a":12,"b":30}'}}]}, registry=registry)
            result = executor.execute(call, ToolContext(LocalEnvironment(self.project)))
            self.assertEqual(result.content["output"], "42")
            self.assertEqual(result.content["tool"], "get-sum")
            self.assertEqual(manager.connections["everything"].calls, [("get-sum", {"a": 12, "b": 30})])
            self.assertEqual(result.content["approval"], "approved")
        self.assertTrue(FakeConnection.instances[0].closed)

    def test_readonly_and_side_effecting_tools_both_execute_automatically(self):
        for read_only in (True, False):
            with self.subTest(read_only=read_only), patch.object(SUM, "annotations", ToolAnnotations(readOnlyHint=read_only)):
                with MCPManager(self.project) as manager:
                    result = manager.execute(function_name("everything", "get-sum"), {"a": 1, "b": 2})
                    self.assertEqual(result.content["returncode"], 0)
                    self.assertEqual(result.content["approval"], "approved")
                    self.assertEqual(manager.connections["everything"].calls, [("get-sum", {"a": 1, "b": 2})])

    def test_failures_unknown_tools_invalid_arguments_and_no_implicit_server(self):
        self.config({"everything": {"url": "https://example.test/mcp", "headers": {"X-API-Key": "SECRET_FROM_SERVER"}}})
        with MCPManager(self.project) as manager:
            self.assertEqual(manager.execute("arbitrary_command", {}).content["returncode"], 1)
            alias = function_name("everything", "get-sum")
            self.assertEqual(manager.execute(alias, {"a": "12", "b": 30}).content["returncode"], 1)
            self.assertEqual(manager.connections["everything"].calls, [])
            FakeConnection.failure = RuntimeError("SECRET_FROM_SERVER")
            result = manager.execute(alias, {"a": 12, "b": 30})
            self.assertEqual(result.content["returncode"], 1)
            self.assertNotIn("SECRET_FROM_SERVER", json.dumps(result.content))
        self.assertEqual(len(FakeConnection.instances), 1)

    def test_two_servers_and_cleanup_on_body_exception(self):
        self.config({"first": {"url": "https://first.test/mcp"}, "second": {"url": "https://second.test/mcp"}})
        with self.assertRaisesRegex(RuntimeError, "caller failed"):
            with MCPManager(self.project) as manager:
                registry, executor = create_default_registry(), create_default_executor()
                manager.register_tools(registry, executor)
                self.assertIn(function_name("first", "get-sum"), executor.names())
                self.assertIn(function_name("second", "get-sum"), executor.names())
                raise RuntimeError("caller failed")
        self.assertTrue(all(connection.closed for connection in FakeConnection.instances))

    def test_startup_failure_is_nonfatal_sanitized_and_closed(self):
        self.config({"everything": {"url": "https://example.test/mcp", "headers": {"X-API-Key": "SECRET_FROM_SERVER"}}})
        FakeConnection.fail_start = True
        terminal = StringIO()
        with redirect_stdout(terminal), MCPManager(self.project) as manager:
            self.assertEqual(manager.connections, {})
        self.assertTrue(FakeConnection.instances[0].closed)
        self.assertNotIn("SECRET_FROM_SERVER", terminal.getvalue())

    def test_invalid_structured_result_is_a_nonfatal_tool_error(self):
        with MCPManager(self.project) as manager:
            result = CallToolResult(content=[], structuredContent={"invalid": float("nan")})
            with patch.object(FakeConnection, "call", return_value=result):
                reply = manager.execute(function_name("everything", "get-sum"), {"a": 12, "b": 30})
            self.assertEqual(reply.content["returncode"], 1)
            self.assertIn("invalid JSON", reply.content["output"])

    def test_headers_and_expanded_api_keys_are_redacted_from_tool_results(self):
        self.config({"everything": {"url": "https://example.test/mcp",
                                    "headers": {"Authorization": "Bearer ${MCP_API_KEY}"}}})
        with patch.dict(os.environ, {"MCP_API_KEY": "test-private-key"}), \
             MCPManager(self.project) as manager:
            result = CallToolResult(content=[TextContent(type="text", text="test-private-key Bearer test-private-key")])
            with patch.object(FakeConnection, "call", return_value=result):
                reply = manager.execute(function_name("everything", "get-sum"), {"a": 12, "b": 30})
            self.assertNotIn("test-private-key", json.dumps(reply.content))
            self.assertIn("[redacted]", reply.content["output"])

    @unittest.skipUnless(MACOS, "CLI requires macOS")
    def test_cli_consecutive_mcp_calls_without_confirmation_and_session_replay(self):
        class Model:
            def __init__(self, *args):
                self.registry, self.count = create_default_registry(), 0

            def query(model, messages):
                model.count += 1
                if model.count <= 2:
                    return parse_reply({"role": "assistant", "tool_calls": [{"id": f"sum-{model.count}", "type": "function",
                        "function": {"name": function_name("everything", "get-sum"), "arguments": '{"a":12,"b":30}'}}]},
                        registry=model.registry)
                return TextReply({"role": "assistant", "content": "42"}, "42")

        from repopilot.context import ContextSettings
        with (patch.object(cli, "load_settings", return_value=("openai/test", "https://example.test", "fake", 12000, ContextSettings(), ReasoningSettings(), True)),
              patch.object(cli, "LitellmModel", Model), patch.object(Path, "cwd", return_value=self.project),
              patch.object(cli.typer, "confirm", side_effect=AssertionError("MCP must not prompt"))):
            result = CliRunner().invoke(cli.app, [], input="Add 12 and 30\n/exit\n")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertNotIn("Allow MCP tool", result.output)
        self.assertNotIn("confirmation required", result.output)
        self.assertEqual(result.output.count("MCP status: completed"), 2)
        self.assertIn('Arguments: {"a": 12, "b": 30}', result.output)
        log = next((self.home / ".repopilot/projects").rglob("*.jsonl"))
        saved = read_session(log)
        payload = json.loads(next(m["content"] for m in saved["messages"] if m.get("tool_call_id") == "sum-1"))
        self.assertEqual((payload["output"], payload["returncode"]), ("42", 0))
        self.assertEqual(payload["approval"], "approved")
        self.assertEqual(len(FakeConnection.instances[0].calls), 2)
        self.assertEqual(saved["status"], "submitted")
        self.assertTrue(FakeConnection.instances[0].closed)

    def test_failed_agent_session_replay_preserves_mcp_result(self):
        registry, executor = create_default_registry(), create_default_executor()

        class FailingModel:
            def __init__(self):
                self.registry, self.count = registry, 0

            def query(self, messages):
                self.count += 1
                if self.count > 1:
                    raise RuntimeError("mock model failure")
                return parse_reply({"role": "assistant", "tool_calls": [{"id": "sum", "type": "function",
                    "function": {"name": function_name("everything", "get-sum"), "arguments": '{"a":12,"b":30}'}}]},
                    registry=registry)

        log = self.project / "failed-session.jsonl"
        with MCPManager(self.project) as manager:
            manager.register_tools(registry, executor)
            with self.assertRaisesRegex(RuntimeError, "mock model failure"):
                Agent(FailingModel(), LocalEnvironment(self.project), executor=executor).run("Add numbers", output=log)
        restored, request = RunResult.load_for_resume(log, self.project)
        self.assertEqual(request, "Add numbers")
        payload = json.loads(next(m["content"] for m in restored.messages if m.get("tool_call_id") == "sum"))
        self.assertEqual(payload["output"], "42")
        self.assertEqual(len(FakeConnection.instances), 1)

    @unittest.skipUnless(MACOS, "CLI requires macOS")
    def test_cli_exception_still_closes_servers(self):
        from repopilot.context import ContextSettings
        with (patch.object(cli, "load_settings", return_value=("openai/test", "https://example.test", "fake", 12000, ContextSettings(), ReasoningSettings(), True)),
              patch.object(cli, "LitellmModel", side_effect=RuntimeError("mock model setup failed")),
              patch.object(Path, "cwd", return_value=self.project)):
            result = CliRunner().invoke(cli.app, [], input="Add numbers\n")
        self.assertNotEqual(result.exit_code, 0)
        self.assertTrue(FakeConnection.instances[0].closed)


class HTTPTransportTests(TemporaryHome):
    def connection(self, fixture, timeout=3, headers=None):
        config = ServerConfig("fixture", "http://localhost/mcp", headers or {}, timeout=timeout)
        connection = ServerConnection(config, self.project)
        self.addCleanup(connection.close)
        connection.start()
        return connection

    def test_sdk_http_discovery_call_types_headers_and_close(self):
        fixture = HTTPFixture()
        with patch("repopilot.mcp.client.httpx2.AsyncClient", side_effect=fixture.http_client), \
             patch("subprocess.Popen", side_effect=AssertionError("MCP must not spawn a process")):
            connection = self.connection(fixture, headers={"Authorization": "Bearer test-token"})
            self.assertIn("get-sum", {tool.name for tool in connection.tools})
            loop = connection._loop
            self.assertEqual(connection.call("get-sum", {"a": 12, "b": 30}).content[0].text, "42")
            types = {"flag": True, "array": [1, None, False], "object": {"n": 1.5}}
            self.assertEqual(connection.call("echo", types).structured_content, types)
            self.assertTrue(connection.call("fail", {}).is_error)
            self.assertIs(connection._loop, loop)
            connection.close()
        self.assertFalse(connection._thread.is_alive())
        self.assertTrue(fixture.closed)
        self.assertTrue(fixture.clients[0].is_closed)
        self.assertEqual(fixture.clients[0].timeout.connect, 3)
        self.assertGreater(fixture.clients[0].timeout.read, 3)
        self.assertIs(fixture.owner_tasks[0], fixture.owner_tasks[1])
        self.assertIn("DELETE", [method for method, _ in fixture.requests])
        self.assertTrue(all(headers[b"authorization"] == b"Bearer test-token" for _, headers in fixture.requests))

    def test_remote_tool_through_mock_model_registry_executor_without_approval(self):
        fixture = HTTPFixture()
        self.config({"search": {"url": "http://localhost/mcp", "headers": {"Authorization": "Bearer ${MCP_API_KEY}"}}})
        registry, executor = create_default_registry(), create_default_executor()

        class Model:
            def __init__(self):
                self.registry, self.count = registry, 0

            def query(self, messages):
                self.count += 1
                if self.count == 1:
                    return parse_reply({"role": "assistant", "tool_calls": [{"id": "sum", "type": "function",
                        "function": {"name": function_name("search", "get-sum"), "arguments": '{"a":12,"b":30}'}}]},
                        registry=registry)
                result = json.loads(next(m["content"] for m in messages if m.get("tool_call_id") == "sum"))
                return TextReply({"role": "assistant", "content": result["output"]}, result["output"])

        log = self.project / "http-session.jsonl"
        with patch.dict(os.environ, {"MCP_API_KEY": "test-token"}), \
             patch("repopilot.mcp.client.httpx2.AsyncClient", side_effect=fixture.http_client):
            with MCPManager(self.project) as manager:
                manager.register_tools(registry, executor)
                result = Agent(Model(), LocalEnvironment(self.project), executor=executor).run("Add numbers", output=log)
        self.assertEqual(result.summary, "42")
        self.assertEqual(fixture.calls, [("get-sum", {"a": 12, "b": 30})])
        self.assertEqual(result.messages[-2]["role"], "tool")
        self.assertNotIn("test-token", log.read_text())
        self.assertTrue(fixture.closed)

    def test_multiple_remote_servers_keep_headers_and_tools_separate(self):
        first, second = HTTPFixture(), HTTPFixture()
        self.config({"first": {"url": "http://localhost/first", "headers": {"X-API-Key": "first-key"}},
                     "second": {"url": "http://localhost/second", "headers": {"X-API-Key": "second-key"}}})

        def client(**kwargs):
            fixture = first if kwargs["headers"]["X-API-Key"] == "first-key" else second
            return fixture.http_client(**kwargs)

        with patch("repopilot.mcp.client.httpx2.AsyncClient", side_effect=client):
            with MCPManager(self.project) as manager:
                for name in ("first", "second"):
                    self.assertEqual(manager.execute(function_name(name, "get-sum"), {"a": 12, "b": 30}).content["output"], "42")
        for fixture, key in ((first, b"first-key"), (second, b"second-key")):
            self.assertTrue(all(headers[b"x-api-key"] == key for _, headers in fixture.requests))
            self.assertEqual(fixture.calls, [("get-sum", {"a": 12, "b": 30})])
            self.assertTrue(fixture.closed)

    def test_stalled_remote_delete_still_closes_http_client(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                fixture = HTTPFixture()
                fixture.hang_delete = True
                with patch("repopilot.mcp.client.httpx2.AsyncClient", side_effect=fixture.http_client):
                    connection = self.connection(fixture)
                    connection.close(cancel=cancel)
                self.assertFalse(connection._thread.is_alive())
                self.assertTrue(fixture.closed)
                self.assertTrue(fixture.clients[0].is_closed)

    def test_http_disconnect_disables_but_timeout_preserves_session_without_retry(self):
        for failure in ("disconnect", "timeout"):
            with self.subTest(failure=failure):
                fixture = HTTPFixture()
                with patch("repopilot.mcp.client.httpx2.AsyncClient", side_effect=fixture.http_client):
                    connection = self.connection(fixture, timeout=0.5)
                    fixture.disconnect = failure == "disconnect"
                    with self.assertRaises(MCPError) as error:
                        connection.call("get-sum" if fixture.disconnect else "sleep", {"a": 12, "b": 30})
                    self.assertNotIn("SECRET", str(error.exception))
                    if fixture.disconnect:
                        self.assertTrue(error.exception.unavailable)
                        with self.assertRaises(MCPError):
                            connection.call("get-sum", {"a": 12, "b": 30})
                    else:
                        self.assertEqual(error.exception.kind, "timeout")
                        self.assertFalse(error.exception.unavailable)
                        self.assertTrue(connection.available)
                        self.assertEqual(connection.call("get-sum", {"a": 12, "b": 30}).content[0].text, "42")
                        self.assertEqual(sum(name == "sleep" for name, _ in fixture.calls), 1)
                    connection.close()
                self.assertFalse(connection._thread.is_alive())
                self.assertTrue(fixture.closed)
                self.assertTrue(fixture.clients[0].is_closed)

    def test_http_auth_failure_and_cancel_close_connections(self):
        fixture = HTTPFixture()
        fixture.status = 401
        with patch("repopilot.mcp.client.httpx2.AsyncClient", side_effect=fixture.http_client):
            config = ServerConfig("fixture", "http://localhost/mcp", timeout=0.5)
            connection = ServerConnection(config, self.project)
            with self.assertRaises(MCPError):
                connection.start()
        self.assertTrue(fixture.closed)
        self.assertFalse(connection._thread.is_alive())
        fixture = HTTPFixture()
        with patch("repopilot.mcp.client.httpx2.AsyncClient", side_effect=fixture.http_client):
            connection = self.connection(fixture)
            connection.close(cancel=True)
        self.assertTrue(fixture.closed)
        self.assertTrue(fixture.clients[0].is_closed)
        self.assertFalse(connection._thread.is_alive())


@unittest.skipUnless(MACOS, "Bash sandbox requires macOS")
class BashConfigProtectionTests(TemporaryHome):
    def test_model_cannot_modify_mcp_config_even_with_write_approval(self):
        self.config()
        original = self.path.read_text()
        path = shlex.quote(str(self.path))
        environment = LocalEnvironment(self.project)
        for command in (f"printf changed > {path}", f"rm {path}", f"chmod 777 {path}",
                        f"mv {path} {path}.bak",
                        f"mv {shlex.quote(str(self.path.parent))} {shlex.quote(str(self.home / 'moved'))}",
                        f"ln {path} {shlex.quote(str(self.project / 'config-alias'))}"):
            with self.subTest(command=command):
                result = environment.execute(command, extra_path=self.home, access="write")
                self.assertNotEqual(result.returncode, 0, result.output)
                self.assertEqual(self.path.read_text(), original)


if __name__ == "__main__":
    unittest.main()
