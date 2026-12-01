"""One persistent event loop and context-owning task per remote MCP endpoint."""

import asyncio
import json
import logging
import threading
from concurrent.futures import Future, TimeoutError as FutureTimeout
from contextlib import AsyncExitStack
from copy import deepcopy
from pathlib import Path
from time import monotonic

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import PaginatedRequestParams

from repopilot.tools.types import ToolInterrupted, ToolResult

from .adapter import bounded_result, redact, result_payload, tool_definition
from .config import MCPError, ServerConfig, load_config
from .errors import MCPCallError, classify_error, safe_reason


class _QuietSDK(logging.Filter):
    def filter(self, record):
        # SDK transport errors may include raw protocol lines or server secrets.
        return not threading.current_thread().name.startswith("repopilot-mcp-")


class ServerConnection:
    """每个端点独占线程、事件循环和上下文所属任务，通过队列串行分派 RPC。"""

    def __init__(self, config: ServerConfig, project: Path):
        self.config, self.project = config, project.resolve()
        self.tools = []
        self._ready = Future()
        self._loop = self._task = self._queue = None
        self._active = False
        self._closed = False
        self.failure = None
        self._thread = threading.Thread(target=self._run, name=f"repopilot-mcp-{config.name}", daemon=True)

    def start(self):
        """等待初始化及工具发现；失败或中断时关闭已经启动的工作线程。"""
        self._thread.start()
        try:
            self.tools = self._ready.result(timeout=self.config.timeout + 5)
        except BaseException:
            self.close(cancel=True)
            raise

    def _run(self):
        # Exactly once per server lifetime, never once per tool invocation.
        asyncio.run(self._serve())

    @property
    def available(self):
        """Local session is open; a timed-out request alone says nothing about remote health."""
        return self._active and not self._closed and self._thread.is_alive()

    async def _discover(self, session):
        """完成握手并读取全部工具页，拒绝重复名称、循环游标和超大列表。"""
        await session.initialize()
        tools, cursors, cursor = [], set(), None
        while True:
            params = PaginatedRequestParams(cursor=cursor) if cursor else None
            page = await session.list_tools(params=params)
            tools.extend(page.tools)
            if len(tools) > 128 or len({tool.name for tool in tools}) != len(tools):
                raise MCPError("MCP tool list is too large or contains duplicate names.")
            cursor = page.next_cursor
            if not cursor:
                return tools
            if cursor in cursors:
                raise MCPError("MCP tool pagination repeated a cursor.")
            cursors.add(cursor)

    async def _serve(self):
        """在同一任务内打开并释放 SDK 上下文，退出时通知所有未完成的 Future。"""
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        self._queue = asyncio.Queue()
        pending = None
        try:
            if self._closed:
                raise MCPError("MCP connection was cancelled.")
            # AnyIO cancel scope 必须在所属任务退出，不能由另一个跨线程协程关闭。
            async with AsyncExitStack() as stack:
                http = await stack.enter_async_context(httpx2.AsyncClient(
                    # The RPC deadline below bounds each call. A longer HTTP read
                    # timeout avoids killing the shared transport in the same race.
                    headers=self.config.headers, timeout=httpx2.Timeout(
                        self.config.timeout, read=max(300, self.config.timeout + 5)),
                    follow_redirects=False, trust_env=False))
                read, write = await stack.enter_async_context(streamable_http_client(
                    self.config.url, http_client=http, terminate_on_close=True))
                session = await stack.enter_async_context(ClientSession(
                    read, write, read_timeout_seconds=self.config.timeout))
                tools = await asyncio.wait_for(self._discover(session), timeout=self.config.timeout)
                self._active = True
                self._ready.set_result(tools)
                while True:
                    request = await self._queue.get()
                    if request is None:
                        break
                    name, arguments, pending = request
                    try:
                        result = await asyncio.wait_for(
                            session.call_tool(name, arguments=arguments), timeout=self.config.timeout)
                    except Exception as error:
                        failure = classify_error(error, self.config.timeout)
                        if failure.unavailable:
                            self.failure = failure
                            self._active = False
                        pending.set_exception(failure)
                        pending = None
                        if failure.unavailable:
                            break
                        # A tool/RPC error or request timeout does not close a
                        # healthy session. Never retry the failed call here.
                        continue
                    pending.set_result(result)
                    pending = None
        except BaseException as error:
            failure = classify_error(error, self.config.timeout)
            failure.unavailable = True  # the owning contexts are actually closing
            self.failure = failure
            if not self._ready.done():
                self._ready.set_exception(failure)
            if pending is not None and not pending.done():
                pending.set_exception(failure)
        finally:
            self._active = False
            while not self._queue.empty():
                item = self._queue.get_nowait()
                if item is not None and not item[2].done():
                    item[2].set_exception(self._unavailable_error())

    def _unavailable_error(self):
        return MCPCallError("unavailable", "MCP connection is unavailable. Do not call this server again in this session.",
                            exception_type=getattr(self.failure, "exception_type", None),
                            reason=getattr(self.failure, "reason", None) or "Local session is closed",
                            code=getattr(self.failure, "code", None), unavailable=True, request_sent=False)

    def call(self, name: str, arguments: dict):
        """同步等待队列中的单次 RPC；看门狗超时关闭连接，失败不自动重发。"""
        if not self.available:
            raise self._unavailable_error()
        future = Future()
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, (name, deepcopy(arguments), future))
            return future.result(timeout=self.config.timeout + 5)
        except FutureTimeout:
            failure = MCPCallError("worker_timeout", "MCP worker stopped responding; connection closed.",
                                   exception_type="TimeoutError", unavailable=True,
                                   reason=f"Worker watchdog expired after {self.config.timeout + 5:g}s")
            self.failure = failure
            self.close(cancel=True)
            raise failure from None
        except KeyboardInterrupt:
            self.close(cancel=True)
            raise

    def close(self, *, cancel=False):
        """请求所属任务退出；清理超时则取消，仍无法退出时报告 MCPError。"""
        self._closed = True
        if self._loop is not None and not self._loop.is_closed():
            try:
                if cancel:
                    self._loop.call_soon_threadsafe(self._task.cancel)
                else:
                    self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
            except RuntimeError:
                pass  # the worker completed during shutdown
        if self._thread.ident is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive() and self._loop is not None and not self._loop.is_closed():
                # A remote session DELETE can stall. Cancel the owner so the
                # remaining contexts still close within the cleanup deadline.
                try:
                    self._loop.call_soon_threadsafe(self._task.cancel)
                except RuntimeError:
                    pass
                self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise MCPError("MCP shutdown did not finish within the cleanup deadline.")


class MCPManager:
    """管理会话级连接、工具别名及脱敏；失联服务隐藏工具但保留旧调用解析器。"""

    def __init__(self, project: Path, *, home: Path | None = None, secrets=()):
        self.project, self.home = project, home
        self.secrets = tuple(value for value in secrets if value)
        self.connections = {}
        self._tools = {}
        self._filters = []
        self._registries = []
        self._disabled = set()

    def __enter__(self):
        """依次连接配置端点；单个端点发现失败不会阻断其余端点。"""
        try:
            configs = load_config(self.home)
        except MCPError as error:
            print(str(error), flush=True)
            return self
        if not configs:
            return self
        # Suppress raw SDK payload logging in worker threads, not app diagnostics.
        for name in list(logging.Logger.manager.loggerDict):
            if name.split(".", 1)[0] in {"mcp", "httpx2", "httpcore2"}:
                logger, quiet = logging.getLogger(name), _QuietSDK()
                logger.addFilter(quiet)
                self._filters.append((logger, quiet))
        self.secrets += tuple(value for config in configs
                              for value in (config.url, *config.headers.values(), *config.secrets) if value)
        self.secrets += tuple(value.split(None, 1)[1] for config in configs
                              for key, value in config.headers.items()
                              if key.lower() == "authorization" and len(value.split(None, 1)) == 2)
        try:
            for config in configs:
                connection = ServerConnection(config, self.project)
                self.connections[config.name] = connection
                try:
                    connection.start()
                    prepared = self._prepare_tools(connection)
                except Exception as error:
                    connection.close()
                    self.connections.pop(config.name)
                    print(f"MCP server {config.name}: unavailable (connection or tool discovery failed).", flush=True)
                    failure = classify_error(error, config.timeout)
                    print(f"  Error: {failure.exception_type}: {safe_reason(failure.reason, self.secrets)}", flush=True)
                    continue
                for schema, parser, original in prepared:
                    alias = schema["function"]["name"]
                    self._tools[alias] = (config.name, original, schema, parser)
                print(f"MCP server {config.name}: {len(prepared)} tools available "
                      "(Streamable HTTP; automatic execution).", flush=True)
            return self
        except BaseException:
            self.close()
            raise

    def _prepare_tools(self, connection):
        """先完成全部 Schema 校验和描述脱敏，确认大小预算后再允许注册。"""
        prepared = []
        for tool in connection.tools:
            schema, parser = tool_definition(connection.config.name, tool)
            schema["function"]["description"] = redact(schema["function"]["description"], self.secrets)
            prepared.append((schema, parser, tool.name))
        if sum(len(str(item[0]).encode()) for item in prepared) > 524288:
            raise ValueError("MCP schemas exceed budget")
        return prepared

    def register_tools(self, registry, executor):
        """先检查所有名称冲突，再将声明、解析器和执行器成对注册。"""
        advertised = {item["function"]["name"] for item in registry.schemas()}
        if set(self._tools) & (advertised | executor.names()):
            raise MCPError("MCP function name conflicts with an existing tool.")
        for alias, (_server, _original, schema, parser) in self._tools.items():
            registry.register(schema, parser)
            executor.register(alias, lambda arguments, context, name=alias: self.execute(name, arguments))
        executor.validate_registry(registry)
        self._registries.append(registry)

    def _disable_server(self, server):
        """隐藏失联端点的所有工具，保留解析器以拒绝模型发来的旧调用。"""
        self._disabled.add(server)
        for alias, (name, *_rest) in self._tools.items():
            if name == server:
                for registry in self._registries:
                    registry.disable(alias)

    def _failure_payload(self, payload, error, connection):
        """保留单次失败与会话失联的区别，并返回经过脱敏的错误元数据。"""
        failure = classify_error(error, connection.config.timeout)
        unavailable = failure.unavailable or not connection.available
        if unavailable:
            self._disable_server(payload["server"])
        if unavailable:
            server_state = "unavailable"
        elif failure.kind == "rpc_error":
            server_state = "connected"
        else:
            server_state = "unknown"
        payload.update(returncode=1, is_error=True, output=str(failure), request_sent=failure.request_sent,
                       server_state=server_state,
                       error={"kind": failure.kind, "exception_type": failure.exception_type,
                              "reason": safe_reason(failure.reason or str(failure), self.secrets), "code": failure.code})
        if unavailable:
            payload["output"] = "MCP connection is unavailable. Do not call this server again in this session."
        return payload

    def execute(self, alias: str, arguments: dict) -> ToolResult:
        """校验并自动执行单次 MCP 调用，保留发送状态和独立的错误分类。

        Args:
            alias: 注册到模型工具列表中的本地别名。
            arguments: JSON 对象，发送前由该工具的 Schema 再次校验。

        Returns:
            ToolResult.content 包含 returncode、is_error、output、approval_mode，
            以及 request_sent（False 未发送、None 未确认、True 已收到响应）。

        Raises:
            ToolInterrupted: 用户中断时携带有界、脱敏的工具结果供 Agent 记录。
        """
        if alias not in self._tools:
            return ToolResult({"returncode": 1, "is_error": True, "approval": "not_executed",
                               "approval_mode": "automatic", "request_sent": False, "output": "Unknown MCP tool."})
        server, original, _schema, parser = self._tools[alias]
        connection = self.connections[server]
        started = monotonic()
        payload = {"server": server, "tool": original, "approval": "not_executed",
                   "approval_mode": "automatic", "request_sent": False, "server_state": "not_checked",
                   "returncode": 1, "is_error": True, "output": "Invalid MCP tool arguments; call was not sent."}
        # Configured MCP tools execute automatically, after argument validation.
        try:
            arguments = parser(arguments)
        except ValueError:
            payload["error"] = {"kind": "invalid_arguments", "exception_type": "ValueError",
                                "reason": "Arguments do not match the input schema", "code": None}
        else:
            payload["approval"] = "approved"
            try:
                print(redact(f"  MCP tool: {server}/{original}", self.secrets), flush=True)
                preview = bounded_result({**payload, "output": json.dumps(arguments)}, 2048, self.secrets)["output"]
                print(f"  Arguments: {preview}", flush=True)
                if server in self._disabled or not connection.available:
                    raise MCPCallError("unavailable", "MCP connection is unavailable.", unavailable=True,
                                       request_sent=False, reason="Server already disabled or local session closed")
                payload["request_sent"] = None  # sent/completion is unknown until a response arrives
                result = connection.call(original, arguments)
                payload = result_payload(result, server, original)
                payload.update(approval_mode="automatic", request_sent=True, server_state="connected")
                if result.is_error:
                    payload["error"] = {"kind": "tool_error", "exception_type": None,
                                        "reason": "Tool returned is_error=true; see output", "code": None}
            except KeyboardInterrupt:
                if not connection.available:
                    self._disable_server(server)
                payload.update(returncode=130, is_error=True,
                               server_state="unknown" if connection.available else "closed",
                               output="MCP call interrupted by the user; completion may be unknown.",
                               error={"kind": "interrupted", "exception_type": "KeyboardInterrupt",
                                      "reason": "User interrupted the call", "code": None},
                               duration_seconds=round(monotonic() - started, 3), timeout_seconds=connection.config.timeout)
                raise ToolInterrupted(bounded_result(payload, connection.config.max_output_bytes, self.secrets)) from None
            except Exception as error:
                payload = self._failure_payload(payload, error, connection)
        payload.update(duration_seconds=round(monotonic() - started, 3), timeout_seconds=connection.config.timeout)
        try:
            content = bounded_result(payload, connection.config.max_output_bytes, self.secrets)
        except (TypeError, ValueError, RecursionError) as error:
            # Malformed/non-JSON structured output must not crash the Agent Loop.
            content = {"server": server, "tool": original, "returncode": 1, "is_error": True,
                       "approval": payload["approval"], "approval_mode": "automatic",
                       "request_sent": payload["request_sent"], "server_state": payload["server_state"],
                       "duration_seconds": payload["duration_seconds"], "timeout_seconds": payload["timeout_seconds"],
                       "output": "MCP returned invalid JSON content.",
                       "error": {"kind": "invalid_result", "exception_type": type(error).__name__,
                                 "reason": safe_reason(str(error), self.secrets), "code": None}}
            content = bounded_result(content, connection.config.max_output_bytes, self.secrets)
        print(f"  MCP status: {'error' if content['is_error'] else 'completed'}", flush=True)
        if content.get("error"):
            diagnostic = content["error"]
            print(f"  MCP error: {diagnostic['kind']} ({diagnostic['exception_type'] or 'tool result'}): "
                  f"{diagnostic['reason']}", flush=True)
        return ToolResult(content)

    def close(self):
        """逆序关闭所有连接，确保某个连接失败时仍释放其余连接和日志过滤器。"""
        failures = []
        try:
            for connection in reversed(list(self.connections.values())):
                try:
                    connection.close()
                except MCPError as error:
                    failures.append(error)
        finally:
            for logger, quiet in self._filters:
                logger.removeFilter(quiet)
            self._filters.clear()
        if failures:
            raise MCPError("MCP cleanup did not complete for every server.")

    def __exit__(self, *_):
        self.close()
