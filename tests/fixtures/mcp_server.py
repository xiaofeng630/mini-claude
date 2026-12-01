"""Official SDK HTTP server in memory; no child process or network listener."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx2
from mcp.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool
from starlette.responses import Response


_REAL_HTTP_CLIENT = httpx2.AsyncClient


class HTTPFixture:
    def __init__(self):
        self.requests = []
        self.calls = []
        self.clients = []
        self.closed = False
        self.disconnect = False
        self.status = None
        self.hang_delete = False
        self.owner_tasks = []

    async def list_tools(self, context, params):
        return ListToolsResult(tools=[Tool(name=name, inputSchema=schema) for name, schema in (
            ("get-sum", {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                         "required": ["a", "b"]}),
            ("echo", {"type": "object"}), ("fail", {"type": "object"}),
            ("sleep", {"type": "object"}),
        )])

    async def call_tool(self, context, params):
        args = params.arguments or {}
        self.calls.append((params.name, args))
        if params.name == "sleep":
            await asyncio.sleep(60)
        if params.name == "fail":
            return CallToolResult(content=[TextContent(type="text", text="Tool error")], isError=True)
        if params.name == "get-sum":
            return CallToolResult(content=[TextContent(type="text", text=str(args["a"] + args["b"]))])
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(args))], structuredContent=args)

    @asynccontextmanager
    async def http_client(self, **kwargs):
        # Enter and close the official server lifespan in the client's worker loop.
        server = Server("http-fixture", on_list_tools=self.list_tools, on_call_tool=self.call_tool)
        manager = StreamableHTTPSessionManager(server, json_response=True)

        async def app(scope, receive, send):
            self.requests.append((scope["method"], dict(scope["headers"])))
            if self.hang_delete and scope["method"] == "DELETE":
                await asyncio.sleep(60)
            if self.disconnect:
                raise httpx2.ConnectError("SECRET_FROM_REMOTE_SERVER")
            if self.status is not None:
                await Response(status_code=self.status)(scope, receive, send)
                return
            await manager.handle_request(scope, receive, send)

        self.owner_tasks.append(asyncio.current_task())
        try:
            async with manager.run():
                async with _REAL_HTTP_CLIENT(transport=httpx2.ASGITransport(app=app), **kwargs) as client:
                    self.clients.append(client)
                    yield client
        finally:
            self.owner_tasks.append(asyncio.current_task())
            self.closed = True
