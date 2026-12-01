"""Classify per-request failures separately from a lost MCP session."""

import asyncio
import re

import anyio
import httpx2
from mcp.shared.exceptions import MCPError as SDKMCPError
from mcp.types import CONNECTION_CLOSED, INVALID_REQUEST, REQUEST_TIMEOUT

from .adapter import redact
from .config import MCPError


class MCPCallError(MCPError):
    def __init__(self, kind, message, *, exception_type=None, reason=None, code=None,
                 unavailable=False, request_sent=None):
        super().__init__(message)
        self.kind, self.code = kind, code
        self.exception_type = exception_type or type(self).__name__
        self.reason = reason or message
        self.unavailable, self.request_sent = unavailable, request_sent


def classify_error(error: BaseException, timeout: float) -> MCPCallError:
    """解开任务组异常，区分请求超时、协议错误与已确认断连，不擅自重试。"""
    if isinstance(error, MCPCallError):
        return error
    # Task groups wrap transport exceptions. Keep the underlying diagnostic.
    while getattr(error, "exceptions", None):
        error = next((item for item in error.exceptions if not isinstance(item, asyncio.CancelledError)),
                     error.exceptions[0])
    if isinstance(error, MCPCallError):
        return error
    code = error.code if isinstance(error, SDKMCPError) else None
    timeout_error = (isinstance(error, (TimeoutError, httpx2.TimeoutException))
                     or isinstance(error, SDKMCPError) and code == REQUEST_TIMEOUT)
    disconnected = (isinstance(error, (ConnectionError, httpx2.NetworkError, httpx2.RemoteProtocolError,
                                       anyio.BrokenResourceError, anyio.ClosedResourceError, anyio.EndOfStream))
                    or isinstance(error, SDKMCPError) and code == CONNECTION_CLOSED)
    terminated = isinstance(error, SDKMCPError) and code == INVALID_REQUEST and error.message == "Session terminated"
    if timeout_error:
        kind = "timeout"
        message = (f"MCP call timed out (limit {timeout:g}s); completion is unknown. "
                   "Do not repeat this request automatically. The server is not declared unavailable.")
    elif disconnected or terminated:
        kind = "disconnected"
        message = "MCP connection is unavailable. Do not call this server again in this session."
    else:
        kind = "rpc_error" if isinstance(error, SDKMCPError) else "call_error"
        message = "MCP request failed; the connection is retained. No automatic retry was attempted."
    return MCPCallError(kind, message, exception_type=type(error).__name__,
                        reason=str(error) or (f"Request exceeded {timeout:g}s deadline" if timeout_error else kind),
                        code=code, unavailable=disconnected or terminated,
                        request_sent=True if isinstance(error, SDKMCPError) and kind == "rpc_error" else None)


def safe_reason(reason: str, secrets: tuple[str, ...]) -> str:
    """移除敏感值、URL 和控制字符，返回最多 240 字节的可展示诊断。"""
    reason = redact(reason, secrets)
    # HTTP/library errors can include URLs or credential fields beyond the configured endpoint.
    reason = re.sub(r"https?://[^\s<>\"']+", "[url]", reason, flags=re.I)
    reason = re.sub(r"\bBearer\s+[^\s,;\"'}]+", "Bearer [redacted]", reason, flags=re.I)
    reason = re.sub(r"\b(authorization|api[_-]?key|token|password)\s*[:=]\s*[^,;\s]+",
                    r"\1=[redacted]", reason, flags=re.I)
    reason = " ".join("".join(char for char in reason if char.isprintable() or char.isspace()).split())
    return reason.encode("utf-8")[:240].decode("utf-8", errors="ignore")
