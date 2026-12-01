"""User-configured Streamable HTTP endpoints and environment-backed headers."""

import json
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from repopilot.storage import mcp_config_path


class MCPError(RuntimeError):
    """Safe, client-authored diagnostic; never includes server exception text."""


@dataclass(frozen=True)
class ServerConfig:
    name: str
    url: str = field(repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    timeout: float = 30
    max_output_bytes: int = 32768
    secrets: tuple[str, ...] = field(default=(), repr=False)


def _expand_header(value: str, secrets: list[str]) -> str:
    """展开环境变量并登记敏感值；非法引用或非 ASCII/控制字符使配置失败。"""
    pattern = r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}"
    if "${" in re.sub(pattern, "", value):
        raise ValueError("invalid environment reference")

    def replace(match):
        resolved = os.environ.get(match[1])
        if not resolved:
            raise ValueError("missing environment variable")
        secrets.append(resolved)
        return resolved

    expanded = re.sub(pattern, replace, value)
    if any(ord(char) < 32 or ord(char) == 127 for char in expanded):
        raise ValueError("invalid HTTP header value")
    # httpx2 uses ASCII for string headers; reject invalid values before connecting.
    expanded.encode("ascii")
    return expanded


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def load_config(home: Path | None = None) -> list[ServerConfig]:
    """读取用户端点配置，先完成文件权限、URL、Header 和额度校验。

    Returns:
        已校验的服务器配置列表；文件不存在时返回空列表。

    Raises:
        MCPError: 任一配置无效；报错不包含 URL、Header 或环境变量内容。
    """
    path = mcp_config_path(home)
    try:
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError("symlink configuration")
        if not path.exists():
            return []
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o022:
                raise ValueError("configuration must be a private regular file")
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError("configuration too large")
        data = json.loads(raw, object_pairs_hook=_unique_object)
        if not isinstance(data, dict) or set(data) != {"mcpServers"}:
            raise ValueError("expected mcpServers")
        definitions = data["mcpServers"]
        if not isinstance(definitions, dict) or len(definitions) > 8:
            raise ValueError("expected at most eight servers")
        servers = []
        for name, item in definitions.items():
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name) or not isinstance(item, dict):
                raise ValueError("invalid server definition")
            if set(item) - {"url", "headers", "type", "timeout", "max_output_bytes"}:
                raise ValueError("unsupported server option")
            url, headers = item.get("url"), item.get("headers", {})
            timeout, limit = item.get("timeout", 30), item.get("max_output_bytes", 32768)
            if item.get("type", "streamable_http") != "streamable_http" or not isinstance(url, str):
                raise ValueError("expected Streamable HTTP URL")
            if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url):
                raise ValueError("invalid endpoint URL")
            parsed = urlsplit(url)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.fragment
                    or parsed.username is not None or parsed.password is not None):
                raise ValueError("expected HTTP(S) URL without embedded credentials or fragment")
            parsed.port  # validate malformed/out-of-range ports before connecting
            if (not isinstance(headers, dict)
                    or any(not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", key)
                           or not isinstance(value, str) for key, value in headers.items())
                    or len({key.lower() for key in headers}) != len(headers)):
                raise ValueError("invalid HTTP headers")
            secrets = []
            expanded = {key: _expand_header(value, secrets) for key, value in headers.items()}
            if (type(timeout) not in (float, int) or not 0.1 <= timeout <= 300
                    or type(limit) is not int or not 1024 <= limit <= 65536):
                raise ValueError("invalid limits")
            servers.append(ServerConfig(name, url, expanded, float(timeout), limit, tuple(secrets)))
        return servers
    except (OSError, ValueError, TypeError):
        raise MCPError("Invalid ~/.repopilot/mcp.json; no MCP connections opened. "
                       "Check HTTP URLs, headers, referenced environment variables, and file permissions.") from None
