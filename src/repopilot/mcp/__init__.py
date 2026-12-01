"""Minimal Streamable HTTP MCP integration using the official SDK."""

from .client import MCPManager
from .config import MCPError

__all__ = ["MCPManager", "MCPError"]
