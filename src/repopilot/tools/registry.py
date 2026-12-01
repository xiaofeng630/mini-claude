from collections.abc import Callable
from copy import deepcopy
from typing import Any

from .parsers import BUILTIN_PARSERS


ArgumentParser = Callable[[dict], dict[str, Any]]


class ToolRegistry:
    """管理可供大模型调用的工具定义。"""

    def __init__(self):
        # 保存工具名称到 Schema 的映射
        self._schemas: dict[str, dict] = {}
        self._parsers: dict[str, ArgumentParser] = {}
        self._disabled: set[str] = set()

    def register(self, schema: dict, parser: ArgumentParser | None = None) -> None:
        """注册声明和解析器；旧调用方式会为内置工具补上默认解析器。"""

        # 从 JSON Schema 中提取工具名称
        name = schema["function"]["name"]

        # 防止同名工具重复注册
        if name in self._schemas:
            raise ValueError(
                f"Tool already registered: {name}"
            )

        # 先确定可调用的解析器，再写入两个映射，避免只向模型公布不可解析的工具。
        selected_parser = parser if parser is not None else BUILTIN_PARSERS.get(name)
        if selected_parser is None:
            raise ValueError(f"Tool {name} requires an argument parser")
        if not callable(selected_parser):
            raise ValueError(f"Tool {name} requires a callable argument parser")

        # 复制一份，避免外部修改原始 Schema；准备完成后再提交注册。
        copied_schema = deepcopy(schema)
        self._schemas[name] = copied_schema
        self._parsers[name] = selected_parser

    def parse(self, name: str, arguments: dict) -> dict[str, Any]:
        """按工具名分派参数校验；解析器不依赖 model.py 的 Reply 类型。"""
        parser = self._parsers.get(name)
        if parser is None:
            raise ValueError(f"Unknown tool: {name}")
        return parser(arguments)

    def get(self, name: str) -> dict:
        """根据名称获取某个工具的 Schema。"""

        if name not in self._schemas:
            raise ValueError(
                f"Unknown tool: {name}"
            )

        return deepcopy(self._schemas[name])

    def schemas(self) -> list[dict]:
        """返回传递给 LLM 的全部工具声明。"""

        return [
            deepcopy(schema)
            for name, schema in self._schemas.items() if name not in self._disabled
        ]

    def disable(self, name: str) -> None:
        """Hide a failed tool from new requests; retain its parser for stale calls."""
        if name not in self._schemas:
            raise ValueError(f"Unknown tool: {name}")
        self._disabled.add(name)
