
from collections.abc import Callable

from repopilot.model_types import ToolCall
from .registry import ToolRegistry
from .types import ToolContext, ToolResult


# 每种工具执行器都遵守统一签名
ToolHandler = Callable[[dict, ToolContext], ToolResult]


class ToolExecutor:
    """根据工具名称分派执行逻辑。"""

    def __init__(self):
        # 工具名 → 执行函数
        self._handlers: dict[str, ToolHandler] = {}

    def register(
        self,
        name: str,
        handler: ToolHandler
    ) -> None:
        """注册唯一且可调用的工具处理函数。"""
        if name in self._handlers:
            raise ValueError(f"Duplicate tool executor: {name}")
        if not callable(handler):
            raise ValueError(f"Tool executor for {name} must be callable")

        self._handlers[name] = handler

    def names(self) -> frozenset[str]:
        """返回可执行工具名称，用于正式运行前核对模型声明。"""
        return frozenset(self._handlers)

    def validate_registry(self, registry: ToolRegistry) -> None:
        """拒绝向模型公布没有执行器的工具。"""
        advertised = {schema["function"]["name"] for schema in registry.schemas()}
        missing = advertised - self.names()
        if missing:
            raise ValueError(f"No executor for advertised tool(s): {', '.join(sorted(missing))}")

    def execute(
        self,
        tool_call: ToolCall,
        context: ToolContext
    ) -> ToolResult:
        """按名称执行已校验参数；业务异常由 Agent 保存状态后处理。"""
        handler = self._handlers.get(tool_call.name)

        if handler is None:
            raise ValueError(f"No executor for tool: {tool_call.name}")

        # 参数在模型层已经校验过
        # 这里直接传给对应执行函数
        return handler(tool_call.arguments, context)
