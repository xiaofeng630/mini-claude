
# src/repopilot/model_types.py

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from repopilot.model import TokenUsage


@dataclass(frozen=True)
class ToolCall:
    """经过解析和参数校验的模型工具调用。"""

    # 工具名称，例如 bash、download_file
    name: str

    # 模型生成的工具调用 ID
    tool_call_id: str

    # 已通过 Registry 校验的参数
    arguments: dict[str, Any]

    # 模型返回的原始 assistant 消息
    # 后续加入 messages，保留完整 Tool Calling 协议
    message: dict

    # 模型 API 报告的 Token 消耗
    usage: "TokenUsage | None" = None

    # 向用户展示的简短执行进度
    progress: str = ""

    # 供应商返回的结束原因，旧调用方可以省略。
    finish_reason: str | None = None
    reasoning_tokens: int | None = None
