"""工具执行所需的公共数据结构。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from repopilot.environment import LocalEnvironment

if TYPE_CHECKING:
    from repopilot.skills import SkillManager


@dataclass(frozen=True)
class ToolResult:
    """一次工具执行产生的结果，由 Agent 回填为工具消息。"""

    content: dict[str, Any]
    is_terminal: bool = False
    summary: str = ""
    events: list["ToolEvent"] = field(default_factory=list)


class ToolInterrupted(KeyboardInterrupt):
    """An interrupted tool can retain its result/audit metadata in the normal journal."""

    def __init__(self, content: dict[str, Any]):
        super().__init__("Tool interrupted by the user")
        self.content = content


@dataclass(frozen=True)
class AccessAudit:
    """一次额外路径权限审批。"""

    path: str
    access: str
    command: str
    approved: bool


@dataclass(frozen=True)
class DownloadAudit:
    """一次文件下载操作记录。"""

    url: str
    path: str
    approved: bool


ToolEvent = AccessAudit | DownloadAudit


@dataclass(frozen=True)
class ToolContext:
    """工具执行时由 Agent 提供的环境、审批与审计回调。"""

    environment: LocalEnvironment
    approve_access: Callable[[Path, str, str], bool] | None = None
    # 执行抛出异常或被中断时，把已经作出的决定交给 Agent 保存。
    record_event: Callable[[ToolEvent], None] | None = None
    skill_manager: "SkillManager | None" = None
    loaded_skills: dict[str, list[dict]] = field(default_factory=dict)
