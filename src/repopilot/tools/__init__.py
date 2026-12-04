from collections.abc import Collection

from .registry import ToolRegistry
from .parsers import parse_bash, parse_bash_with_access, parse_download_file, parse_finish, parse_load_skill
from .schemas import BASH_TOOL, BASH_WITH_ACCESS_TOOL, DOWNLOAD_TOOL, FINISH_TOOL, LOAD_SKILL_TOOL
from .builtins import execute_bash, execute_access, execute_download, execute_finish, execute_load_skill
from .executor import ToolExecutor


# 默认工具只在这里配对 Schema、Parser 和 Handler；两个对象沿用各自职责。
_DEFAULT_TOOLS = (
    (BASH_TOOL, parse_bash, execute_bash),
    (BASH_WITH_ACCESS_TOOL, parse_bash_with_access, execute_access),
    (DOWNLOAD_TOOL, parse_download_file, execute_download),
    (FINISH_TOOL, parse_finish, execute_finish),
    (LOAD_SKILL_TOOL, parse_load_skill, execute_load_skill),
)


def create_default_registry(*, names: Collection[str] | None = None) -> ToolRegistry:
    """创建包含当前内置工具的注册表。"""

    registry = ToolRegistry()

    for schema, parser, _handler in _DEFAULT_TOOLS:
        if names is None or schema["function"]["name"] in names:
            registry.register(schema, parser)

    return registry


def create_default_executor(*, names: Collection[str] | None = None) -> ToolExecutor:
    """创建与默认 Registry 完全对应的内置工具执行器。"""
    executor = ToolExecutor()
    for schema, _parser, handler in _DEFAULT_TOOLS:
        name = schema["function"]["name"]
        if names is None or name in names:
            executor.register(name, handler)
    return executor
