"""内置工具的执行逻辑。"""

from pathlib import Path

from repopilot.environment import BashInterrupted, Observation, default_writable_roots
from repopilot.skills import SkillError

from .types import AccessAudit, DownloadAudit, ToolContext, ToolInterrupted, ToolResult


def _execute_shell(context: ToolContext, command: str, **kwargs) -> Observation:
    try:
        result = context.environment.execute(command, **kwargs)
    except BashInterrupted as error:
        raise ToolInterrupted(error.observation.tool_content()) from None
    # Custom environments have historically needed only output and returncode.
    return result if isinstance(result, Observation) else Observation(result.output, result.returncode)


def execute_bash(arguments: dict, context: ToolContext) -> ToolResult:
    """执行已校验命令，保持环境的退出码和输出结构。"""
    observation = _execute_shell(context, arguments["command"])
    return ToolResult(content=observation.tool_content())


def execute_access(arguments: dict, context: ToolContext) -> ToolResult:
    """仅审批额外写权限；已有读/写权限直接执行，不能因模型选错工具而重复审批。"""
    command = arguments["command"]
    access = arguments["access"]
    path = Path(arguments["path"]).expanduser()
    path = (path if path.is_absolute() else context.environment.cwd / path).resolve()
    default_write = access == "write" and any(
        path.is_relative_to(root) for root in default_writable_roots(context.environment.cwd))
    # Keep legacy read calls compatible without prompting or granting any writes.
    if access == "read":
        print(f"  Read access already allowed: {path}", flush=True)
        approved = True
    elif default_write:
        print(f"  Write access already allowed: {path}", flush=True)
        approved = True
    else:
        print(f"  Requested {access} access: {path}", flush=True)
        approved = (context.approve_access(path, access, command)
                    if context.approve_access is not None else False)
    audit = AccessAudit(str(path), access, command, approved)
    if approved:
        try:
            if default_write:
                # 不新增路径授权：命令内的其他写入和软链接仍受原始沙箱约束。
                observation = _execute_shell(context, command)
            else:
                observation = _execute_shell(context, command, extra_path=path, access=access)
        except BaseException:
            # 工具没有正常返回时，仍把已经作出的审批决定交给 Agent。
            if context.record_event is not None:
                context.record_event(audit)
            raise
    else:
        observation = Observation(f"User denied {access} access to {path}.\n", 126)

    return ToolResult(
        content=observation.tool_content(),
        events=[audit],
    )


def execute_download(arguments: dict, context: ToolContext) -> ToolResult:
    """自动下载并记录审计；失败终结当前任务，避免隐式改变训练策略。"""
    url = arguments["url"]
    path = Path(arguments["path"]).expanduser()
    path = (path if path.is_absolute() else context.environment.cwd / path).resolve()
    print(f"  Requested download: {url} -> {path}", flush=True)

    audit = DownloadAudit(url, str(path), True)
    try:
        observation = context.environment.download(url, path)
    except BaseException:
        # 下载已开始但未正常结束时，保留下载审计记录。
        if context.record_event is not None:
            context.record_event(audit)
        raise

    failed = observation.returncode != 0
    summary = ""
    if failed:
        summary = ("Download did not complete; task stopped before changing the training strategy. "
                   + observation.output.strip())
    return ToolResult(
        content={"returncode": observation.returncode, "output": observation.output},
        is_terminal=failed,
        summary=summary,
        events=[audit],
    )


def execute_finish(arguments: dict, context: ToolContext) -> ToolResult:
    """将模型总结回填为终结工具结果。"""
    summary = arguments["summary"]
    return ToolResult(
        content={"status": "finished", "summary": summary},
        is_terminal=True,
        summary=summary,
    )


def execute_load_skill(arguments: dict, context: ToolContext) -> ToolResult:
    """加载当前任务的指令；重复加载返回状态，读取错误转换成普通工具错误。"""
    name = arguments["name"]
    manager = context.skill_manager
    try:
        if manager is None or name not in {item["name"] for item in manager.list_skills()}:
            raise SkillError(f"Unknown skill: {name}")
        if name in context.loaded_skills:
            return ToolResult({"status": "already_loaded", "name": name,
                               "output": "Full instructions are retained in this task's earlier load_skill result."})
        return ToolResult({"status": "loaded", **manager.load_skill(name)})
    except SkillError as error:
        return ToolResult({"status": "error", "returncode": 1, "name": name, "output": str(error)})
