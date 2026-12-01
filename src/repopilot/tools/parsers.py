"""内置工具的参数校验；这里只处理参数，不构造 Agent 的 Reply。"""


def _shell_arguments(arguments: dict, name: str) -> tuple[str, str]:
    """校验命令和进度，返回原始命令及去除首尾空白的进度。"""
    # 命令仅校验非空，保留模型给出的原始空白；进度说明会去掉首尾空白。
    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError(f"{name} tool call needs a command")
    progress = arguments.get("progress")
    if not isinstance(progress, str) or not progress.strip():
        raise ValueError(f"{name} tool call needs a progress update")
    return command, progress.strip()


def parse_bash(arguments: dict) -> dict[str, str]:
    """只保留已校验的 command 和 progress。"""
    command, progress = _shell_arguments(arguments, "bash")
    return {"command": command, "progress": progress}


def parse_bash_with_access(arguments: dict) -> dict[str, str]:
    """校验 Shell 参数和单次路径权限，兼容 read/write 两种调用。"""
    command, progress = _shell_arguments(arguments, "bash_with_access")
    path = arguments.get("path")
    access = arguments.get("access")
    if not isinstance(path, str) or not path.strip() or access not in ("read", "write"):
        raise ValueError("bash_with_access needs a path and read or write access")
    # 路径与命令一样保留原样，交由现有 Agent 路径处理逻辑使用。
    return {"command": command, "progress": progress, "path": path, "access": access}


def parse_download_file(arguments: dict) -> dict[str, str]:
    """校验下载所需字符串，URL 和目标路径安全性由环境层检查。"""
    url = arguments.get("url")
    path = arguments.get("path")
    progress = arguments.get("progress")
    if not all(isinstance(value, str) and value.strip() for value in (url, path, progress)):
        raise ValueError("download_file needs a URL, path, and progress update")
    return {"url": url.strip(), "path": path.strip(), "progress": progress.strip()}


def parse_finish(arguments: dict) -> dict[str, str]:
    """校验非空总结，保持原始文本及其首尾空白。"""
    summary = arguments.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("finish tool call needs a summary")
    # 与旧实现一致：只校验非空，不删除总结文本的首尾空白。
    return {"summary": summary}


def parse_load_skill(arguments: dict) -> dict[str, str]:
    """仅接受 name 字段，具体名称必须由 SkillManager 的注册项解析。"""
    name = arguments.get("name")
    if not isinstance(name, str) or not name.strip() or arguments.keys() != {"name"}:
        raise ValueError("load_skill needs only a nonempty skill name")
    return {"name": name}


BUILTIN_PARSERS = {
    "bash": parse_bash,
    "bash_with_access": parse_bash_with_access,
    "download_file": parse_download_file,
    "finish": parse_finish,
    "load_skill": parse_load_skill,
}
