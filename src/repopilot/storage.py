"""Local, project-scoped storage for RepoPilot conversations."""

import fcntl
import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def bash_output_directory(repo: Path) -> Path:
    return project_storage_path(repo) / "bash-outputs"


@contextmanager
def _bash_output_lock(directory: Path):
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(directory / ".quota.lock", flags, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def reserve_bash_output(repo: Path, command_limit: int, project_limit: int):
    """Reserve a sparse file's logical size against the project quota."""
    directory = project_storage(repo) / "bash-outputs"
    if directory.is_symlink():
        raise ValueError(f"Bash output directory must not be a symbolic link: {directory}")
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    with _bash_output_lock(directory):
        used = sum(path.lstat().st_size for path in directory.iterdir() if path.suffix in {".part", ".raw"})
        capacity = min(command_limit, project_limit - used)
        if capacity <= 0:
            return None
        path = directory / f"{uuid4().hex}.part"
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        stream = os.fdopen(descriptor, "r+b", buffering=0)
        try:
            stream.truncate(capacity)
        except BaseException:
            stream.close()
            path.unlink()
            raise
        return path, stream, capacity


def publish_bash_output(path: Path) -> Path:
    destination = path.with_suffix(".raw")
    with _bash_output_lock(path.parent):
        path.rename(destination)
    return destination


def save_tool_output(repo: Path, session_id: str, content: str) -> Path:
    """将原始工具 content 持久化到项目运行目录，返回可供恢复时读取的路径。

    session_id 仅允许安全标识符；目录拒绝符号链接，文件以独占方式创建并同步。
    不自动删除归档，因为旧会话仍可能通过 output_file 引用它。
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
        raise ValueError("Invalid tool output session ID")
    # 与会话一起存放完整原件，恢复日志时预览中的 output_file 仍然有效。
    directory = project_storage(repo) / "tool-results"
    for folder in (directory, directory / session_id):
        if folder.is_symlink():
            raise ValueError(f"Tool output directory must not be a symbolic link: {folder}")
        folder.mkdir(mode=0o700, exist_ok=True)
    path = directory / session_id / f"{uuid4().hex}.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def settings_path(home: Path | None = None) -> Path:
    """Return the shared, user-managed model settings path."""
    base = home if home is not None else Path.home()
    return base / ".repopilot" / "settings.json"


def mcp_config_path(home: Path | None = None) -> Path:
    """Return the user-managed MCP configuration; never create it."""
    base = home if home is not None else Path.home()
    return base / ".repopilot" / "mcp.json"


def project_storage_path(repo: Path, home: Path | None = None) -> Path:
    """Compute the stable runtime path without creating or changing files."""
    repo = repo.resolve()
    base = home if home is not None else Path.home()
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", repo.name).strip(".-") or "project"
    digest = hashlib.sha256(str(repo).encode()).hexdigest()[:12]
    return base / ".repopilot" / "projects" / f"{name[:60]}-{digest}"


def project_storage(repo: Path, home: Path | None = None) -> Path:
    """Create the user-level runtime directory for one resolved project path."""
    repo = repo.resolve()
    base = home if home is not None else Path.home()
    root = base / ".repopilot"
    projects = root / "projects"
    for folder in (root, projects):
        if folder.is_symlink():
            raise ValueError(f"Storage directory must not be a symbolic link: {folder}")
        folder.mkdir(mode=0o700, exist_ok=True)
        folder.chmod(0o700)
    directory = project_storage_path(repo, base)
    if directory.is_symlink():
        raise ValueError(f"Storage directory must not be a symbolic link: {directory}")
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    metadata = directory / "project.json"
    if metadata.is_symlink():
        raise ValueError(f"Project metadata must not be a symbolic link: {metadata}")
    if not metadata.exists():
        temporary = directory / f"project.{uuid4().hex}.tmp"
        temporary.touch(mode=0o600)
        temporary.write_text(json.dumps({"path": str(repo)}, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(metadata)
    elif json.loads(metadata.read_text()).get("path") != str(repo):
        raise ValueError(f"Project storage path mismatch: {directory}")
    metadata.chmod(0o600)
    return directory


def new_session_path(repo: Path, home: Path | None = None) -> Path:
    """创建权限受限的 sessions 目录并分配路径，日志文件由首次保存创建。"""
    sessions = project_storage(repo, home) / "sessions"
    if sessions.is_symlink():
        raise ValueError(f"Storage directory must not be a symbolic link: {sessions}")
    sessions.mkdir(mode=0o700, exist_ok=True)
    sessions.chmod(0o700)
    return sessions / f"{uuid4().hex}.jsonl"


def migrate_legacy_runs(home: Path | None = None) -> int:
    """Move recognizable records from the old shared runs directory."""
    base = home if home is not None else Path.home()
    old_runs = base / ".repopilot" / "runs"
    if not old_runs.is_dir() or old_runs.is_symlink():
        return 0
    moved = 0
    for source in old_runs.glob("*.json"):
        if source.is_symlink():
            continue
        try:
            record = json.loads(source.read_text())
            messages = record["messages"]
            first_task = messages[1]["content"]
            project_line, separator, _ = first_task.partition("\nTask: ")
            if not separator or not project_line.startswith("Project directory: "):
                continue
            repo = Path(project_line.removeprefix("Project directory: "))
            if not repo.is_absolute():
                continue
            sessions = project_storage(repo, base) / "sessions"
            if sessions.is_symlink():
                continue
            sessions.mkdir(mode=0o700, exist_ok=True)
            sessions.chmod(0o700)
            destination = sessions / source.name
            if destination.exists() or destination.is_symlink():
                continue
            source.rename(destination)
            destination.chmod(0o600)
            moved += 1
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            # Preserve unrecognized or unreadable records in the old location.
            continue
    return moved
