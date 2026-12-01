"""Append-only session events and reconstruction of the current agent state."""

import json
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


# 保存与重放共用同一映射；顺序也决定一次检查点内各类记录的写入顺序。
RECORD_COLLECTIONS = {
    "model_call": "model_calls",
    "access_decision": "access_decisions",
    "download_decision": "download_decisions",
    "compaction": "compactions",
    "compaction_failure": "compaction_failures",
}

SUCCESSFUL_COMPLETION_REASONS = ("text_reply", "terminal_tool")


def read_events(path: Path) -> list[dict]:
    """Read a JSONL journal; old single-object JSON records remain readable."""
    content = path.read_text()
    try:
        legacy = json.loads(content)
    except json.JSONDecodeError:
        pass
    else:
        if isinstance(legacy, dict) and "type" not in legacy:
            return [{"type": "legacy", "record": legacy}]
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def append_events(path: Path, events: list[dict]) -> None:
    """追加 UTF-8 JSONL 并同步到磁盘，拒绝符号链接日志路径。

    Args:
        path: 会话日志路径，父目录按需创建。
        events: 已按 parent_id 串联的事件；空列表不产生文件操作。

    Raises:
        ValueError: 日志路径为符号链接。
        OSError: 创建、写入或同步失败；不承诺崩溃时多事件的原子写入。
    """
    if not events:
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Session log must not be a symbolic link: {path}")

    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            stream.write("".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events))
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        # fdopen 接管前失败也要释放描述符；接管后则允许它已由流关闭。
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


def make_event(session_id: str, event_type: str, parent_id: str | None, **fields) -> dict:
    """创建含唯一 ID、UTC 时间和父事件 ID 的事件，业务字段由调用方提供。"""
    return {
        "id": uuid4().hex,
        "session_id": session_id,
        "parent_id": parent_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": event_type,
        **fields,
    }


def replay(events: list[dict]) -> dict:
    """依序重放事件，context_update 替换上下文，state 更新任务元数据。

    Returns:
        含 messages、模型/摘要/审批记录及 loaded_skills 消息对的最新状态。
        旧单对象 JSON 记录直接沿用原结构。

    Raises:
        ValueError: 活动 Skill 引用缺少对应的 assistant/tool 消息对。
    """

    if len(events) == 1 and events[0].get("type") == "legacy":
        return events[0]["record"]

    # 初始化空状态
    state = {
        "messages": [], "model_calls": [], "access_decisions": [],
        "download_decisions": [], "compactions": [],
        "compaction_failures": [],
    }

    # 按照日志顺序逐条重放事件
    for event in events:
        kind = event["type"]
        if kind == "message":
            # 普通消息直接追加到历史中
            state["messages"].append(event["message"])

        elif kind == "context_update":
            # 上下文压缩后，用新消息列表替换旧历史
            state["messages"] = event["messages"]

        elif kind in RECORD_COLLECTIONS:
            # 将各类执行记录追加到对应集合
            key = RECORD_COLLECTIONS[kind]
            state[key].append(event["record"])

        elif kind == "state":
            # 更新状态快照：
            # status、steps、summary、error 等
            state.update({name: event.get(name) for name in
                          ("status", "steps", "summary", "error", "project_directory", "current_task", "task_id",
                           "token_totals", "completion_reason")})
            # Missing in older journals: no active skill state to restore.
            state["loaded_skill_calls"] = event.get("loaded_skill_calls") or {}
    calls = {}
    for message in state["messages"]:
        for call in message.get("tool_calls") or []:
            calls[call.get("id")] = message
    results = {message.get("tool_call_id"): message for message in state["messages"]
               if message.get("role") == "tool"}
    state["loaded_skills"] = {}
    for name, identifier in state.get("loaded_skill_calls", {}).items():
        if identifier not in calls or identifier not in results:
            raise ValueError(f"Loaded skill snapshot missing from session context: {name}")
        state["loaded_skills"][name] = deepcopy([calls[identifier], results[identifier]])
    return state


def read_session(path: Path) -> dict:
    """Return the latest materialized state; read_events retains the complete history."""
    return replay(read_events(path))
