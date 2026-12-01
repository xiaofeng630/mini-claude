"""Build task rollouts from append-only session JSONL, without replay or model calls.

File order is authoritative: timestamps may be equal or move backwards. Context
snapshots are metadata, except for a provably appended suffix after an instruction
or skill refresh. Summaries and archived contexts never become original messages.
No referenced tool-output files are opened. Missing evidence stays explicit.
"""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from repopilot.memory.loading import is_memory_context


class RolloutFormatError(ValueError):
    """The input cannot be read as one session's JSONL records."""


@dataclass(frozen=True)
class RolloutIssue:
    code: str
    source_line: int
    source_event_id: str | None


@dataclass
class RolloutEvent:
    event_id: str
    source_line: int
    source_event_id: str | None
    source_pointer: str
    kind: str
    role: str
    content: str
    step: int | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None
    call_event_id: str | None = None
    source_tool_call_event_id: str | None = None
    provenance: str = "record"
    data: dict = field(default_factory=dict)


@dataclass
class MemoryRollout:
    session_id: str
    task_id: str
    task: str | None
    status: str = "unknown"
    events: list[RolloutEvent] = field(default_factory=list)
    final_summary: str | None = None
    error: str | None = None
    issues: list[RolloutIssue] = field(default_factory=list)
    completion_reason: str | None = None


@dataclass
class _Record:
    line: int
    data: dict
    session_id: str
    id_namespace: str
    issues: list[RolloutIssue] = field(default_factory=list)

    def issue(self, code: str) -> RolloutIssue:
        identifier = self.data.get("id")
        return RolloutIssue(code, self.line, identifier if isinstance(identifier, str) else None)

    def event(self, kind: str, role: str = "metadata", content: Any = "",
              pointer: str = "", **fields) -> RolloutEvent:
        identifier = self.data.get("id")
        identifier = identifier if isinstance(identifier, str) and identifier else None
        # Line and pointer disambiguate duplicate/missing record IDs and expansions.
        return RolloutEvent(
            event_id=f"{self.id_namespace}:line:{self.line}:{identifier or ''}#{pointer}",
            source_line=self.line, source_event_id=identifier, source_pointer=pointer,
            kind=kind, role=role, content=_text(content), **fields)


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


def _step(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _task(message: dict) -> str | None:
    if message.get("role") != "user" or not isinstance(message.get("content"), str):
        return None
    content = message["content"]
    if content.startswith("Task: "):
        return content[len("Task: "):]
    if content.startswith("Project directory: ") and "\nTask: " in content:
        return content.partition("\nTask: ")[2]
    return None


def _same_message(before: Any, after: Any) -> bool:
    """Only tolerate mutations the writer makes to existing instructions/results."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    if before.get("role") != after.get("role"):
        return False
    if before.get("role") == "system":
        return True
    if before.get("role") == "tool" and before.get("tool_call_id"):
        return before["tool_call_id"] == after.get("tool_call_id")
    return before == after


def _read_records(path: Path) -> list[_Record]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            try:
                data = json.loads(text)
            except json.JSONDecodeError as error:
                raise RolloutFormatError(f"{path}:{line}: invalid JSON: {error.msg}") from error
            if not isinstance(data, dict):
                raise RolloutFormatError(f"{path}:{line}: expected a JSON object")
            if "type" not in data and isinstance(data.get("messages"), list) and "status" in data:
                raise RolloutFormatError(f"{path}:{line}: legacy session snapshot is not an append-only journal")
            rows.append((line, data))
    sessions = {data["session_id"] for _, data in rows
                if isinstance(data.get("session_id"), str) and data["session_id"]}
    if len(sessions) > 1:
        raise RolloutFormatError(f"{path}: records contain multiple session IDs")
    session_id = next(iter(sessions), path.stem)
    records = []
    seen_ids = set()
    previous_id = None
    for line, data in rows:
        namespace = data.get("session_id")
        namespace = namespace if isinstance(namespace, str) and namespace else path.stem
        record = _Record(line, data, session_id, namespace)
        identifier = data.get("id")
        if not isinstance(identifier, str) or not identifier:
            record.issues.append(record.issue("missing_event_id"))
        elif identifier in seen_ids:
            record.issues.append(record.issue("duplicate_event_id"))
        else:
            seen_ids.add(identifier)
        if not isinstance(data.get("session_id"), str) or not data["session_id"]:
            record.issues.append(record.issue("missing_session_id"))
        if data.get("parent_id") is not None and data["parent_id"] != previous_id:
            record.issues.append(record.issue("missing_log_prefix" if not records else "broken_event_chain"))
        previous_id = identifier
        records.append(record)
    return records


class _Builder:
    def __init__(self, session_id: str, *, infer_tasks: bool = True):
        self.session_id = session_id
        # Explicitly bounded offline consumers disable all text-based splitting.
        # The existing Memory Pipeline retains its default behavior.
        self.infer_tasks = infer_tasks
        self.rollouts: list[MemoryRollout] = []
        self.current: MemoryRollout | None = None
        self.context: list = []
        self.model_steps: dict[str, int | None] = {}
        self.explicit_calls: dict[str, list[RolloutEvent]] = {}
        self.calls: list[RolloutEvent] = []
        self.call_records: set[str] = set()

    def start(self, record: _Record, task: str | None, pointer: str = "") -> None:
        self.link_tools()
        if self.current is not None and self.current.status not in {"submitted", "error", "interrupted"}:
            self.current.issues.append(record.issue("missing_final_state"))
        anchor = record.event("boundary", pointer=pointer).event_id
        self.current = MemoryRollout(self.session_id, anchor, task)
        self.rollouts.append(self.current)
        self.explicit_calls = {}
        self.calls = []
        self.call_records = set()

    def issue(self, record: _Record, code: str) -> None:
        assert self.current is not None
        issue = record.issue(code)
        if issue not in self.current.issues:
            self.current.issues.append(issue)

    def add(self, event: RolloutEvent) -> None:
        assert self.current is not None
        self.current.events.append(event)

    def message(self, record: _Record, message: Any, pointer: str, provenance: str,
                *, task_boundary: bool = True) -> None:
        if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                or message["role"] not in {"system", "user", "assistant", "tool"}):
            self.issue(record, "invalid_message")
            self.add(record.event("invalid_message", data=deepcopy(record.data)))
            return
        task = _task(message)
        if self.infer_tasks and task is not None and task_boundary:
            # A repeated task string still starts a distinct task. A state-only
            # provisional rollout can acquire its first actual task message.
            assert self.current is not None
            if self.current.task is None and not any(e.role != "system" and e.kind in {"message", "tool_call", "tool_result"}
                                                     for e in self.current.events):
                self.current.task = task
                self.current.task_id = record.event("boundary", pointer=pointer).event_id
            else:
                self.start(record, task, pointer)
        model_reference = record.data.get("model_call_event_id")
        event = record.event(
            "tool_result" if message["role"] == "tool" else "message",
            message["role"], message.get("content"), pointer,
            provenance=provenance, data=deepcopy(message),
            step=self.model_steps.get(model_reference) if isinstance(model_reference, str) else None,
            tool_call_id=message.get("tool_call_id") if isinstance(message.get("tool_call_id"), str) else None,
            tool_name=message.get("name") if isinstance(message.get("name"), str) else None)
        self.add(event)
        if "content" not in message and not message.get("tool_calls"):
            self.issue(record, "missing_message_content")
        if event.kind == "tool_result":
            # Keep the explicit journal reference separate from message data.
            reference = record.data.get("tool_call_event_id")
            event.source_tool_call_event_id = reference if isinstance(reference, str) else None
            if event.tool_call_id is None:
                self.issue(record, "missing_tool_call_id")
            try:
                payload = json.loads(event.content)
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict) and payload.get("output_compacted"):
                self.issue(record, "original_tool_output_missing")
        calls = message.get("tool_calls", [])
        if calls is None:
            calls = []
        if not isinstance(calls, list):
            self.issue(record, "invalid_tool_calls")
            return
        for index, call in enumerate(calls):
            if not isinstance(call, dict):
                self.issue(record, "invalid_tool_call")
                continue
            function = call.get("function")
            function = function if isinstance(function, dict) else {}
            name = function.get("name")
            if not isinstance(name, str) or not name:
                self.issue(record, "missing_tool_name")
                name = None
            identifier = call.get("id")
            identifier = identifier if isinstance(identifier, str) and identifier else None
            tool = record.event(
                "tool_call", "assistant", function.get("arguments"), f"{pointer}/tool_calls/{index}",
                step=event.step, tool_name=name, tool_call_id=identifier,
                provenance=provenance, data=deepcopy(call))
            self.add(tool)
            self.calls.append(tool)
            if identifier is None:
                self.issue(record, "missing_tool_call_id")

    def tool_record(self, record: _Record) -> None:
        data = record.data
        identifier = data.get("tool_call_id")
        if not isinstance(identifier, str) or not identifier:
            self.issue(record, "missing_tool_call_id")
            identifier = None
        candidates = [call for call in self.calls if identifier is not None and call.tool_call_id == identifier
                      and call.event_id not in self.call_records]
        if candidates and isinstance(data.get("tool"), dict):
            matches = [call for call in candidates if call.data == data["tool"]]
            if not matches:
                self.issue(record, "tool_call_record_mismatch")
                self.add(record.event("tool_call_record", data=deepcopy(data), tool_call_id=identifier))
                return
            candidates = matches
        if len(candidates) > 1:
            self.issue(record, "ambiguous_tool_call_record")
            self.add(record.event("tool_call_record", data=deepcopy(data), tool_call_id=identifier))
            if isinstance(data.get("id"), str):
                self.explicit_calls.setdefault(data["id"], []).extend(candidates)
            return
        if candidates:
            call = candidates[0]
            event = record.event("tool_call_record", data=deepcopy(data), call_event_id=call.event_id,
                                 tool_call_id=identifier, tool_name=call.tool_name, step=call.step)
        else:
            tool, action = data.get("tool"), data.get("action")
            function = tool.get("function") if isinstance(tool, dict) else None
            function = function if isinstance(function, dict) else {}
            action = action if isinstance(action, dict) else {}
            name = function.get("name") or action.get("name")
            arguments = function.get("arguments")
            if arguments is None:
                arguments = {key: value for key, value in action.items() if key != "name"}
            call = record.event("tool_call", "assistant", arguments, tool_call_id=identifier,
                                tool_name=name, data=deepcopy(data))
            event = call
            self.calls.append(call)
        self.add(event)
        self.call_records.add(call.event_id)
        if isinstance(data.get("id"), str):
            self.explicit_calls.setdefault(data["id"], []).append(call)

    def link_tools(self) -> None:
        if self.current is None:
            return
        used = set()
        for event in self.current.events:
            if event.kind != "tool_result":
                continue
            reference = event.source_tool_call_event_id
            candidates = (self.explicit_calls.get(reference, []) if isinstance(reference, str) and reference
                          else [call for call in self.calls if event.tool_call_id is not None
                                and call.tool_call_id == event.tool_call_id])
            if len(candidates) == 1 and (event.tool_call_id is None or
                                         candidates[0].tool_call_id == event.tool_call_id):
                call = candidates[0]
                if event.tool_name is not None and event.tool_name != call.tool_name:
                    self.current.issues.append(RolloutIssue("tool_name_mismatch", event.source_line, event.source_event_id))
                event.call_event_id, event.tool_name, event.step = call.event_id, call.tool_name, call.step
                used.add(call.event_id)
            else:
                code = "ambiguous_tool_call" if len(candidates) > 1 else "missing_tool_call"
                self.current.issues.append(RolloutIssue(code, event.source_line, event.source_event_id))
        for call in self.calls:
            if call.event_id not in used:
                self.current.issues.append(RolloutIssue("missing_tool_result", call.source_line, call.source_event_id))

    def batch(self, records: list[_Record]) -> None:
        # save() writes a checkpoint's records before its state. Use that state
        # only as a fallback when an explicit task message was not recorded.
        state = records[-1].data if records[-1].data.get("type") == "state" else {}
        recorded_task = state.get("current_task")
        recorded_task = recorded_task if isinstance(recorded_task, str) else None
        transformed = False
        prepared = []
        has_task_message = False
        for record in records:
            data = record.data
            kind = data.get("type")
            kind = kind if isinstance(kind, str) else None
            messages = []
            if kind == "message":
                messages = [(data.get("message"), "/message", "message")]
                self.context.append(deepcopy(data.get("message")))
            elif kind == "context_update":
                snapshot = data.get("messages")
                if not isinstance(snapshot, list):
                    record.issues.append(record.issue("invalid_context_update"))
                else:
                    prefix = self.context
                    if not all(_same_message(old, new) for old, new in zip(prefix, snapshot)):
                        # New-task memory refresh removes the previous index.
                        # Only discard these known app messages, and still
                        # demand an exact non-memory prefix before accepting
                        # a snapshot suffix as newly recorded evidence.
                        prefix = [message for message in self.context
                                  if not isinstance(message, dict) or not is_memory_context(message)]
                    if not transformed and prefix and len(snapshot) >= len(prefix) and all(
                            _same_message(old, new) for old, new in zip(prefix, snapshot)):
                        messages = [(message, f"/messages/{index}", "snapshot_append")
                                    for index, message in enumerate(snapshot) if index >= len(prefix)]
                    elif not transformed or not self.context:
                        record.issues.append(record.issue("original_messages_missing"))
                    self.context = deepcopy(snapshot)
            if kind in {"compaction", "microcompaction", "tool_output_limit"}:
                transformed = True
                if not self.context:
                    record.issues.append(record.issue("original_messages_missing"))
            has_task_message |= self.infer_tasks and any(isinstance(message, dict) and _task(message) is not None
                                    for message, _, _ in messages)
            prepared.append((record, messages))
        if self.current is None:
            self.start(records[0], None if has_task_message else recorded_task)
            if not has_task_message:
                self.issue(records[0], "missing_task_message")
        elif self.infer_tasks and not has_task_message and recorded_task is not None and recorded_task != self.current.task:
            self.start(records[0], recorded_task)
            self.issue(records[0], "missing_task_message")
        for record, messages in prepared:
            data = record.data
            kind = data.get("type")
            if not isinstance(kind, str):
                kind = "unknown"
                record.issues.append(record.issue("missing_event_type"))
            # A refresh snapshot belongs to the new task, including its marker.
            if (self.infer_tasks and kind == "context_update" and messages and isinstance(messages[0][0], dict)
                    and _task(messages[0][0]) is not None):
                self.start(record, _task(messages[0][0]), messages[0][1])
                first, pointer, provenance = messages.pop(0)
                self.add(record.event(kind, data=deepcopy(data)))
                self.message(record, first, pointer, provenance, task_boundary=False)
            elif kind != "message" and kind != "tool_call":
                self.add(record.event(kind, data=deepcopy(data), step=_step(
                    (data.get("record") or {}).get("step") if isinstance(data.get("record"), dict)
                    else data.get("step"))))
            if kind == "model_call" and isinstance(data.get("record"), dict) and isinstance(data.get("id"), str):
                self.model_steps[data["id"]] = _step(data["record"].get("step"))
            if kind == "tool_call":
                self.tool_record(record)
            for message, pointer, provenance in messages:
                self.message(record, message, pointer, provenance)
            assert self.current is not None
            self.current.issues.extend(record.issues)
            if kind == "state":
                if self.infer_tasks and isinstance(data.get("current_task"), str) and self.current.task != data["current_task"]:
                    self.issue(record, "task_state_mismatch")
                status = data.get("status")
                if isinstance(status, str):
                    self.current.status = status
                else:
                    self.issue(record, "missing_task_status")
                self.current.final_summary = data.get("summary") if isinstance(data.get("summary"), str) else None
                self.current.error = data.get("error") if isinstance(data.get("error"), str) else None
                reason = data.get("completion_reason")
                self.current.completion_reason = reason if isinstance(reason, str) else None
        if not state:
            # A torn continuation must not inherit an earlier terminal outcome.
            self.current.status = "unknown"
            self.current.final_summary = None
            self.current.error = None
            self.current.completion_reason = None


def build_rollouts(path: str | Path) -> list[MemoryRollout]:
    """Return one rollout per task, including unfinished or evidence-poor tasks.

    Empty logs return []. Invalid JSON/non-object records and mixed sessions raise
    RolloutFormatError; missing fields and unresolved links remain in ``issues``.
    Events include metadata with empty ``content`` and their original ``data``.
    Steps are assigned only through recorded model/call links, otherwise None.
    Source lines are one-based and pointers are JSON pointers within that line.
    Legacy single-object session snapshots are not execution journals.
    """
    records = _read_records(Path(path))
    if not records:
        return []
    builder = _Builder(records[0].session_id)
    batch = []
    for record in records:
        batch.append(record)
        if record.data.get("type") == "state":
            builder.batch(batch)
            batch = []
    if batch:
        builder.batch(batch)
    builder.link_tools()
    if builder.current is not None and builder.current.status not in {"submitted", "error", "interrupted"}:
        builder.current.issues.append(records[-1].issue("missing_final_state"))
    return builder.rollouts
