"""Compatibility adapter around the existing rollout reader and tool linker.

Only this module uses rollout internals. Task detection is explicitly disabled;
context suffix recovery, provenance, model links and tool links reuse that parser.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from repopilot.memory.rollout import RolloutIssue, _Builder, _read_records

from .models import EvidenceRef, TaskBoundary, TrajectoryError


def pointer_value(value, pointer: str):
    if pointer and not pointer.startswith("/"):
        raise TrajectoryError("Invalid evidence JSON pointer")
    try:
        for part in pointer.split("/")[1:]:
            for index, char in enumerate(part):
                if char == "~" and part[index + 1:index + 2] not in ("0", "1"):
                    raise TrajectoryError("Invalid evidence JSON pointer escape")
            key = part.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not key.isascii() or not key.isdecimal() or (len(key) > 1 and key.startswith("0")):
                    raise TrajectoryError("Invalid evidence array index")
                value = value[int(key)]
            else:
                value = value[key]
    except (KeyError, IndexError, TypeError, ValueError):
        raise TrajectoryError("Evidence JSON pointer does not exist") from None
    return value


def resolve_evidence(source: str | Path, reference: EvidenceRef, *, boundary: TaskBoundary | None = None):
    """Read one original value, checking its exact bytes and source event ID.

    No output archive, shell command, or path embedded in tool content is opened.
    """
    if boundary is not None and not boundary.start_line <= reference.line <= boundary.end_line:
        raise TrajectoryError("Evidence is outside the bound task")
    with Path(source).open("rb") as stream:
        stream.seek(reference.byte_offset)
        raw = stream.read(reference.byte_length)
    if hashlib.sha256(raw).hexdigest() != reference.sha256:
        raise TrajectoryError("Evidence bytes changed or are unavailable")
    try:
        record = json.loads(raw)
    except (ValueError, UnicodeError):
        raise TrajectoryError("Invalid evidence record") from None
    identifier = record.get("id") if isinstance(record, dict) else None
    identifier = identifier if isinstance(identifier, str) else None
    if not isinstance(record, dict) or identifier != reference.event_id:
        raise TrajectoryError("Evidence event identity mismatch")
    if boundary is not None and (record.get("session_id", boundary.session_id) != boundary.session_id
                                 or record.get("task_id", boundary.task_id) != boundary.task_id):
        raise TrajectoryError("Evidence session/task identity mismatch")
    return pointer_value(record, reference.pointer)


class Journal:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.records = _read_records(self.path)
        if not self.records:
            raise TrajectoryError("Session journal is empty")
        self.session_id = self.records[0].session_id
        self.by_line = {record.line: record for record in self.records}
        self.locations = {}
        # Preserve physical lines, CRLF and UTF-8 byte positions; verify the
        # second pass sees the same journal snapshot as the shared parser.
        with self.path.open("rb") as stream:
            offset = 0
            for line, raw in enumerate(stream, 1):
                if line in self.by_line:
                    try:
                        same = json.loads(raw) == self.by_line[line].data
                    except (ValueError, UnicodeError):
                        same = False
                    if not same:
                        raise TrajectoryError("Session journal changed while reading")
                    self.locations[line] = (offset, len(raw), hashlib.sha256(raw).hexdigest())
                elif raw.strip():
                    raise TrajectoryError("Session journal changed while reading")
                offset += len(raw)
            self.line_count = line if offset else 0
        if self.locations.keys() != self.by_line.keys():
            raise TrajectoryError("Session journal changed while reading")

    def tasks(self) -> list[TaskBoundary]:
        starts = [record for record in self.records if record.data.get("type") == "task_start"]
        tasks = []
        seen = set()
        for index, record in enumerate(starts):
            identifier = record.data.get("task_id")
            if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
                raise TrajectoryError("Invalid or duplicate structured task_start ID")
            seen.add(identifier)
            end = starts[index + 1].line - 1 if index + 1 < len(starts) else self.line_count
            tasks.append(TaskBoundary(self.session_id, identifier, record.line, end))
        return tasks

    def boundary(self, task: str | TaskBoundary) -> TaskBoundary:
        tasks = self.tasks()
        if isinstance(task, str):
            matches = [boundary for boundary in tasks if boundary.task_id == task]
            if not matches:
                raise TrajectoryError("No structured boundary for task ID; provide an explicit TaskBoundary for legacy logs")
            task = matches[0]
        if not isinstance(task, TaskBoundary):
            raise TrajectoryError("Expected a task ID or TaskBoundary")
        if task.session_id != self.session_id or task.end_line > self.line_count:
            raise TrajectoryError("Task boundary does not match this session journal")
        selected = [record for record in self.records if task.start_line <= record.line <= task.end_line]
        if not selected:
            raise TrajectoryError("Task boundary contains no records")
        for record in selected:
            tag = record.data.get("task_id")
            if tag is not None and tag != task.task_id:
                raise TrajectoryError("Task boundary contains a conflicting task ID")
            if record.data.get("type") == "task_start" and record.line != task.start_line:
                raise TrajectoryError("Task boundary crosses a task_start")
        # An explicit legacy interval must not contradict a preceding marker.
        preceding = [boundary for boundary in tasks if boundary.start_line <= task.start_line]
        if preceding and preceding[-1].task_id != task.task_id:
            raise TrajectoryError("Task boundary conflicts with the active structured task")
        return task

    def reference(self, line: int, pointer: str) -> EvidenceRef:
        record = self.by_line[line]
        pointer_value(record.data, pointer)
        identifier = record.data.get("id")
        identifier = identifier if isinstance(identifier, str) else None
        return EvidenceRef(line, identifier, pointer, *self.locations[line])

    def rollout(self, boundary: TaskBoundary):
        selected = [record for record in self.records if boundary.start_line <= record.line <= boundary.end_line]
        builder = _Builder(self.session_id, infer_tasks=False)
        # Earlier context only establishes the exact snapshot prefix. Earlier
        # calls/model steps never enter the selected task's pairing namespace.
        for record in self.records:
            if record.line >= boundary.start_line:
                break
            if record.data.get("type") == "message":
                builder.context.append(record.data.get("message"))
            elif record.data.get("type") == "context_update" and isinstance(record.data.get("messages"), list):
                builder.context = record.data["messages"].copy()
        builder.start(selected[0], None)
        batch = []
        for record in selected:
            batch.append(record)
            if record.data.get("type") == "state":
                builder.batch(batch)
                batch = []
        if batch:
            builder.batch(batch)
        builder.link_tools()
        # The shared parser maps model IDs to steps for normal journals. In an
        # anomalous journal an ID may identify multiple records: keep the Step
        # unknown instead of accepting whichever mapping happened to win.
        model_ids = Counter(record.data.get("id") for record in selected
                            if record.data.get("type") == "model_call" and isinstance(record.data.get("id"), str))
        bad_steps = set()
        for event in builder.current.events:
            reference = self.by_line[event.source_line].data.get("model_call_event_id")
            if isinstance(reference, str) and model_ids[reference] > 1:
                event.step = None
                if event.kind == "tool_call":
                    bad_steps.add(event.event_id)
                diagnostic = RolloutIssue("ambiguous_model_call", event.source_line, event.source_event_id)
                if diagnostic not in builder.current.issues:
                    builder.current.issues.append(diagnostic)
        for event in builder.current.events:
            if event.call_event_id in bad_steps:
                event.step = None
        builder.current.task_id = boundary.task_id
        return builder.current
