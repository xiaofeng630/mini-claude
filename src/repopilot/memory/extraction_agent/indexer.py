"""Deterministic, task-isolated metadata indexes with exact source references."""

import hashlib
import json
from pathlib import Path

from repopilot.memory.rollout import RolloutIssue

from .journal import Journal, pointer_value
from .models import TaskBoundary, TextEvent, ToolEvent, TrajectoryIndex, TrajectoryError
from .operations import MAX_PROGRESS, brief, command_summary, operation


def _object(value) -> dict | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def _status(payload: dict | None) -> tuple[str, int | None]:
    if payload is None:
        return "unknown", None
    code = payload.get("returncode")
    code = code if type(code) is int else None
    if code == 130:
        return "interrupted", code
    if payload.get("is_error") is True or payload.get("isError") is True or payload.get("status") == "error":
        return "failed", code
    if code is not None:
        return ("succeeded" if code == 0 else "failed"), code
    if payload.get("status") in ("finished", "loaded", "already_loaded"):
        return "succeeded", None
    if payload.get("is_error") is False or payload.get("isError") is False:
        return "succeeded", None
    return "unknown", None


class TrajectoryIndexer:
    """No model calls, shell execution, evidence archives, or Store writes.

    ``task`` is a structured task_start ID, or an authoritative TaskBoundary
    supplied by the caller. Task descriptions and Step numbers are not selectors.
    One event represents a call plus all its results; unmatched results remain
    separate events. Event order follows physical call/orphan-result positions.
    """

    def list_tasks(self, session_jsonl: str | Path) -> list[TaskBoundary]:
        return Journal(session_jsonl).tasks()

    def build(self, session_jsonl: str | Path, task: str | TaskBoundary) -> TrajectoryIndex:
        return self.build_from_journal(Journal(session_jsonl), task)

    def build_from_journal(self, journal: Journal, task: str | TaskBoundary) -> TrajectoryIndex:
        """Reuse an already validated journal snapshot, without reading it twice."""
        boundary = journal.boundary(task)
        rollout = journal.rollout(boundary)
        issues = list(rollout.issues)
        events = []
        calls = {}
        result_counts = {}
        source_order = {event.event_id: index for index, event in enumerate(rollout.events)}
        event_order = {}

        def issue(event, code):
            item = RolloutIssue(code, event.source_line, event.source_event_id)
            if item not in issues:
                issues.append(item)

        def identity(event, prefix="tool"):
            framed = json.dumps([boundary.session_id, boundary.task_id, event.event_id], ensure_ascii=False)
            return prefix + ":" + hashlib.sha256(framed.encode("utf-8")).hexdigest()

        for source in rollout.events:
            if source.kind != "tool_call":
                continue
            record = journal.by_line[source.source_line].data
            complete = True
            if source.source_pointer:
                pointer = source.source_pointer + "/function/arguments"
            elif isinstance(record.get("tool"), dict) and isinstance(record["tool"].get("function"), dict):
                pointer = "/tool/function/arguments"
            else:
                pointer, complete = "/action", False
            try:
                input_ref = journal.reference(source.source_line, pointer)
                arguments = _object(pointer_value(record, pointer))
            except TrajectoryError:
                input_ref, arguments, complete = None, None, False
                issue(source, "missing_tool_input")
            if arguments is None:
                arguments = {}
                issue(source, "invalid_tool_arguments")
            if not complete:
                issue(source, "original_tool_input_missing")
            progress = arguments.get("progress")
            progress = progress if isinstance(progress, str) else None
            command = arguments.get("command")
            command = command if isinstance(command, str) else None
            name = source.tool_name if isinstance(source.tool_name, str) else None
            # Tool names are identifiers, never a place to retain source/output.
            if name is not None and len(name) > 128:
                name = None
                issue(source, "invalid_tool_name")
            kind, paths = operation(name, arguments)
            event = ToolEvent(
                event_id=identity(source), step=source.step, tool_name=name,
                tool_call_id=source.tool_call_id, source_line=source.source_line,
                progress=brief(progress, MAX_PROGRESS) if progress is not None else None,
                progress_truncated=progress is not None and len(progress) > MAX_PROGRESS,
                command_summary=command_summary(command) if command is not None else None,
                command_chars=len(command) if command is not None else None,
                operation=kind, target_files=paths, input_ref=input_ref, input_complete=complete)
            events.append(event)
            calls[source.event_id] = event
            event_order[event.event_id] = source_order[source.event_id]

        for source in rollout.events:
            if source.kind != "tool_result":
                continue
            pointer = source.source_pointer + "/content"
            try:
                reference = journal.reference(source.source_line, pointer)
            except TrajectoryError:
                reference = None
                issue(source, "missing_tool_output")
            event = calls.get(source.call_event_id)
            if event is not None and event_order[event.event_id] >= source_order[source.event_id]:
                issue(source, "result_before_call")
                event = None
            if event is None:
                event = ToolEvent(identity(source), None, source.tool_name, source.tool_call_id,
                                  source.source_line, kind="orphan_result", status="unknown",
                                  input_complete=False)
                events.append(event)
                event_order[event.event_id] = source_order[source.event_id]
                issue(source, "orphan_tool_result")
            if reference is not None:
                event.output_refs.append(reference)
            result_counts[event.event_id] = result_counts.get(event.event_id, 0) + 1
            payload = _object(source.content)
            status, code = _status(payload)
            complete = reference is not None and not (payload and payload.get("output_compacted"))
            event.output_complete = bool(complete) if event.output_complete is None else event.output_complete and bool(complete)
            event.status, event.returncode = status, code
            if not complete:
                issue(source, "original_tool_output_missing")
            if result_counts[event.event_id] > 1:
                event.status, event.returncode = "ambiguous_result", None
                issue(source, "duplicate_tool_result")

        # Keep call order; do not sort by timestamps, Step, or result arrival.
        # Python's stable sort preserves tool_calls array order on the same line.
        events.sort(key=lambda event: event_order[event.event_id])
        for source in rollout.events:
            if source.kind == "tool_call" and calls[source.event_id].status == "missing_result":
                issue(source, "missing_tool_result")
        # Duplicate source IDs are represented by line-specific references; the
        # parser refuses ambiguous ID-only pairing instead of choosing a result.
        users, errors = [], []
        for source in rollout.events:
            if source.kind == "message" and source.role == "user":
                try:
                    reference = journal.reference(source.source_line, source.source_pointer + "/content")
                except TrajectoryError:
                    continue  # Already diagnosed by the shared parser.
                users.append(TextEvent(identity(source, "user"), "user_message", source.source_line,
                                       len(source.content), reference))
            elif source.kind == "state":
                value = journal.by_line[source.source_line].data.get("error")
                if isinstance(value, str) and value:
                    reference = journal.reference(source.source_line, "/error")
                    errors.append(TextEvent(identity(source, "error"), "task_error", source.source_line,
                                            len(value), reference))
        return TrajectoryIndex(str(journal.path), boundary, events, issues,
                               user_messages=users, task_errors=errors)
