"""Materialize task-scoped evidence in journal order for sequential reading."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from repopilot.memory.extraction_agent.journal import Journal, resolve_evidence
from repopilot.memory.extraction_agent.models import EvidenceRef, TaskBoundary, TrajectoryError
from repopilot.memory.extraction_agent.retrieval import TrajectoryTools
from repopilot.memory.extraction_agent.user_sources import UserSources
from repopilot.memory.loading import is_memory_context


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def payload(text):
    try:
        value = json.loads(text) if isinstance(text, str) else text
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class Event:
    event_id: str
    evidence_id: str
    kind: str
    role: str
    text: str
    source: EvidenceRef
    complete: bool = True
    preference_eligible: bool = False
    tool_call_id: str | None = None
    tool_name: str | None = None
    call_evidence_id: str | None = None
    archive: dict | None = None

    def page(self, start, end, refs):
        page = {"ref": refs[self.evidence_id], "kind": self.kind, "role": self.role,
                "line": self.source.line, "start": start, "end": end, "total_chars": len(self.text),
                "text": self.text[start:end]}
        if self.tool_name is not None:
            page["tool_name"] = self.tool_name
        if self.call_evidence_id is not None:
            page["call_ref"] = refs[self.call_evidence_id]
        if self.role == "user":
            page["preference_eligible"] = self.preference_eligible
        if not self.complete:
            page["source_incomplete"] = True
        return page

    def evidence(self):
        return {"event_id": self.evidence_id, "kind": self.kind, "role": self.role,
                "content": self.text, "tool_call_id": self.tool_call_id, "tool_name": self.tool_name,
                "call_event_id": self.call_evidence_id}


@dataclass(frozen=True)
class Trajectory:
    boundary: TaskBoundary
    events: tuple[Event, ...]
    issues: list[dict]
    archives: list[dict]

    def describe(self):
        return {
            **asdict(self.boundary), "events": len(self.events),
            "event_counts": dict(Counter(event.kind for event in self.events)),
            "original_chars": sum(len(event.text) for event in self.events),
            "original_bytes": sum(len(event.text.encode("utf-8")) for event in self.events),
            "source_complete": not any(issue["source_gap"] for issue in self.issues),
            "issues": self.issues, "archives": self.archives,
        }


class Archives:
    """Only open files written in this project's RepoPilot tool-results layout."""

    def __init__(self, journal):
        self.root = journal.path.parent.parent / "tool-results"
        self.checked = {}
        self.notes = []

    def read(self, value):
        if not isinstance(value, str):
            return None, "missing_archive_path"
        if value in self.checked:
            return self.checked[value]
        path = Path(value)
        try:
            folder, filename = path.relative_to(self.root).parts
            if (not re.fullmatch(r"[A-Za-z0-9_-]+", folder)
                    or not re.fullmatch(r"[0-9a-f]{32}\.json", filename)
                    or self.root.is_symlink() or path.parent.is_symlink()
                    or path.is_symlink() or not path.is_file()):
                raise ValueError
            text = path.read_bytes().decode("utf-8")
            fields = payload(text)
            if not text or fields.get("output_compacted") or fields.get("output_truncated"):
                raise ValueError
            result = (text, None)
        except (OSError, ValueError):
            result = (None, "archive_unavailable_or_invalid")
        self.checked[value] = result
        return result

    def recover(self, fields, reference, expected_lengths):
        path = fields.get("output_file")
        text, error = self.read(path)
        if error or (expected_lengths and len(text) != max(expected_lengths)):
            raise TrajectoryError(f"Cannot recover original tool output at line {reference.line}: "
                                  f"{error or 'archive_length_mismatch'}")
        proof = {"path": path, "sha256": digest(text), "chars": len(text)}
        self.notes.append({"line": reference.line, "status": "recovered", **proof})
        return text, proof

    def audit(self, declarations, results):
        candidates = defaultdict(list)
        for event in results:
            candidates[event.tool_call_id].append(event)
        for path, change in declarations.items():
            text, error = self.read(path)
            matches = candidates[change.get("tool_call_id")]
            if error:
                status = error
            elif any(event.text == text for event in matches):
                status = "matches_original"
            elif len(matches) == 1 and matches[0].complete:
                status = "archive_differs_from_original"
            else:
                status = "readable_unconfirmed"
            self.notes.append({"path": path, "line": change["line"], "status": status,
                               **({"sha256": digest(text), "chars": len(text)} if text is not None else {})})


def _archive_declarations(records, result_ids):
    declarations = {}
    lengths = defaultdict(list)
    for record in records:
        data = record.data
        kind = data.get("type")
        changes = ([data] if kind == "tool_output_limit" else
                   data.get("changes", []) if kind == "microcompaction" else [])
        for change in changes if isinstance(changes, list) else []:
            if not isinstance(change, dict):
                continue
            path = change.get("output_file")
            if isinstance(path, str):
                declarations[path] = {**change, "line": record.line}
                if type(change.get("original_chars")) is int:
                    lengths[path].append(change["original_chars"])
        if kind == "context_update" and isinstance(data.get("messages"), list):
            for message in data["messages"]:
                if (isinstance(message, dict) and message.get("role") == "tool"
                        and message.get("tool_call_id") in result_ids):
                    fields = payload(message.get("content"))
                    path = fields.get("output_file")
                    if fields.get("output_compacted") and isinstance(path, str):
                        declarations.setdefault(path, {"line": record.line, "tool_call_id": message["tool_call_id"]})
    return declarations, lengths


def prepare(session, task, *, trusted_user_event_ids=()):
    journal = Journal(Path(session).expanduser())
    boundary = journal.boundary(task)
    rollout = journal.rollout(boundary)
    # Reuse the scoped index, citation IDs and user provenance, with no model-facing tools.
    indexed = TrajectoryTools.from_journal(journal, boundary)
    users = UserSources(journal, indexed, boundary, trusted_user_event_ids)
    calls = {(item.input_ref.line, item.input_ref.pointer): item
             for item in indexed._events if item.input_ref}
    results = {(ref.line, ref.pointer): item for item in indexed._events for ref in item.output_refs}
    user_index = {(item.evidence_ref.line, item.evidence_ref.pointer): item for item in indexed._users}
    selected = [record for record in journal.records if boundary.start_line <= record.line <= boundary.end_line]
    declarations, lengths = _archive_declarations(
        selected, {event.tool_call_id for event in rollout.events if event.kind == "tool_result"})
    archives = Archives(journal)
    events, issues = [], []
    call_ids = {}
    restored_lines = set()

    def issue(code, line, *, source_gap=True):
        value = {"code": code, "line": line, "source_gap": source_gap}
        if value not in issues:
            issues.append(value)

    def add(line, pointer, kind, role, event_id=None, *, tool=None, linked=None, complete=True):
        reference = journal.reference(line, pointer)
        value = resolve_evidence(journal.path, reference, boundary=boundary)
        evidence_id = indexed._evidence(reference)["evidence_id"]
        text = value if isinstance(value, str) else encode(value)
        proof = None
        if kind == "tool_result":
            fields = payload(value)
            if fields.get("output_compacted"):
                text, proof = archives.recover(fields, reference, lengths.get(fields.get("output_file")))
                evidence_id = "evidence:" + digest(encode([evidence_id, proof["sha256"]]))
                restored_lines.add(line)
            elif fields.get("output_truncated"):
                issue("tool_output_truncated_by_source", line)
                complete = False
        events.append(Event(
            event_id or "event:" + digest(evidence_id), evidence_id, kind, role, text, reference, complete,
            users.sources.get(event_id, {}).get("preference_eligible", False),
            tool.tool_call_id if tool else None, tool.tool_name if tool else None, linked, proof))
        return evidence_id

    for source in rollout.events:
        line, pointer = source.source_line, source.source_pointer
        if source.kind == "message" and source.role in {"user", "assistant"}:
            if is_memory_context(source.data) or (source.role == "user"
                    and source.content.startswith("Project directory: ")
                    and "\nThe following is a summary of earlier conversation, not a new request. "
                        "Use it as context for the next request or unfinished task:\n" in source.content):
                continue
            if "content" not in source.data:
                continue
            pointer += "/content"
            item = user_index.get((line, pointer))
            add(line, pointer, "message", source.role, item.event_id if item else None)
        elif source.kind == "tool_call":
            if pointer:
                pointer += "/function/arguments"
            elif isinstance(source.data.get("tool"), dict):
                pointer = "/tool/function/arguments"
            else:
                pointer = "/action"
            item = calls.get((line, pointer))
            if item is None:
                issue("missing_tool_input", line)
                continue
            complete = item.input_complete and item.status != "ambiguous_result"
            call_ids[source.event_id] = add(line, pointer, "tool_call", "assistant", item.event_id,
                                            tool=item, complete=complete)
            if not item.input_complete:
                issue("original_tool_input_missing", line)
        elif source.kind == "tool_result":
            pointer += "/content"
            item = results.get((line, pointer))
            if item is None:
                issue("missing_tool_output", line)
                continue
            linked = call_ids.get(source.call_event_id)
            add(line, pointer, "tool_result", "tool", item.event_id, tool=item, linked=linked,
                complete=linked is not None and item.status != "ambiguous_result")
    original_gaps = {"original_messages_missing", "invalid_message", "missing_message_content",
                     "invalid_context_update", "invalid_tool_calls", "invalid_tool_call",
                     "missing_tool_result", "original_tool_output_missing"}
    for item in rollout.issues:
        if item.code == "original_tool_output_missing" and item.source_line in restored_lines:
            continue
        issue(item.code, item.source_line, source_gap=item.code in original_gaps)

    states = [record for record in selected if record.data.get("type") == "state"]
    if not states or states[-1].data.get("status") in (None, "running"):
        issue("task_has_no_terminal_checkpoint", boundary.end_line)
    else:
        final = states[-1].data
        if isinstance(final.get("summary"), str) and final["summary"]:
            # Repeated final checkpoints share one report. Use its first occurrence
            # in the terminal suffix so later bookkeeping does not shift its order.
            report = states[-1]
            for record in reversed(states[:-1]):
                if (record.data.get("summary"), record.data.get("status")) != (final["summary"], final.get("status")):
                    break
                report = record
            add(report.line, "/summary", "task_report", "assistant")
    archives.audit(declarations, [event for event in events if event.kind == "tool_result"])
    for note in archives.notes:
        if note["status"] not in {"matches_original", "recovered"}:
            issue(note["status"], note["line"], source_gap=False)
    events.sort(key=lambda event: event.source.line)  # Stable within a physical line.
    if not events:
        raise TrajectoryError("No effective trajectory events in the selected task")
    return Trajectory(boundary, tuple(events), issues, archives.notes)
