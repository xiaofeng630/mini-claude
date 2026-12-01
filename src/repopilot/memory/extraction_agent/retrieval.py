"""Task-bound, read-only retrieval tools. No LLM or Coding Agent registration."""

import base64
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from repopilot.memory.loading import is_memory_context

from .indexer import TrajectoryIndexer
from .journal import Journal, pointer_value, resolve_evidence
from .models import EvidenceRef, TaskBoundary, TrajectoryError


MAX_PAGE_SIZE = 20
MAX_READ_BYTES = 8192
MAX_RESPONSE_BYTES = 32768  # Compact ensure_ascii=False JSON, including metadata.
MAX_QUERY_BYTES = 128
MAX_SNIPPET_BYTES = 320
MAX_SCAN_DOCUMENTS = 256
MAX_SCAN_EVENTS = 200
SEARCH_FIELDS = ("progress", "command", "target_file", "error", "output")


def encode_response(value: dict) -> str:
    """The serialization used for the hard response limit and offline CLI."""
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > MAX_RESPONSE_BYTES:
        raise TrajectoryError("Response exceeds the hard byte limit")
    return encoded


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise TrajectoryError(f"Invalid {name}")


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _prefix(text: str, budget: int) -> str:
    return text[:budget].encode("utf-8")[:budget].decode("utf-8", errors="ignore")


def _decoded(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return value
    return value


@dataclass
class _Document:
    field: str
    text: str
    reference: EvidenceRef
    part: str
    value_pointer: str = ""
    output_index: int = 0
    is_error: bool = False
    projection: bool = False


class TrajectoryTools:
    """Bind once to a validated Session/Task snapshot, then retrieve bounded data.

    Public methods return JSON dictionaries. Only registered event IDs can be
    read; callers cannot supply EvidenceRefs, source paths or task boundaries to
    individual tool calls. Recreate the instance to see appended events.
    """

    def __init__(self, session_jsonl: str | Path, task: str | TaskBoundary):
        self._bind(Journal(session_jsonl), task)

    @classmethod
    def from_journal(cls, journal: Journal, task: str | TaskBoundary):
        """Bind to the same validated snapshot as an offline investigation."""
        instance = cls.__new__(cls)
        instance._bind(journal, task)
        return instance

    def _bind(self, journal, task):
        index = TrajectoryIndexer().build_from_journal(journal, task)
        self._statistics = index.statistics()
        self._path, self._boundary = index.source_path, index.boundary
        self._events, self._users, self._errors = index.events, index.user_messages, index.task_errors
        self._tools_by_id = {event.event_id: event for event in self._events}
        self._texts_by_id = {event.event_id: event for event in [*self._users, *self._errors]}
        self._registered = set()
        for event in self._events:
            self._registered.update(event.output_refs)
            if event.input_ref:
                self._registered.add(event.input_ref)
        self._registered.update(event.evidence_ref for event in self._texts_by_id.values())
        for reference in self._registered:
            if not self._boundary.start_line <= reference.line <= self._boundary.end_line:
                raise TrajectoryError("Index contains evidence outside the bound task")
        framed = [asdict(self._boundary), [asdict(ref) for ref in sorted(
            self._registered, key=lambda ref: (ref.line, ref.pointer, ref.byte_offset))]]
        self._snapshot = hashlib.sha256(json.dumps(framed, sort_keys=True).encode()).hexdigest()
        self._searchable = sorted([*self._events, *self._errors], key=lambda event: event.source_line)
        # The Journal/rollout's long bodies are intentionally not kept by tools.

    def overview(self):
        """Small task metadata for an investigator, without tool bodies or steps."""
        return self._finish({**self._scope(), **{key: value for key, value in self._statistics.items()
                                               if key != "steps"}})

    def _scope(self):
        return {"session_id": self._boundary.session_id, "task_id": self._boundary.task_id,
                "snapshot_id": self._snapshot}

    def _finish(self, result):
        encode_response(result)
        return result

    def _load(self, reference):
        if reference not in self._registered:
            raise TrajectoryError("Evidence is not registered in this session/task")
        return resolve_evidence(self._path, reference, boundary=self._boundary)

    def _evidence(self, reference, value_pointer=""):
        framed = [self._boundary.session_id, self._boundary.task_id, asdict(reference), value_pointer]
        identifier = "evidence:" + hashlib.sha256(json.dumps(framed, sort_keys=True).encode()).hexdigest()
        return {"evidence_id": identifier, "source_ref": asdict(reference), "value_pointer": value_pointer}

    def _page(self, source, offset, limit, render):
        _integer(offset, "offset", maximum=len(source))
        _integer(limit, "limit", 1, MAX_PAGE_SIZE)
        result = {**self._scope(), "items": [], "total": len(source), "next_offset": None}
        position = offset
        while position < len(source) and len(result["items"]) < limit:
            item = render(source[position])
            candidate = {**result, "items": [*result["items"], item], "next_offset": position + 1}
            try:
                encode_response(candidate)
            except TrajectoryError:
                if not result["items"]:
                    raise
                break
            result["items"].append(item)
            position += 1
        result["next_offset"] = position if position < len(source) else None
        return self._finish(result)

    def list_events(self, *, offset=0, limit=10) -> dict:
        """Page through lightweight tool metadata; never return complete bodies."""
        def render(event):
            return {"event_id": event.event_id, "kind": event.kind, "step": event.step,
                    "tool_name": event.tool_name, "status": event.status, "returncode": event.returncode,
                    "progress": event.progress, "progress_truncated": event.progress_truncated,
                    "command_summary": event.command_summary, "operation": event.operation,
                    "target_files": event.target_files,
                    "input_evidence_id": self._evidence(event.input_ref)["evidence_id"] if event.input_ref else None,
                    "input_complete": event.input_complete, "output_complete": event.output_complete,
                    "output_count": len(event.output_refs),
                    "output_evidence_ids": [self._evidence(ref)["evidence_id"] for ref in event.output_refs[:3]]}
        return self._page(self._events, offset, limit, render)

    def get_user_messages(self, *, offset=0, limit=10) -> dict:
        """Original recorded role=user messages, including application notices.

        Preserve wrappers and all original constraints; do not extract preferences
        from summaries. Long messages have a preview and are readable by range.
        """
        def render(event):
            text = _text(self._load(event.evidence_ref))
            preview = _prefix(text, 512)
            origin_hint = "unclassified"
            if is_memory_context({"role": "user", "content": text}):
                origin_hint = "memory_context"
            elif text == "[RepoPilot] The user interrupted the previous task. Wait for their next task.":
                origin_hint = "interruption_notice"
            return {"event_id": event.event_id, "role": "user", "content": preview,
                    "origin_hint": origin_hint,
                    "total_chars": len(text), "truncated": len(preview) < len(text),
                    "next_start": len(preview) if len(preview) < len(text) else None,
                    **self._evidence(event.evidence_ref)}
        return self._page(self._users, offset, limit, render)

    def read_event(self, event_id: str, *, part="input", output_index=0,
                   start=0, length=2048, value_pointer="") -> dict:
        """Read a range of original input/output/user/error evidence.

        Offsets and lengths are zero-based Unicode character positions; returned
        text is additionally capped at MAX_READ_BYTES UTF-8 bytes. value_pointer
        selects within decoded arguments/content, e.g. /command or /output.
        """
        _integer(start, "start")
        _integer(length, "length", 1, MAX_READ_BYTES)
        _integer(output_index, "output_index")
        if not isinstance(event_id, str) or part not in ("input", "output", "user", "error"):
            raise TrajectoryError("Invalid event ID or evidence part")
        if not isinstance(value_pointer, str) or len(value_pointer) > 512:
            raise TrajectoryError("Invalid value_pointer")
        if part in ("user", "error"):
            event = self._texts_by_id.get(event_id)
            expected = "user_message" if part == "user" else "task_error"
            if event is None or event.kind != expected:
                raise TrajectoryError("Event ID is not registered in this session/task")
            reference, complete = event.evidence_ref, True
        else:
            event = self._tools_by_id.get(event_id)
            if event is None:
                raise TrajectoryError("Event ID is not registered in this session/task")
            if part == "input":
                reference, complete = event.input_ref, event.input_complete
                if reference is None:
                    raise TrajectoryError("Original input is unavailable for this event")
            else:
                if output_index >= len(event.output_refs):
                    raise TrajectoryError("Requested output is unavailable for this event")
                reference, complete = event.output_refs[output_index], event.output_complete
        value = self._load(reference)
        if value_pointer:
            value = pointer_value(_decoded(value), value_pointer)
        text = _text(value)
        if start > len(text):
            raise TrajectoryError("Range starts after the end of the evidence")
        excerpt = _prefix(text[start:start + length], MAX_READ_BYTES)
        result = {**self._scope(), "event_id": event_id, "part": part, "output_index": output_index,
                  **self._evidence(reference, value_pointer), "start": start, "total_chars": len(text),
                  "complete": complete}
        # JSON control-character escaping can cost more bytes than plain UTF-8.
        # Find the largest prefix that fits the entire serialized response too.
        low, high = 0, len(excerpt)
        while low < high:
            middle = (low + high + 1) // 2
            candidate = {**result, "text": excerpt[:middle], "next_start": start + middle,
                         "eof": start + middle == len(text)}
            try:
                encode_response(candidate)
                low = middle
            except TrajectoryError:
                high = middle - 1
        if not low and excerpt:
            raise TrajectoryError("Evidence metadata exceeds the response limit")
        end = start + low
        return self._finish({**result, "text": excerpt[:low], "next_start": end,
                             "eof": end == len(text)})

    def read_user_message(self, event_id: str, *, start=0, length=2048) -> dict:
        return self.read_event(event_id, part="user", start=start, length=length)

    def _documents(self, event):
        if event.kind == "task_error":
            yield _Document("error", _text(self._load(event.evidence_ref)), event.evidence_ref, "error", is_error=True)
            return
        if event.input_ref is not None:
            value = _decoded(self._load(event.input_ref))
            if isinstance(value, dict):
                for field in ("progress", "command"):
                    if isinstance(value.get(field), str):
                        yield _Document(field, value[field], event.input_ref, "input", "/" + field)
                for path in event.target_files:
                    selector = "/path" if value.get("path") == path else "/command"
                    # A parsed filename can differ from its quoted shell spelling.
                    # Projection offsets never pretend to be source text offsets.
                    yield _Document("target_file", path, event.input_ref, "input", selector, projection=True)
        for output_index, reference in enumerate(event.output_refs):
            raw = self._load(reference)
            decoded = _decoded(raw)
            if not isinstance(decoded, (dict, list)):
                decoded = _text(raw)  # A root scalar uses offsets into original content.
            stack = [(decoded, "", event.status in ("failed", "interrupted"))]
            while stack:
                value, pointer, is_error = stack.pop()
                if len(pointer) > 512:
                    raise TrajectoryError("Output nesting exceeds the supported evidence pointer length")
                if isinstance(value, dict):
                    for key, child in reversed(list(value.items())):
                        path = pointer + "/" + key.replace("~", "~0").replace("/", "~1")
                        stack.append((child, path, is_error or key.lower() in ("error", "stderr", "errors")))
                elif isinstance(value, list):
                    stack.extend((value[index], pointer + f"/{index}", is_error)
                                 for index in range(len(value) - 1, -1, -1))
                elif isinstance(value, str):
                    # If the raw value was plain text rather than JSON, use its
                    # direct range; otherwise pointers address decoded content.
                    yield _Document("output", value, reference, "output", pointer,
                                    output_index, is_error)

    def search_events(self, query: str, *, fields=None, cursor=None, limit=10,
                      case_sensitive=True) -> dict:
        """Page literal matches with traceable snippets, never full long outputs.

        A page can be empty with a continuation cursor when its scan budget is
        reached. Keep requesting that cursor to exhaust a large task.
        """
        if not isinstance(query, str) or not query or len(query.encode("utf-8")) > MAX_QUERY_BYTES:
            raise TrajectoryError("Query must contain 1..128 UTF-8 bytes")
        _integer(limit, "limit", 1, MAX_PAGE_SIZE)
        if type(case_sensitive) is not bool:
            raise TrajectoryError("Invalid case_sensitive")
        if fields is None:
            fields = SEARCH_FIELDS
        if (not isinstance(fields, (list, tuple)) or not fields
                or any(not isinstance(field, str) or field not in SEARCH_FIELDS for field in fields)):
            raise TrajectoryError("Invalid search fields")
        selected = tuple(sorted(set(fields)))
        signature = hashlib.sha256(json.dumps([self._snapshot, query, selected, case_sensitive]).encode()).hexdigest()

        def token(event, document, position):
            raw = json.dumps([signature, event, document, position]).encode()
            return base64.urlsafe_b64encode(raw).decode().rstrip("=")

        event_start = document_start = position_start = 0
        if cursor is not None:
            if not isinstance(cursor, str) or len(cursor) > 512:
                raise TrajectoryError("Invalid search cursor")
            try:
                decoded = json.loads(base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True))
                if not isinstance(decoded, list) or len(decoded) != 4 or decoded[0] != signature:
                    raise ValueError
                event_start, document_start, position_start = decoded[1:]
                _integer(event_start, "cursor event", maximum=len(self._searchable))
                _integer(document_start, "cursor document")
                _integer(position_start, "cursor position")
            except (ValueError, UnicodeError):
                raise TrajectoryError("Search cursor does not match this task snapshot and query") from None
        pattern = re.compile(re.escape(query), 0 if case_sensitive else re.IGNORECASE)
        result = {**self._scope(), "matches": [], "next_cursor": None, "scanned_documents": 0}

        def page(next_cursor):
            return self._finish({**result, "next_cursor": next_cursor})

        for event_index in range(event_start, len(self._searchable)):
            if event_index - event_start >= MAX_SCAN_EVENTS:
                return page(token(event_index, 0, 0))
            event = self._searchable[event_index]
            for document_index, document in enumerate(self._documents(event)):
                if event_index == event_start and document_index < document_start:
                    continue
                position = position_start if event_index == event_start and document_index == document_start else 0
                if result["scanned_documents"] >= MAX_SCAN_DOCUMENTS:
                    return page(token(event_index, document_index, position))
                result["scanned_documents"] += 1
                if document.field not in selected and not (document.is_error and "error" in selected):
                    continue
                while match := pattern.search(document.text, position):
                    begin = max(0, match.start() - 40)
                    excerpt = _prefix(document.text[begin:match.end() + 40], MAX_SNIPPET_BYTES)
                    item = {"event_id": event.event_id, "kind": event.kind,
                            "field": "error" if document.is_error and "error" in selected else document.field,
                            "part": document.part, "output_index": document.output_index,
                            **self._evidence(document.reference, document.value_pointer),
                            "snippet": excerpt, "snippet_start": begin,
                            "match_start": match.start(), "match_end": match.end(),
                            "range_is_projection": document.projection}
                    candidate = {**result, "matches": [*result["matches"], item],
                                 "next_cursor": token(event_index, document_index, match.end())}
                    try:
                        encode_response(candidate)
                    except TrajectoryError:
                        if not result["matches"]:
                            raise
                        return page(token(event_index, document_index, match.start()))
                    result["matches"].append(item)
                    position = match.end()
                    if len(result["matches"]) >= limit:
                        return page(token(event_index, document_index, position))
        return page(None)
