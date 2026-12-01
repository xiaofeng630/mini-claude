"""Small, serializable trajectory metadata; evidence stays in the source journal."""

from collections import Counter
from dataclasses import asdict, dataclass, field

from repopilot.memory.rollout import RolloutIssue


class TrajectoryError(ValueError):
    """An invalid boundary, journal, or stale evidence reference."""


@dataclass(frozen=True)
class TaskBoundary:
    """Caller-attested inclusive, one-based physical line interval (legacy logs)."""

    session_id: str
    task_id: str
    start_line: int
    end_line: int

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.session_id, self.task_id)):
            raise TrajectoryError("Session and task IDs must be nonblank strings")
        if (type(self.start_line) is not int or type(self.end_line) is not int
                or not 1 <= self.start_line <= self.end_line):
            raise TrajectoryError("Task boundary requires 1 <= start_line <= end_line")


@dataclass(frozen=True)
class EvidenceRef:
    """JSON pointer into one physical UTF-8 JSONL line; offsets include its newline.

    The line hash permits append-only growth but detects rewritten evidence.
    Pointers address JSON values: arguments/content may themselves be JSON strings.
    """

    line: int
    event_id: str | None
    pointer: str
    byte_offset: int
    byte_length: int
    sha256: str


@dataclass
class ToolEvent:
    event_id: str
    step: int | None
    tool_name: str | None
    tool_call_id: str | None
    source_line: int
    kind: str = "tool_call"
    progress: str | None = None
    progress_truncated: bool = False
    command_summary: str | None = None
    command_chars: int | None = None
    status: str = "missing_result"
    returncode: int | None = None
    operation: str | None = None
    target_files: list[str] = field(default_factory=list)
    input_ref: EvidenceRef | None = None
    input_complete: bool = True
    output_refs: list[EvidenceRef] = field(default_factory=list)
    output_complete: bool | None = None


@dataclass(frozen=True)
class TextEvent:
    """Original user message or task error, with no body copied into the index."""

    event_id: str
    kind: str
    source_line: int
    content_chars: int
    evidence_ref: EvidenceRef


@dataclass
class TrajectoryIndex:
    source_path: str
    boundary: TaskBoundary
    events: list[ToolEvent]
    issues: list[RolloutIssue]
    schema_version: int = 2
    user_messages: list[TextEvent] = field(default_factory=list)
    task_errors: list[TextEvent] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def statistics(self) -> dict:
        return {
            "session_id": self.boundary.session_id,
            "task_id": self.boundary.task_id,
            "event_count": len(self.events),
            "tool_counts": dict(Counter(event.tool_name or "unknown" for event in self.events)),
            "status_counts": dict(Counter(event.status for event in self.events)),
            "steps": sorted({event.step for event in self.events if event.step is not None}),
            "input_refs": sum(event.input_ref is not None for event in self.events),
            "output_refs": sum(len(event.output_refs) for event in self.events),
            "issue_counts": dict(Counter(issue.code for issue in self.issues)),
            "user_message_count": len(self.user_messages),
            "task_error_count": len(self.task_errors),
        }
