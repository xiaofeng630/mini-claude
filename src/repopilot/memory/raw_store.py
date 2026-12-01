"""Project-scoped immutable extraction records with atomic local publication."""

import hashlib
import json
import math
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import Draft202012Validator

from repopilot.memory.extractor import EXTRACTION_SCHEMA, CandidateRejection, ExtractionResult, MemoryCandidate
from repopilot.model import TokenUsage
from repopilot.storage import project_storage, project_storage_path


_NULLABLE_TIME = {"type": ["string", "null"]}
_CANDIDATE_SCHEMA = EXTRACTION_SCHEMA["properties"]["candidates"]["items"]
_REJECTION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["candidate_index", "code", "content", "evidence_status", "evidence_ids", "details"],
    "properties": {**_CANDIDATE_SCHEMA["properties"],
                   "candidate_index": {"type": "integer", "minimum": 0},
                   "code": {"type": "string", "minLength": 1}, "details": {"type": "object"}},
}
_EXTRACTION_RESULT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["rollout_summary", "candidates", "usage", "cost_usd", "estimated_input_tokens", "rejected_candidates"],
    "properties": {
        **EXTRACTION_SCHEMA["properties"],
        "usage": {"type": ["object", "null"], "additionalProperties": False,
                  "required": list(TokenUsage.__dataclass_fields__),
                  "properties": {name: {"type": ["integer", "null"], "minimum": 0}
                                 for name in TokenUsage.__dataclass_fields__}},
        "cost_usd": {"type": ["number", "null"], "minimum": 0},
        "estimated_input_tokens": {"type": ["integer", "null"], "minimum": 0},
        "rejected_candidates": {"type": "array", "maxItems": 32, "items": _REJECTION_SCHEMA},
    },
}
_VALIDATOR = Draft202012Validator({
    "type": "object", "additionalProperties": False,
    "required": ["schema_version", "record_id", "session_id", "task_id", "extracted_at", "consolidated_at", "extraction"],
    "properties": {
        "schema_version": {"type": "integer", "const": 1},
        "record_id": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "session_id": {"type": "string", "minLength": 1},
        "task_id": {"type": "string", "minLength": 1},
        "extracted_at": {"type": "string"}, "consolidated_at": _NULLABLE_TIME,
        "extraction": _EXTRACTION_RESULT_SCHEMA,
    },
})
_FILENAME = re.compile(r"[a-f0-9]{64}\.json")


class RawMemoryFormatError(ValueError):
    """Invalid input or corrupt record; raw contents are not included in errors."""


class RawMemoryConflictError(ValueError):
    """A different extraction already exists for this project's session/task."""


@dataclass(frozen=True)
class RawMemoryRecord:
    record_id: str
    session_id: str
    task_id: str
    extracted_at: str
    extraction: ExtractionResult
    consolidated_at: str | None = None
    schema_version: int = 1

    @property
    def consolidated(self) -> bool:
        return self.consolidated_at is not None


def _identity(session_id: str, task_id: str) -> str:
    if any(not isinstance(value, str) or not value.strip() for value in (session_id, task_id)):
        raise RawMemoryFormatError("Session and task IDs must be nonblank strings")
    # JSON tuple framing avoids ambiguities such as ('ab', 'c') vs ('a', 'bc').
    try:
        encoded = json.dumps([session_id, task_id], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeError:
        raise RawMemoryFormatError("Invalid identifier encoding") from None
    return hashlib.sha256(encoded).hexdigest()


def _utc(value: datetime) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise RawMemoryFormatError("Extraction time must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat()


def _decode(data: dict) -> RawMemoryRecord:
    if not _VALIDATOR.is_valid(data):
        raise RawMemoryFormatError("Invalid raw memory record schema")
    identifier = _identity(data["session_id"], data["task_id"])
    if data["record_id"] != identifier:
        raise RawMemoryFormatError("Raw memory identity mismatch")
    try:
        for name in ("extracted_at", "consolidated_at"):
            if data[name] is not None:
                timestamp = datetime.fromisoformat(data[name].replace("Z", "+00:00"))
                if timestamp.tzinfo is None or timestamp.utcoffset() != timezone.utc.utcoffset(None):
                    raise ValueError
    except ValueError:
        raise RawMemoryFormatError("Invalid UTC timestamp") from None
    extraction = data["extraction"]
    if not extraction["rollout_summary"].strip() or any(not item["content"].strip() for item in extraction["candidates"]):
        raise RawMemoryFormatError("Summary and candidate content must be nonblank")
    result = ExtractionResult(
        rollout_summary=extraction["rollout_summary"],
        candidates=[MemoryCandidate(**item) for item in extraction["candidates"]],
        usage=TokenUsage(**extraction["usage"]) if extraction["usage"] is not None else None,
        cost_usd=extraction["cost_usd"], estimated_input_tokens=extraction["estimated_input_tokens"],
        rejected_candidates=[CandidateRejection(**item) for item in extraction["rejected_candidates"]],
    )
    return RawMemoryRecord(**{**data, "extraction": result})


def _encode(record: RawMemoryRecord) -> str:
    try:
        data = asdict(record)
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        encoded.encode("utf-8")
        _decode(data)
        return encoded
    except (TypeError, ValueError, RecursionError):
        raise RawMemoryFormatError("Invalid raw memory data") from None


def _strict_pairs(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise RawMemoryFormatError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value: str):
    raise RawMemoryFormatError("Non-finite JSON number")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RawMemoryFormatError("Non-finite JSON number")
    return number


class RawMemoryStore:
    """One immutable extraction per (session_id, task_id), within one project.

    Construction and reads do not create directories. Save is create-only:
    identical retries return the original record; different results conflict.
    Only mark_consolidated updates an existing file, by atomic replacement.
    """

    def __init__(self, repo: Path, *, home: Path | None = None):
        self.repo = Path(repo).resolve()
        self.home = Path(home).resolve() if home is not None else Path.home()
        self.directory = project_storage_path(self.repo, self.home) / "memory" / "raw"

    def _directory(self, *, create: bool = False) -> Path | None:
        project = project_storage_path(self.repo, self.home)
        folders = [self.home / ".repopilot", self.home / ".repopilot" / "projects",
                   project, project / "memory", self.directory]
        # Check every component even on reads; never follow a memory-directory link.
        for folder in folders:
            if folder.is_symlink():
                raise RawMemoryFormatError("Raw memory directory must not be a symbolic link")
            if folder.exists() and not folder.is_dir():
                raise RawMemoryFormatError("Raw memory path is not a directory")
        if create:
            project_storage(self.repo, self.home)
            for folder in folders[-2:]:
                folder.mkdir(mode=0o700, exist_ok=True)
                folder.chmod(0o700)
        return self.directory if self.directory.is_dir() else None

    def _read(self, path: Path) -> RawMemoryRecord:
        if path.is_symlink():
            raise RawMemoryFormatError("Raw memory file must not be a symbolic link")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(path, flags)
        stream = None
        try:
            stream = os.fdopen(descriptor, "r", encoding="utf-8")
            with stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise RawMemoryFormatError("Raw memory record is not a regular file")
                data = json.load(stream, object_pairs_hook=_strict_pairs, parse_constant=_invalid_constant,
                                 parse_float=_finite_float)
            record = _decode(data)
        except (ValueError, UnicodeError, TypeError, RecursionError):
            raise RawMemoryFormatError("Invalid raw memory file") from None
        finally:
            if stream is None:
                os.close(descriptor)
        if path.name != f"{record.record_id}.json":
            raise RawMemoryFormatError("Raw memory filename does not match record")
        return record

    def _publish(self, path: Path, content: str, *, overwrite: bool = False) -> None:
        descriptor, temporary = tempfile.mkstemp(prefix=".raw-", suffix=".tmp", dir=self.directory)
        temporary = Path(temporary)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            if overwrite:
                os.replace(temporary, path)
            else:
                # Atomic create-only publication: concurrent saves cannot overwrite
                # an existing extraction, even after both observed it as absent.
                os.link(temporary, path)
            directory_fd = os.open(self.directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)

    def save(self, session_id: str, task_id: str, result: ExtractionResult, *,
             extracted_at: datetime | None = None) -> RawMemoryRecord:
        if not isinstance(result, ExtractionResult):
            raise RawMemoryFormatError("Expected an ExtractionResult")
        record = RawMemoryRecord(_identity(session_id, task_id), session_id, task_id,
                                 _utc(extracted_at if extracted_at is not None else datetime.now(timezone.utc)), result)
        content = _encode(record)  # Reject invalid data before creating directories.
        self._directory(create=True)
        path = self.directory / f"{record.record_id}.json"
        try:
            self._publish(path, content)
        except FileExistsError:
            existing = self._read(path)
            if existing.extraction != record.extraction:
                raise RawMemoryConflictError("A different extraction already exists for this session/task") from None
            return existing
        return _decode(json.loads(content))  # Return a detached snapshot, never caller-owned lists.

    def get(self, session_id: str, task_id: str) -> RawMemoryRecord | None:
        identifier = _identity(session_id, task_id)
        if self._directory() is None:
            return None
        try:
            return self._read(self.directory / f"{identifier}.json")
        except FileNotFoundError:
            return None

    def list_unconsolidated(self) -> list[RawMemoryRecord]:
        if self._directory() is None:
            return []
        records = []
        for path in sorted(self.directory.glob("*.json")):
            if not _FILENAME.fullmatch(path.name):
                raise RawMemoryFormatError("Invalid raw memory filename")
            record = self._read(path)
            if not record.consolidated:
                records.append(record)
        return sorted(records, key=lambda record: (datetime.fromisoformat(record.extracted_at.replace("Z", "+00:00")),
                                                  record.record_id))

    def mark_consolidated(self, session_id: str, task_id: str) -> RawMemoryRecord:
        record = self.get(session_id, task_id)
        if record is None:
            raise FileNotFoundError("No raw memory record for this session/task")
        if record.consolidated:
            return record
        updated = replace(record, consolidated_at=datetime.now(timezone.utc).isoformat())
        self._publish(self.directory / f"{record.record_id}.json", _encode(updated), overwrite=True)
        return updated
