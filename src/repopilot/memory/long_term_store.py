"""Atomic project memory snapshots and durable candidate-processing receipts."""

import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import Draft202012Validator

from repopilot.memory.consolidator import (
    ConsolidationError, ConsolidationOperation, ConsolidationResult, LongTermMemory, MemorySource,
    _OUTPUT_VALIDATOR, _SOURCE_SCHEMA, _snapshot, _timestamp, _validate_operations,
)
from repopilot.memory.extractor import _cost, _usage
from repopilot.memory.raw_store import (
    RawMemoryRecord, RawMemoryStore, _finite_float, _identity, _invalid_constant, _strict_pairs,
)
from repopilot.model import TokenUsage
from repopilot.storage import project_storage, project_storage_path


_WIRE_FIELDS = {"operation", "target_memory_id", "expected_version", "source_candidate_ids",
                "content", "evidence_status", "reason"}
_SOURCE_VALIDATOR = Draft202012Validator(_SOURCE_SCHEMA)
_HEX = re.compile(r"[a-f0-9]{64}")


class LongTermMemoryError(ValueError):
    def __init__(self, code: str, *, operation_index: int | None = None):
        super().__init__(code)
        self.code = code
        self.operation_index = operation_index


class LongTermMemoryConflictError(LongTermMemoryError):
    """Stale target version or a candidate already committed with another decision."""


@dataclass(frozen=True)
class MemoryStorePreview:
    before: dict
    after: dict
    applied_operations: int
    replayed_operations: int
    operation_memory_ids: list[str | None]


@dataclass(frozen=True)
class MemoryStoreResult:
    applied_operations: int
    replayed_operations: int
    operation_memory_ids: list[str | None]
    marked_raw_record_ids: list[str]
    unmarked_raw_record_ids: list[str]
    raw_mark_errors: dict[str, str]


def _json_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _wire(operation: dict) -> dict:
    return {key: operation[key] for key in _WIRE_FIELDS}


def consolidation_result_from_dict(data: dict) -> ConsolidationResult:
    """Decode asdict(result) or inspect_consolidation's result including properties."""
    try:
        data = _json_copy(data)
        fields = set(ConsolidationResult.__dataclass_fields__)
        if (not isinstance(data, dict) or set(data) - fields - {"has_changes"}
                or not {"operations", "as_of"} <= set(data)):
            raise ValueError
        _timestamp(data["as_of"])
        operations = []
        for item in data["operations"]:
            if (not isinstance(item, dict) or set(item) - _WIRE_FIELDS - {"sources", "resulting_version", "resulting_status"}
                    or not _WIRE_FIELDS | {"sources"} <= set(item)):
                raise ValueError
            if not _OUTPUT_VALIDATOR.is_valid({"operations": [_wire(item)]}):
                raise ValueError
            if (not item["reason"].strip() or type(item["sources"]) is not list
                    or any(not _SOURCE_VALIDATOR.is_valid(source) for source in item["sources"])
                    or (item["expected_version"] is not None and type(item["expected_version"]) is not int)):
                raise ValueError
            if len({source["candidate_id"] for source in item["sources"]}) != len(item["sources"]):
                raise ValueError
            operation = ConsolidationOperation(**_wire(item), sources=[MemorySource(**source) for source in item["sources"]])
            for name in ("resulting_version", "resulting_status"):
                if name in item and item[name] != getattr(operation, name):
                    raise ValueError
            operations.append(operation)
        if not _OUTPUT_VALIDATOR.is_valid({"operations": [_wire(asdict(item)) for item in operations]}):
            raise ValueError
        usage = TokenUsage(**data["usage"]) if data.get("usage") is not None else None
        if usage is not None and asdict(_usage(usage)) != asdict(usage):
            raise ValueError
        cost, estimate = data.get("cost_usd"), data.get("estimated_input_tokens")
        if cost is not None and (type(cost) not in (int, float) or _cost(cost) is None):
            raise ValueError
        if estimate is not None and (type(estimate) is not int or estimate < 0):
            raise ValueError
        result = ConsolidationResult(operations, data["as_of"], usage, cost, estimate)
        if "has_changes" in data and data["has_changes"] is not result.has_changes:
            raise ValueError
        return result
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise LongTermMemoryError("invalid_consolidation_result") from None


def _empty() -> dict:
    return {"schema_version": 1, "updated_at": None, "memories": [], "processed_candidates": {}}


def _memories(state: dict) -> list[LongTermMemory]:
    return [LongTermMemory(**{**item, "sources": [MemorySource(**source) for source in item["sources"]]})
            for item in state["memories"]]


def _validate_source(source: dict) -> None:
    if not _SOURCE_VALIDATOR.is_valid(source):
        raise ValueError
    prefix, _, index = source["candidate_id"].partition(":candidate:")
    if (prefix != _identity(source["session_id"], source["task_id"])
            or not index.isdecimal() or str(int(index)) != index):
        raise ValueError
    _timestamp(source["extracted_at"])


def _decode_state(data: dict) -> dict:
    try:
        if (not isinstance(data, dict) or set(data) != set(_empty()) or type(data["schema_version"]) is not int
                or data["schema_version"] != 1 or type(data["memories"]) is not list
                or type(data["processed_candidates"]) is not dict):
            raise ValueError
        if data["updated_at"] is not None:
            _timestamp(data["updated_at"])
        memories = _memories(data)
        _snapshot([], memories, None)  # Existing source/status/version validation.
        by_id = {memory.memory_id: memory for memory in memories}
        fingerprints = {}
        for cid, receipt in data["processed_candidates"].items():
            if (not isinstance(receipt, dict) or set(receipt) != {"fingerprint", "operation", "memory_id", "source"}
                    or not isinstance(receipt["fingerprint"], str) or not _HEX.fullmatch(receipt["fingerprint"])
                    or receipt["operation"] not in {"ADD", "MERGE", "UPDATE", "INVALIDATE", "SKIP"}):
                raise ValueError
            _validate_source(receipt["source"])
            if cid != receipt["source"]["candidate_id"]:
                raise ValueError
            target = receipt["memory_id"]
            if target is not None and target not in by_id:
                raise ValueError
            if receipt["operation"] != "SKIP":
                if target is None or receipt["source"] not in [asdict(source) for source in by_id[target].sources]:
                    raise ValueError
            identity = (receipt["operation"], target)
            if receipt["fingerprint"] in fingerprints and fingerprints[receipt["fingerprint"]] != identity:
                raise ValueError
            fingerprints[receipt["fingerprint"]] = identity
        for memory in memories:
            for source in memory.sources:
                if data["processed_candidates"].get(source.candidate_id, {}).get("source") != asdict(source):
                    raise ValueError
        return _json_copy(data)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, ConsolidationError):
        raise LongTermMemoryError("invalid_long_term_snapshot") from None


def _fingerprint(operation: dict) -> str:
    intent = {key: value for key, value in operation.items() if key != "reason"}
    intent["source_candidate_ids"] = sorted(intent["source_candidate_ids"])
    intent["sources"] = sorted(intent["sources"], key=lambda item: item["candidate_id"])
    return hashlib.sha256(json.dumps(intent, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()).hexdigest()


def _plan(state: dict, result: ConsolidationResult, load_raw) -> MemoryStorePreview:
    """Validate all new operations before constructing one replacement snapshot."""
    result = consolidation_result_from_dict(asdict(result))
    before, after = deepcopy(state), deepcopy(state)
    processed = state["processed_candidates"]
    used_candidates, used_targets, new, records, targets = set(), set(), [], {}, []
    replayed = 0
    for index, value in enumerate(result.operations):
        item = asdict(value)
        ids, target = item["source_candidate_ids"], item["target_memory_id"]
        if used_candidates.intersection(ids) or target is not None and target in used_targets:
            raise LongTermMemoryError("conflicting_batch_operations", operation_index=index)
        used_candidates.update(ids)
        if target is not None:
            used_targets.add(target)
        fingerprint = _fingerprint(item)
        receipts = [processed[cid] for cid in ids if cid in processed]
        if receipts:
            if len(receipts) != len(ids) or any(receipt["fingerprint"] != fingerprint for receipt in receipts):
                raise LongTermMemoryConflictError("candidate_already_processed", operation_index=index)
            targets.append(receipts[0]["memory_id"])
            replayed += 1
            continue
        for cid in ids:
            matching = [source for source in item["sources"] if source["candidate_id"] == cid]
            if len(matching) != 1:
                raise LongTermMemoryError("missing_candidate_source", operation_index=index)
            source = matching[0]
            raw = load_raw(source["session_id"], source["task_id"])
            if raw is None:
                raise LongTermMemoryError("raw_record_missing", operation_index=index)
            records[raw.record_id] = raw
        targets.append(None)
        new.append((index, item, fingerprint))
    try:
        payload = _snapshot(list(records.values()), _memories(state), _timestamp(result.as_of))
        validated = _validate_operations([_wire(item) for _, item, _ in new], payload)
    except ConsolidationError as error:
        index = new[error.operation_index][0] if error.operation_index is not None else None
        kind = LongTermMemoryConflictError if error.code == "target_version_mismatch" else LongTermMemoryError
        raise kind(error.code, operation_index=index) from None
    by_id = {item["memory_id"]: item for item in after["memories"]}
    for (index, submitted, fingerprint), operation in zip(new, validated):
        original = {source["candidate_id"]: source for source in submitted["sources"]}
        canonical = {source.candidate_id: asdict(source) for source in operation.sources}
        if original != canonical:
            raise LongTermMemoryError("source_provenance_mismatch", operation_index=index)
        memory_id = operation.target_memory_id
        if operation.operation == "ADD":
            memory_id = "memory-" + hashlib.sha256(json.dumps(sorted(operation.source_candidate_ids)).encode()).hexdigest()
            if memory_id in by_id:
                raise LongTermMemoryConflictError("memory_id_collision", operation_index=index)
        if operation.operation not in {"SKIP", "INVALIDATE"}:
            by_id[memory_id] = asdict(LongTermMemory(memory_id, operation.content, operation.evidence_status,
                                                    operation.sources, version=operation.resulting_version))
        elif operation.operation == "INVALIDATE":
            by_id[memory_id] = {**by_id[memory_id], "status": "invalidated", "version": operation.resulting_version,
                                "sources": [asdict(source) for source in operation.sources]}
        for cid in operation.source_candidate_ids:
            after["processed_candidates"][cid] = {"fingerprint": fingerprint, "operation": operation.operation,
                                                 "memory_id": memory_id, "source": canonical[cid]}
        targets[index] = memory_id
    if new:
        after["memories"] = sorted(by_id.values(), key=lambda item: item["memory_id"])
        after["updated_at"] = datetime.now(timezone.utc).isoformat()
    return MemoryStorePreview(before, _decode_state(after), len(new), replayed, targets)


class LongTermMemoryStore:
    """One JSON snapshot per project, serialized by a local POSIX advisory lock."""

    def __init__(self, repo: Path, *, home: Path | None = None):
        self.repo = Path(repo).resolve()
        self.home = Path(home).resolve() if home is not None else Path.home()
        self.directory = project_storage_path(self.repo, self.home) / "memory"
        self.path = self.directory / "long_term.json"
        self.raw_store = RawMemoryStore(self.repo, home=self.home)

    def _directory(self, *, create=False) -> bool:
        project = self.directory.parent
        folders = [self.home / ".repopilot", self.home / ".repopilot" / "projects", project, self.directory]
        for folder in folders:
            if folder.is_symlink() or folder.exists() and not folder.is_dir():
                raise LongTermMemoryError("unsafe_storage_directory")
        if create:
            project_storage(self.repo, self.home)
            self.directory.mkdir(mode=0o700, exist_ok=True)
            self.directory.chmod(0o700)
        return self.directory.is_dir()

    def read_snapshot(self) -> dict:
        if not self._directory():
            return _empty()
        if self.path.is_symlink():
            raise LongTermMemoryError("unsafe_memory_file")
        try:
            descriptor = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return _empty()
        try:
            with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise LongTermMemoryError("unsafe_memory_file")
                data = json.load(stream, object_pairs_hook=_strict_pairs, parse_constant=_invalid_constant,
                                 parse_float=_finite_float)
            return _decode_state(data)
        except (ValueError, UnicodeError, RecursionError):
            raise LongTermMemoryError("invalid_long_term_snapshot") from None

    def list_active(self) -> list[LongTermMemory]:
        return [memory for memory in _memories(self.read_snapshot()) if memory.status == "active"]

    def get(self, memory_id: str) -> LongTermMemory | None:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise LongTermMemoryError("invalid_memory_id")
        return next((memory for memory in _memories(self.read_snapshot()) if memory.memory_id == memory_id), None)

    @contextmanager
    def _lock(self):
        self._directory(create=True)
        path = self.directory / ".long-term.lock"
        if path.is_symlink():
            raise LongTermMemoryError("unsafe_lock_file")
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise LongTermMemoryError("unsafe_lock_file")
            os.fchmod(descriptor, 0o600)
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            os.close(descriptor)

    def _sync_directory(self):
        descriptor = os.open(self.directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _publish(self, state: dict):
        serialized = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        descriptor, temporary = tempfile.mkstemp(prefix=".long-term-", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            self._sync_directory()
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _ensure_durable(self):
        # A previous replace may have succeeded before directory fsync failed.
        # Re-sync before marking anything, including on an idempotent retry.
        descriptor = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self._sync_directory()

    def _mark_records(self, state: dict) -> tuple[list[str], list[str], dict[str, str]]:
        groups = {}
        for cid, receipt in state["processed_candidates"].items():
            source = receipt["source"]
            groups.setdefault((source["session_id"], source["task_id"]), {})[cid] = source
        marked, unmarked, errors = [], [], {}
        for (session, task), sources in sorted(groups.items()):
            record_id = _identity(session, task)
            try:
                raw = self.raw_store.get(session, task)
                if raw is None:
                    raise LongTermMemoryError("raw_record_missing")
                payload = _snapshot([raw], [], None)
                canonical = {item["candidate_id"]: item["source"] for item in payload["candidates"]}
                if any(canonical.get(cid) != source for cid, source in sources.items()):
                    raise LongTermMemoryError("raw_record_changed")
                if not set(canonical) <= set(sources):
                    unmarked.append(record_id)
                    continue
                if not raw.consolidated:
                    self.raw_store.mark_consolidated(session, task)
                marked.append(record_id)
            except (OSError, ValueError) as error:
                unmarked.append(record_id)
                errors[record_id] = error.code if isinstance(error, LongTermMemoryError) else "raw_mark_failed"
        return marked, unmarked, errors

    def preview(self, result: ConsolidationResult) -> MemoryStorePreview:
        return _plan(self.read_snapshot(), result, self.raw_store.get)

    def apply(self, result: ConsolidationResult) -> MemoryStoreResult:
        with self._lock():
            plan = self.preview(result)  # Recheck versions while holding the writer lock.
            if plan.applied_operations:
                self._publish(plan.after)
            if plan.after["processed_candidates"]:
                self._ensure_durable()
                marked, unmarked, errors = self._mark_records(plan.after)
            else:
                marked, unmarked, errors = [], [], {}
            return MemoryStoreResult(plan.applied_operations, plan.replayed_operations, plan.operation_memory_ids,
                                     marked, unmarked, errors)

    def recover_pending(self) -> MemoryStoreResult:
        """Retry Raw Record acknowledgements from committed receipts, no proposal needed."""
        with self._lock():
            state = self.read_snapshot()
            if not state["processed_candidates"]:
                return MemoryStoreResult(0, 0, [], [], [], {})
            self._ensure_durable()
            marked, unmarked, errors = self._mark_records(state)
            return MemoryStoreResult(0, 0, [], marked, unmarked, errors)


def simulate_consolidation(result: ConsolidationResult, memories: list[LongTermMemory],
                           records: list[RawMemoryRecord]) -> MemoryStorePreview:
    """In-memory inspection with an explicit fictional/imported baseline; never save it."""
    payload = _snapshot(records, memories, None)
    baseline = _empty()
    baseline["memories"] = payload["memories"]
    for memory in memories:
        for source in memory.sources:
            baseline["processed_candidates"].setdefault(source.candidate_id, {
                "fingerprint": hashlib.sha256(("simulation:" + memory.memory_id).encode()).hexdigest(),
                "operation": "ADD", "memory_id": memory.memory_id, "source": asdict(source)})
    baseline = _decode_state(baseline)
    lookup = {(record.session_id, record.task_id): record for record in records}
    return _plan(baseline, result, lambda session, task: lookup.get((session, task)))
