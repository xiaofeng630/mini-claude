"""Convert investigation reports to Raw Memory for the Pipeline or offline preview.

No model calls or Store writes. The compatible Raw schemas are closed:
investigation provenance lives alongside the RawMemoryRecord, never in extra
MemoryCandidate/RawMemoryRecord fields.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from jsonschema import Draft202012Validator

from repopilot.memory.extractor import (
    ExtractionError, ExtractionResult, MemoryCandidate, _contains_sensitive, _strict_json, _validate_evidence,
)
from repopilot.memory.raw_store import RawMemoryRecord, _encode, _identity, _utc

from .investigation_protocol import REPORT_SCHEMA
from .journal import Journal, resolve_evidence
from .models import EvidenceRef
from .read_coverage import quote_in_ranges, verified_ranges
from .retrieval import TrajectoryTools, _text
from .user_sources import UserSources


DEFAULT_EVIDENCE_NODES = 100000

_FINDING_SCHEMA = deepcopy(REPORT_SCHEMA["properties"]["potential_memories"]["items"])
_FINDING_SCHEMA["properties"]["verification"] = {
    "type": "string", "enum": ["reference_only", "partial_evidence", "evidence_read"],
}
_FINDING_SCHEMA["required"].append("verification")
_FINDING_VALIDATOR = Draft202012Validator(_FINDING_SCHEMA)


class ReportConversionError(ValueError):
    """Safe error code; never contains source bodies or raw report/provider errors."""


@dataclass(frozen=True)
class ReportConversionResult:
    session_id: str
    task_id: str
    snapshot_id: str
    investigation_status: str
    investigation_stop_reason: str
    status: str
    summary: str
    open_questions: list[str]
    candidate_provenance: list[dict]
    raw_memory: RawMemoryRecord | None
    schema_version: int = 1

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class _Source:
    event_id: str  # Investigator's scoped event ID.
    canonical_id: str  # Canonical rollout event ID used by Raw Memory evidence.
    reference: EvidenceRef
    complete: bool


def _children(pointer, value):
    if isinstance(value, dict):
        for key, part in value.items():
            yield pointer + "/" + key.replace("~", "~0").replace("/", "~1"), part
    elif isinstance(value, list):
        for index, part in enumerate(value):
            yield pointer + "/" + str(index), part


def _pointers(value):
    """Iterative JSON-pointer walk; no copies of tool bodies or large child lists."""
    stack = [iter((("", value),))]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            continue
        pointer, child = item
        if len(pointer) > 512:  # Same maximum accepted by read_event.
            continue
        yield pointer, child
        if isinstance(child, (dict, list)):
            stack.append(_children(pointer, child))


class _EvidenceCatalog:
    """Read-only compatibility seam for scoped index IDs and legacy event IDs.

    Retrieval evidence IDs hash a reference plus a value_pointer. Reports do not
    export those pointers, so resolve only cited events' roots/projections, under
    a hard node budget. Unknown or over-budget IDs fail closed.
    """

    def __init__(self, journal, boundary, tools, max_nodes):
        self.journal, self.boundary, self.tools = journal, boundary, tools
        self.nodes_left, self.resolved = max_nodes, {}
        self.events, self.roots = {}, {}
        calls, texts = {}, {}
        # Reuse the canonical rollout parser/linker through the task-bound Journal.
        for event in journal.rollout(boundary).events:
            self.events[event.event_id] = {
                "event_id": event.event_id, "kind": event.kind, "role": event.role, "content": event.content,
                "call_event_id": event.call_event_id, "tool_call_id": event.tool_call_id, "tool_name": event.tool_name,
            }
            if event.kind == "tool_call":
                if event.source_pointer:
                    pointer = event.source_pointer + "/function/arguments"
                else:
                    record = journal.by_line[event.source_line].data
                    pointer = "/tool/function/arguments" if isinstance(record.get("tool"), dict) else "/action"
                calls[event.source_line, pointer] = event.event_id
            elif event.kind in ("tool_result", "message"):
                texts[event.source_line, event.source_pointer + "/content"] = event.event_id

        # These index objects and _evidence() are the retrieval layer's existing
        # exact references/hash framing; do not duplicate its identity algorithm.
        for event in tools._events:
            roots = []
            if event.input_ref:
                canonical = calls.get((event.input_ref.line, event.input_ref.pointer))
                if canonical:
                    roots.append(_Source(event.event_id, canonical, event.input_ref,
                                         event.input_complete and event.status != "ambiguous_result"))
            for reference in event.output_refs:
                canonical = texts.get((reference.line, reference.pointer))
                if canonical:
                    roots.append(_Source(event.event_id, canonical, reference,
                                         bool(event.output_complete) and event.kind == "tool_call"
                                         and event.status != "ambiguous_result"))
            self.roots[event.event_id] = roots
        for event in tools._users:
            reference = event.evidence_ref
            canonical = texts.get((reference.line, reference.pointer))
            self.roots[event.event_id] = [_Source(event.event_id, canonical, reference, True)] if canonical else []
        # Task-state errors are intentionally not legacy candidate evidence.
        for event in tools._errors:
            self.roots[event.event_id] = []

    def resolve(self, event_ids, evidence_ids):
        wanted = set(evidence_ids)
        result = {key: value for key, value in self.resolved.items()
                  if key in wanted and value["event_id"] in event_ids}
        # Try every root before scanning any JSON projections. A large input
        # object must not consume the budget needed to resolve an output root.
        for projected in (False, True):
            for event_id in event_ids:
                for source in self.roots[event_id]:
                    if wanted <= result.keys():
                        return result
                    if projected:
                        value = resolve_evidence(self.journal.path, source.reference, boundary=self.boundary)
                        try:
                            decoded = _strict_json(value) if isinstance(value, str) else value
                        except (ValueError, RecursionError):
                            decoded = None
                        pointers = ((pointer, child) for pointer, child in _pointers(decoded) if pointer)
                    else:
                        pointers = (("", None),)
                    for pointer, child in pointers:
                        if self.nodes_left <= 0:
                            raise ReportConversionError("evidence_resolution_limit")
                        self.nodes_left -= 1
                        evidence = self.tools._evidence(source.reference, pointer)
                        identifier = evidence["evidence_id"]
                        if identifier in wanted:
                            if not projected:
                                child = resolve_evidence(self.journal.path, source.reference, boundary=self.boundary)
                            mapped = {**evidence, "event_id": event_id, "canonical_event_id": source.canonical_id,
                                      "complete": source.complete, "total_chars": len(_text(child))}
                            self.resolved[identifier] = result[identifier] = mapped
                        if wanted <= result.keys():
                            return result
        return result


def evidence_grade(item, mapped, events, read_ids, read_ranges, *, legacy=False):
    """Grade source structure and read coverage. User eligibility is checked separately."""
    ids = list(dict.fromkeys(value["canonical_event_id"] for value in mapped.values()))
    proposed = "user_stated" if item["kind"] == "user_preference" else "verified"
    if legacy:
        # Older reports attest full roots through their host-generated level.
        # They cannot prove coverage of a field or of a quote within a partial read.
        if item["verification"] != "evidence_read":
            return "unverified", item["verification"], None
        if not all(key in read_ids and value["complete"] and not value["value_pointer"]
                   for key, value in mapped.items()):
            return "unverified", "incomplete_or_unconfirmed_read", None
    else:
        ranges = {key: verified_ranges(read_ranges, key, value["total_chars"]) if key in read_ids else []
                  for key, value in mapped.items()}
        if proposed == "user_stated":
            if not any(not value["value_pointer"] and quote_in_ranges(
                    events[value["canonical_event_id"]]["content"], item["user_quote"], ranges[key])
                    for key, value in mapped.items()):
                return "unverified", "user_quote_not_fully_read", "user_quote_not_fully_read"
            if not all(ranges.values()):
                return "unverified", "evidence_not_read", "evidence_not_read"
        elif not all(value["complete"] for value in mapped.values()):
            return "unverified", "incomplete_original_evidence", "incomplete_original_evidence"
    try:
        _validate_evidence({"evidence_ids": ids, "evidence_status": proposed}, events, set())
    except ExtractionError as error:
        gap = error.details.get("reason", error.code)
        if gap == "unlinked_verified_tool_result":
            result = events[error.details["event_id"]]
            if result.get("call_event_id") and result["call_event_id"] not in ids:
                gap = "missing_tool_input"
        return "unverified", error.code, gap
    if not legacy and proposed == "verified":
        if not all(ranges.values()):
            return "unverified", "evidence_not_read", "evidence_not_read"
        if any(ranges[key] != [[0, value["total_chars"]]] for key, value in mapped.items()):
            return "unverified", "incomplete_read_range", "incomplete_read_range"
    return proposed, "legacy_evidence_validated" if legacy else "evidence_validated", None


class InvestigationReportConverter:
    """Convert one complete, snapshot-bound investigation without persisting it.

    Strong statuses require host read coverage plus the shared Raw Memory
    evidence validator. A user quote can be covered within a partial message.
    Missing or illegal references are skipped, never guessed.
    """

    def __init__(self, *, max_evidence_nodes=DEFAULT_EVIDENCE_NODES, secrets=()):
        if type(max_evidence_nodes) is not int or not 1 <= max_evidence_nodes <= 1000000:
            raise ValueError("Invalid max_evidence_nodes")
        if not isinstance(secrets, (tuple, list)) or any(not isinstance(value, str) for value in secrets):
            raise ValueError("secrets must be strings")
        self.max_evidence_nodes, self.secrets = max_evidence_nodes, tuple(value for value in secrets if value)

    def convert(self, investigation, session_jsonl, task, *, trusted_user_event_ids=(), extracted_at=None):
        if not isinstance(trusted_user_event_ids, (tuple, list)) or any(not isinstance(value, str) for value in trusted_user_event_ids):
            raise ValueError("trusted_user_event_ids must be scoped user IDs")
        if not isinstance(investigation, dict):
            raise ReportConversionError("invalid_investigation")
        status, stop = investigation.get("status"), investigation.get("stop_reason")
        report = investigation.get("report")
        if (status not in ("complete", "incomplete", "error") or not isinstance(stop, str) or not 0 < len(stop) <= 100
                or not isinstance(report, dict) or not isinstance(report.get("summary"), str)
                or len(report["summary"]) > 1000 or not isinstance(report.get("potential_memories"), list)
                or len(report["potential_memories"]) > 8 or not isinstance(report.get("open_questions"), list)
                or len(report["open_questions"]) > 17
                or any(not isinstance(value, str) or len(value) > 1000 for value in report["open_questions"])):
            raise ReportConversionError("invalid_investigation")
        if status == "complete" and stop != "report_submitted":
            raise ReportConversionError("inconsistent_investigation_status")
        if _contains_sensitive(report, self.secrets):
            raise ReportConversionError("sensitive_report")
        journal = Journal(session_jsonl)
        boundary = journal.boundary(task)
        tools = TrajectoryTools.from_journal(journal, boundary)
        overview = tools.overview()
        scope = {key: overview[key] for key in ("session_id", "task_id", "snapshot_id")}
        if any(investigation.get(key) != value for key, value in scope.items()):
            raise ReportConversionError("investigation_scope_or_snapshot_mismatch")
        if _contains_sensitive(scope, self.secrets):
            raise ReportConversionError("sensitive_source_identifier")
        sources = UserSources(journal, tools, boundary, trusted_user_event_ids)
        catalog = _EvidenceCatalog(journal, boundary, tools, self.max_evidence_nodes)
        coverage = investigation.get("evidence_coverage", {})
        coverage = coverage if isinstance(coverage, dict) else {}
        read_ids = coverage.get("read_evidence_ids", [])
        read_ids = set(read_ids) if isinstance(read_ids, list) and all(isinstance(value, str) for value in read_ids) else set()
        candidates, provenance, seen = [], [], {}
        for index, item in enumerate(report["potential_memories"]):
            audit = {"source_index": index, "candidate_index": None, "disposition": "skipped",
                     "reason": "invalid_candidate", "finding": None, "evidence_mapping": []}
            provenance.append(audit)
            if not _FINDING_VALIDATOR.is_valid(item) or not item["content"].strip():
                continue
            audit["finding"] = deepcopy(item)
            if status != "complete":
                audit["reason"] = "investigation_" + status
                continue
            if not item["event_ids"] or any(identifier not in catalog.roots for identifier in item["event_ids"]):
                audit["reason"] = "unknown_event_id"
                continue
            if not item["evidence_ids"]:
                audit["reason"] = "missing_evidence"
                continue
            try:
                mapped = catalog.resolve(item["event_ids"], item["evidence_ids"])
            except ReportConversionError as error:
                audit["reason"] = str(error)
                continue
            if set(mapped) != set(item["evidence_ids"]):
                audit["reason"] = "unknown_or_mismatched_evidence"
                continue
            if _contains_sensitive(list(mapped.values()), self.secrets):
                raise ReportConversionError("sensitive_source_identifier")
            audit["evidence_mapping"] = [mapped[key] for key in dict.fromkeys(item["evidence_ids"])]
            ids = list(dict.fromkeys(mapped[key]["canonical_event_id"] for key in item["evidence_ids"]))
            if any(len(identifier) > 2048 for identifier in ids):
                audit["reason"] = "invalid_canonical_id"
                continue
            if item["kind"] == "user_preference":
                # Do not trust the report's claimed kind or unclassified labels.
                eligible = all(sources.sources.get(identifier, {}).get("preference_eligible") for identifier in item["event_ids"])
                quote = item["user_quote"]
                if not eligible or not quote.strip() or not any(quote in catalog.events[identifier]["content"] for identifier in ids):
                    audit["reason"] = "unconfirmed_user_preference"
                    continue
            evidence_status, reason, gap = evidence_grade(
                item, mapped, catalog.events, read_ids, coverage.get("read_ranges"), legacy="read_ranges" not in coverage)
            if gap:
                audit["evidence_gap"] = gap
            content = item["content"]
            if evidence_status == "unverified":
                content = "[unverified; investigation=" + item["verification"] + "] " + content
            candidate = MemoryCandidate(content, ids, evidence_status)
            # Apply the same shared evidence validator even after safe downgrading.
            try:
                _validate_evidence(asdict(candidate), catalog.events, set())
            except ExtractionError as error:
                audit["reason"] = error.code
                continue
            key = " ".join(item["content"].split())
            if key in seen:
                audit.update(disposition="duplicate", reason="duplicate_content", candidate_index=seen[key])
                continue  # Never merge evidence or upgrade the first candidate.
            seen[key] = len(candidates)
            audit.update(candidate_index=len(candidates), evidence_status=evidence_status, reason=reason,
                         disposition="downgraded" if evidence_status == "unverified" else "converted")
            candidates.append(candidate)

        raw = None
        summary = report["summary"].strip() or "The investigation supplied no summary."
        if status != "complete":
            result_status = status
        elif not report["potential_memories"]:
            result_status = "empty"
        elif not candidates:
            result_status = "rejected"
        else:
            result_status = "partial" if any(item["disposition"] in ("skipped", "downgraded") for item in provenance) else "converted"
        if status == "complete" and result_status != "rejected":
            extraction = ExtractionResult(summary, candidates)
            raw = RawMemoryRecord(_identity(boundary.session_id, boundary.task_id), boundary.session_id, boundary.task_id,
                                  _utc(extracted_at if extracted_at is not None else datetime.now(timezone.utc)), extraction)
            _encode(raw)  # Existing schema validation only; no Store is constructed.
        return ReportConversionResult(**scope, investigation_status=status, investigation_stop_reason=stop,
                                      status=result_status, summary=summary, open_questions=list(report["open_questions"]),
                                      candidate_provenance=provenance, raw_memory=raw)
