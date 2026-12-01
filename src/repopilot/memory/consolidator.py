"""Independent semantic proposals; optional local failure diagnostics, no memory writes."""

import json
import logging
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from itertools import islice
from time import monotonic

from jsonschema import Draft202012Validator

from repopilot.context import estimate_tokens
from repopilot.model_debug import FailedModelRequests
from repopilot.memory.budget import CONTEXT_SAFETY_TOKENS, input_limit, output_limit
from repopilot.memory.consolidation_prompt import (
    CONSOLIDATION_API_SCHEMA, CONSOLIDATION_PROMPT, CONSOLIDATION_REPAIR_PROMPT, CONSOLIDATION_SCHEMA,
)
from repopilot.memory.extractor import (
    EXTRACTION_SCHEMA, ExtractionConfig, ExtractionError, _contains_sensitive, _cost, _model_failure_details,
    _redact, _sensitive, _strict_json, _usage,
)
from repopilot.memory.raw_store import RawMemoryRecord, _encode, _identity
from repopilot.model import LitellmModel, TokenUsage, reasoning_for


_CANDIDATE_FIELDS = EXTRACTION_SCHEMA["properties"]["candidates"]["items"]["properties"]
_SOURCE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["candidate_id", "session_id", "task_id", "evidence_ids", "evidence_status", "extracted_at"],
    "properties": {
        "candidate_id": {"type": "string", "pattern": r"^[a-f0-9]{64}:candidate:(0|[1-9][0-9]*)$"},
        "session_id": {"type": "string", "minLength": 1},
        "task_id": {"type": "string", "minLength": 1},
        "evidence_ids": _CANDIDATE_FIELDS["evidence_ids"],
        "evidence_status": _CANDIDATE_FIELDS["evidence_status"],
        "extracted_at": {"type": "string"},
    },
}
_MEMORY_VALIDATOR = Draft202012Validator({
    "type": "object", "additionalProperties": False,
    "required": ["memory_id", "content", "status", "sources", "evidence_status", "version"],
    "properties": {
        "memory_id": {"type": "string", "minLength": 1, "maxLength": 2048},
        "content": {"type": "string", "minLength": 1, "maxLength": 8000},
        "status": {"type": "string", "enum": ["active", "invalidated"]},
        "sources": {"type": "array", "minItems": 1, "items": _SOURCE_SCHEMA},
        "evidence_status": _CANDIDATE_FIELDS["evidence_status"],
        "version": {"type": "integer", "minimum": 1},
    },
})
_OUTPUT_VALIDATOR = Draft202012Validator(CONSOLIDATION_SCHEMA)
_STRONG = {"verified", "user_stated"}
logger = logging.getLogger(__name__)


def _schema_diagnostics(data) -> dict:
    """Report structure only: validator messages can expose rejected secrets."""
    errors = list(islice(_OUTPUT_VALIDATOR.iter_errors(data), 6))
    fields = {"operations", *CONSOLIDATION_SCHEMA["properties"]["operations"]["items"]["properties"]}
    diagnostics = []
    for error in errors[:5]:
        path = "/" + "/".join(str(part) if isinstance(part, int) or part in fields else "*"
                                for part in error.absolute_path)
        item = {"path": path, "validator": error.validator}
        if error.validator == "required" and isinstance(error.instance, dict):
            item["missing_fields"] = [field for field in error.validator_value if field not in error.instance]
        diagnostics.append(item)
    return {"schema_errors": diagnostics, "schema_errors_truncated": len(errors) > 5} if errors else {}


@dataclass(frozen=True)
class MemorySource:
    candidate_id: str
    session_id: str
    task_id: str
    evidence_ids: list[str]
    evidence_status: str
    extracted_at: str


@dataclass(frozen=True)
class LongTermMemory:
    memory_id: str
    content: str
    evidence_status: str
    sources: list[MemorySource]
    status: str = "active"
    version: int = 1


@dataclass(frozen=True)
class ConsolidationOperation:
    operation: str
    target_memory_id: str | None
    expected_version: int | None
    source_candidate_ids: list[str]
    content: str | None
    evidence_status: str | None
    reason: str
    sources: list[MemorySource]  # Python-derived; the model cannot remove/edit evidence.

    @property
    def resulting_version(self) -> int | None:
        if self.operation == "SKIP":
            return self.expected_version
        return 1 if self.operation == "ADD" else self.expected_version + 1

    @property
    def resulting_status(self) -> str | None:
        if self.operation == "SKIP":
            return None
        return "invalidated" if self.operation == "INVALIDATE" else "active"


@dataclass(frozen=True)
class ConsolidationResult:
    operations: list[ConsolidationOperation]
    as_of: str
    usage: TokenUsage | None = None
    cost_usd: float | None = None
    estimated_input_tokens: int | None = None

    @property
    def has_changes(self) -> bool:
        return any(item.operation != "SKIP" for item in self.operations)


@dataclass(frozen=True)
class ConsolidationConfig(ExtractionConfig):
    max_output_tokens: int = 6144
    max_input_tokens: int = 48000

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.max_input_tokens) is not int or self.max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be a positive integer")


class ConsolidationError(ValueError):
    """Safe diagnostic. Invalid proposals reject the entire batch."""

    def __init__(self, code: str, *, operation_index: int | None = None,
                 usage: TokenUsage | None = None, cost_usd: float | None = None, details: dict | None = None):
        super().__init__(code)
        self.code = code
        self.operation_index = operation_index
        self.usage = usage
        self.cost_usd = cost_usd
        self.details = details if details is not None else {}


def _timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Expected a UTC timestamp")
    return parsed


def _strength(status: str, sources: list[dict]) -> None:
    if status in _STRONG and any(source["evidence_status"] != status for source in sources):
        raise ConsolidationError("unsupported_evidence_upgrade")


def _snapshot(records: list[RawMemoryRecord], memories: list[LongTermMemory], as_of: datetime | None) -> dict:
    """Validate/detach supplied objects, without reading Raw Memory Store files."""
    try:
        now = as_of if as_of is not None else datetime.now(timezone.utc)
        if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
            raise ValueError
        payload = {"as_of": now.astimezone(timezone.utc).isoformat(), "candidates": [], "memories": []}
        record_ids, memory_ids = set(), set()
        # A candidate referenced from several old memories must retain identical
        # provenance, including when it is supplied again as a new candidate.
        known_sources = {}

        def register(source):
            identifier = source["candidate_id"]
            prefix, separator, index = identifier.partition(":candidate:")
            if (not separator or not index.isdecimal() or str(int(index)) != index or
                    prefix != _identity(source["session_id"], source["task_id"])):
                raise ConsolidationError("invalid_source_identity")
            _timestamp(source["extracted_at"])
            if identifier in known_sources and known_sources[identifier] != source:
                raise ConsolidationError("inconsistent_source_provenance")
            known_sources[identifier] = source

        for record in records:
            if not isinstance(record, RawMemoryRecord):
                raise ValueError
            raw = json.loads(_encode(record))  # Reuse Raw Store's structural validation, no I/O.
            if raw["record_id"] in record_ids:
                raise ConsolidationError("duplicate_raw_record_id")
            record_ids.add(raw["record_id"])
            for index, candidate in enumerate(raw["extraction"]["candidates"]):
                identifier = f'{raw["record_id"]}:candidate:{index}'
                source = {"candidate_id": identifier, "session_id": raw["session_id"], "task_id": raw["task_id"],
                          "evidence_ids": candidate["evidence_ids"], "evidence_status": candidate["evidence_status"],
                          "extracted_at": raw["extracted_at"]}
                register(source)
                payload["candidates"].append({"candidate_id": identifier, "content": candidate["content"], "source": source})
        for memory in memories:
            if not isinstance(memory, LongTermMemory):
                raise ValueError
            data = asdict(memory)
            if (not _MEMORY_VALIDATOR.is_valid(data) or not data["memory_id"].strip()
                    or not data["content"].strip() or type(data["version"]) is not int):
                raise ValueError
            if data["memory_id"] in memory_ids:
                raise ConsolidationError("duplicate_memory_id")
            memory_ids.add(data["memory_id"])
            if len({source["candidate_id"] for source in data["sources"]}) != len(data["sources"]):
                raise ConsolidationError("duplicate_memory_source")
            for source in data["sources"]:
                register(source)
            if data["status"] == "active":
                _strength(data["evidence_status"], data["sources"])
            payload["memories"].append(data)
        # Also reject non-JSON metadata and invalid Unicode before the API request.
        return json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except ConsolidationError:
        raise
    except (ValueError, TypeError, AttributeError, RecursionError):
        raise ConsolidationError("invalid_consolidation_input") from None


def _validate_operations(items: list[dict], payload: dict) -> list[ConsolidationOperation]:
    candidates = {item["candidate_id"]: item for item in payload["candidates"]}
    memories = {item["memory_id"]: item for item in payload["memories"]}
    used_candidates, used_targets = set(), set()
    operations = []
    for index, item in enumerate(items):
        try:
            kind, target_id, ids = item["operation"], item["target_memory_id"], item["source_candidate_ids"]
            if not item["reason"].strip():
                raise ConsolidationError("empty_operation_reason")
            if any(identifier not in candidates for identifier in ids):
                raise ConsolidationError("unknown_candidate_id")
            if target_id is not None and target_id not in memories:
                raise ConsolidationError("unknown_memory_id")
            target = memories.get(target_id)
            if kind == "ADD" and target_id is not None:
                raise ConsolidationError("add_must_not_target_memory")
            if kind in {"MERGE", "UPDATE", "INVALIDATE"} and (target is None or target["status"] != "active"):
                raise ConsolidationError("active_target_required")
            expected = target["version"] if target else None
            if item["expected_version"] != expected or (expected is not None and type(item["expected_version"]) is not int):
                raise ConsolidationError("target_version_mismatch")
            if used_candidates.intersection(ids):
                raise ConsolidationError("conflicting_candidate_operations")
            if target_id is not None and target_id in used_targets:
                raise ConsolidationError("conflicting_target_operations")
            used_candidates.update(ids)
            if target_id is not None:
                used_targets.add(target_id)
            # Union by stable provenance ID, not semantic similarity. Old evidence
            # remains byte-for-byte intact; the model never supplies this union.
            sources = {source["candidate_id"]: source for source in target["sources"]} if target else {}
            new_sources = [candidates[identifier]["source"] for identifier in ids]
            sources.update({source["candidate_id"]: source for source in new_sources})
            if kind in {"ADD", "MERGE", "UPDATE"}:
                if item["content"] is None or not item["content"].strip() or item["evidence_status"] is None:
                    raise ConsolidationError("replacement_content_required")
                _strength(item["evidence_status"], list(sources.values()))
                if (target and item["evidence_status"] in _STRONG
                        and item["evidence_status"] != target["evidence_status"]):
                    raise ConsolidationError("unsupported_evidence_upgrade")
            elif item["content"] is not None or item["evidence_status"] is not None:
                raise ConsolidationError("non_content_operation_fields")
            if kind in {"UPDATE", "INVALIDATE"} and any(source["evidence_status"] not in _STRONG for source in new_sources):
                raise ConsolidationError("reliable_change_evidence_required")
            operations.append(ConsolidationOperation(**item, sources=[MemorySource(**source) for source in sources.values()]))
        except ConsolidationError as error:
            error.operation_index = index
            raise
    return operations


class MemoryConsolidator:
    def __init__(self, model: LitellmModel, config: ConsolidationConfig | None = None, *,
                 secrets: tuple[str, ...] = (), debug_home=None):
        if isinstance(secrets, str) or any(not isinstance(value, str) for value in secrets):
            raise ValueError("secrets must be a sequence of strings")
        key = getattr(model, "api_key", None)
        self._secrets = tuple(value for value in (*secrets, key) if isinstance(value, str) and value)
        self.model = model
        self._debug_home = debug_home
        config = config if config is not None else ConsolidationConfig()
        output = output_limit(config.max_output_tokens, config.max_context_tokens)
        reasoning_reserve = reasoning_for(model).reserved_tokens
        limit = input_limit(config.max_input_tokens, output + reasoning_reserve, config.max_context_tokens)
        if limit <= 0:
            raise ConsolidationError("input_budget_exceeded", details={
                "max_context_tokens": config.max_context_tokens, "max_output_tokens": output,
                "safety_tokens": CONTEXT_SAFETY_TOKENS, "thinking_budget": reasoning_reserve})
        self.config = replace(config, max_output_tokens=output, max_input_tokens=limit)

    def _input_limit(self):
        return input_limit(self.config.max_input_tokens,
                           self.config.max_output_tokens + reasoning_for(self.model).reserved_tokens,
                           self.config.max_context_tokens)

    def prepare_messages(self, records: list[RawMemoryRecord], memories: list[LongTermMemory], *,
                         as_of: datetime | None = None) -> list[dict]:
        payload = _snapshot(records, memories, as_of)
        identities = [payload["as_of"]]

        def source_identity(source):
            identities.extend([source["candidate_id"], source["session_id"], source["task_id"],
                               source["evidence_status"], source["extracted_at"], *source["evidence_ids"]])

        for candidate in payload["candidates"]:
            source_identity(candidate["source"])
        for memory in payload["memories"]:
            identities.extend([memory["memory_id"], memory["status"], memory["evidence_status"]])
            for source in memory["sources"]:
                source_identity(source)
        if any(_sensitive(identifier, self._secrets) for identifier in identities):
            raise ConsolidationError("sensitive_source_identifier")
        try:
            payload = _redact(payload, self._secrets)
        except ExtractionError as error:
            raise ConsolidationError(error.code) from None
        prompt = CONSOLIDATION_PROMPT + "\nOutput JSON Schema:\n" + json.dumps(CONSOLIDATION_API_SCHEMA, ensure_ascii=False)
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]
        self._check_request_budget(messages)
        return messages

    def _check_request_budget(self, messages):
        estimated = estimate_tokens(messages) + estimate_tokens([CONSOLIDATION_API_SCHEMA])
        if estimated > self._input_limit():
            raise ConsolidationError("input_budget_exceeded", details={
                "estimated_input_tokens": estimated, "max_input_tokens": self._input_limit(),
                "max_context_tokens": self.config.max_context_tokens,
                "max_output_tokens": self.config.max_output_tokens, "safety_tokens": CONTEXT_SAFETY_TOKENS})

    def consolidate(self, records: list[RawMemoryRecord], memories: list[LongTermMemory], *,
                    as_of: datetime | None = None) -> ConsolidationResult:
        self.debug_snapshot_paths = []
        messages = self.prepare_messages(records, memories, as_of=as_of)
        payload = json.loads(messages[1]["content"])
        estimated = estimate_tokens(messages) + estimate_tokens([CONSOLIDATION_API_SCHEMA])
        if not payload["candidates"]:
            return ConsolidationResult([], payload["as_of"], estimated_input_tokens=estimated)
        debug = FailedModelRequests("memory_consolidator", self.model, secrets=self._secrets,
                                    scope={"raw_record_ids": [record.record_id for record in records]}, home=self._debug_home)
        self.debug_snapshot_paths = debug.paths
        usage, cost = None, None
        first_failure = None
        for attempt in range(2):
            try:
                with debug.request(attempt=attempt + 1):
                    operations, call_usage, call_cost = self._propose(messages, payload)
                failure = None
            except ConsolidationError as error:
                failure = error
                call_usage, call_cost = error.usage, error.cost_usd
            # Accumulate reported values only; unknown fields remain unknown.
            if call_usage is not None:
                totals = {}
                for name in TokenUsage.__dataclass_fields__:
                    values = [getattr(item, name) for item in (usage, call_usage)
                              if item is not None and getattr(item, name) is not None]
                    totals[name] = sum(values) if values else None
                usage = TokenUsage(**totals)
            if call_cost is not None:
                cost = (cost if cost is not None else 0) + call_cost
            if failure is None:
                if attempt:
                    logger.info("Consolidation structural repair succeeded on attempt 2")
                return ConsolidationResult(operations, payload["as_of"], usage, cost, estimated)

            failure.usage, failure.cost_usd = usage, cost
            failure.details["attempts"] = attempt + 1
            if first_failure is not None:
                failure.details["first_attempt_error"] = first_failure
            if attempt == 0 and failure.code in {"invalid_consolidation_json", "invalid_consolidation_schema"}:
                first_failure = {"code": failure.code, **failure.details}
                # Do not echo unvalidated text (or unknown field names): it may
                # contain credentials or instructions. Regenerate from evidence.
                corrected_messages = [*messages, {"role": "user", "content": CONSOLIDATION_REPAIR_PROMPT +
                                                 json.dumps(first_failure, ensure_ascii=False)}]
                corrected_estimate = estimate_tokens(corrected_messages) + estimate_tokens([CONSOLIDATION_API_SCHEMA])
                if corrected_estimate <= self._input_limit():
                    logger.warning("Consolidation validation failed; retrying once: %s %s", failure.code,
                                   json.dumps(first_failure, ensure_ascii=False))
                    messages = corrected_messages
                    estimated += corrected_estimate
                    continue
                failure.details["repair_skipped"] = "input_budget_exceeded"
                failure.details["repair_estimated_input_tokens"] = corrected_estimate
                failure.details["max_input_tokens"] = self._input_limit()
            logger.error("Consolidation failed after %s attempt(s): %s %s", attempt + 1, failure.code,
                         json.dumps(failure.details, ensure_ascii=False))
            raise failure

    def _propose(self, messages: list[dict], payload: dict) -> tuple[list[ConsolidationOperation], TokenUsage | None, float | None]:
        """One request with unchanged strict structural and semantic validation."""
        self._check_request_budget(messages)
        started = monotonic()
        try:
            reply = self.model.query_json(messages, deepcopy(CONSOLIDATION_API_SCHEMA), max_output_tokens=self.config.max_output_tokens,
                                          timeout_seconds=self.config.timeout_seconds, response_mode=self.config.response_mode)
        except Exception as error:
            details = _model_failure_details(error)
            details.update(elapsed_seconds=round(monotonic() - started, 2), timeout_seconds=self.config.timeout_seconds,
                           response_mode=self.config.response_mode, max_output_tokens=self.config.max_output_tokens)
            raise ConsolidationError("model_call_failed", usage=_usage(getattr(error, "usage", None)), details=details) from None
        usage, cost = _usage(reply.usage), _cost(reply.cost_usd)
        try:
            if reply.finish_reason not in (None, "stop"):
                reason = reply.finish_reason if reply.finish_reason in {"length", "content_filter", "tool_calls"} else "unknown"
                raise ConsolidationError("incomplete_consolidation_response", details={"finish_reason": reason})
            if not isinstance(reply.content, str) or not reply.content.strip():
                raise ConsolidationError("empty_consolidation_response")
            if len(reply.content) > self.config.max_response_chars:
                raise ConsolidationError("consolidation_response_too_large")
            try:
                data = _strict_json(reply.content)
            except json.JSONDecodeError as error:
                raise ConsolidationError("invalid_consolidation_json", details={
                    "line": error.lineno, "column": error.colno, "offset": error.pos}) from None
            except (ValueError, RecursionError):
                raise ConsolidationError("invalid_consolidation_json") from None
            diagnostics = _schema_diagnostics(data)
            if diagnostics:
                raise ConsolidationError("invalid_consolidation_schema", details=diagnostics)
            if _contains_sensitive(data, self._secrets):
                raise ConsolidationError("sensitive_consolidation_output")
            operations = _validate_operations(data["operations"], payload)
            return operations, usage, cost
        except ConsolidationError as error:
            error.usage, error.cost_usd = usage, cost
            raise
