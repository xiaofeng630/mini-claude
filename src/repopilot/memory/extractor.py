"""Shared memory contracts, diagnostics, redaction and evidence validation.

The Legacy model extractor is retired; these helpers remain shared by the Agent
report converter, Consolidator and persistent memory stores.
"""

import json
import math
import re
from dataclasses import asdict, dataclass, field

import litellm

from repopilot.memory.budget import DEFAULT_CONTEXT_TOKENS
from repopilot.model import TokenUsage


# Shared Raw Memory output contract used by conversion, storage and consolidation.
EXTRACTION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "rollout_summary": {"type": "string", "minLength": 1, "maxLength": 8000},
        "candidates": {"type": "array", "maxItems": 32, "items": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "content": {"type": "string", "minLength": 1, "maxLength": 2000},
                "evidence_ids": {"type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
                                 "items": {"type": "string", "minLength": 1, "maxLength": 2048}},
                "evidence_status": {"type": "string", "enum": ["user_stated", "verified", "inferred", "unverified"]},
            },
            "required": ["content", "evidence_ids", "evidence_status"],
        }},
    },
    "required": ["rollout_summary", "candidates"],
}


# Credential checks are safety checks, never eligibility/value classification.
_SENSITIVE_PATTERNS = tuple(re.compile(pattern, flags) for pattern, flags in (
    (r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}|\bAKIA[A-Z0-9]{16}\b", 0),
    (r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z]+ )*PRIVATE KEY-----|$)", 0),
    (r"\bBearer\s+[A-Za-z0-9._~+/-]{8,}=*", re.I),
    (r"\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd)\b[\s\"'\\]*[:=][\s\"'\\]*[^\s\"',;\\}]{8,}", re.I),
    (r"https?://[^\s/:@]+:[^\s/@]+@", re.I),
))
_ID_FIELDS = {"event_id", "source_event_id", "tool_call_id", "call_event_id", "source_tool_call_event_id",
              "session_id", "task_id", "source_pointer"}
_CREDENTIAL_FIELD = re.compile(r"api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd", re.I)


@dataclass(frozen=True)
class MemoryCandidate:
    content: str
    evidence_ids: list[str]
    evidence_status: str


@dataclass(frozen=True)
class CandidateRejection:
    candidate_index: int
    code: str
    content: str
    evidence_status: str
    evidence_ids: list[str]
    details: dict


@dataclass(frozen=True)
class ExtractionResult:
    rollout_summary: str
    candidates: list[MemoryCandidate]
    usage: TokenUsage | None = None
    cost_usd: float | None = None
    estimated_input_tokens: int | None = None
    rejected_candidates: list[CandidateRejection] = field(default_factory=list)

    @property
    def validation_status(self) -> str:
        if not self.rejected_candidates:
            return "valid"
        return "partial" if self.candidates else "rejected"


@dataclass(frozen=True)
class ExtractionConfig:
    max_output_tokens: int = 4096
    timeout_seconds: float = 60
    response_mode: str = "json_schema"
    max_response_chars: int = 128000
    max_context_tokens: int = field(default=DEFAULT_CONTEXT_TOKENS, kw_only=True)

    def __post_init__(self) -> None:
        for name in ("max_output_tokens", "max_response_chars", "max_context_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (type(self.timeout_seconds) not in (int, float) or not math.isfinite(self.timeout_seconds)
                or self.timeout_seconds <= 0):
            raise ValueError("timeout_seconds must be finite and positive")
        if self.response_mode not in {"json_schema", "json_object"}:
            raise ValueError("Unsupported JSON response mode")


class ExtractionError(ValueError):
    """Safe diagnostic; no raw provider error or model response is attached."""

    def __init__(self, code: str, *, candidate_index: int | None = None, usage: TokenUsage | None = None,
                 cost_usd: float | None = None, details: dict | None = None):
        super().__init__(code)
        self.code = code
        self.candidate_index = candidate_index
        self.usage = usage
        self.cost_usd = cost_usd
        self.details = details if details is not None else {}


def _sensitive(text: str, secrets: tuple[str, ...]) -> bool:
    return any(secret in text for secret in secrets) or any(pattern.search(text) for pattern in _SENSITIVE_PATTERNS)


def _contains_sensitive(value, secrets: tuple[str, ...]) -> bool:
    if isinstance(value, str):
        return _sensitive(value, secrets)
    if isinstance(value, list):
        return any(_contains_sensitive(item, secrets) for item in value)
    if isinstance(value, dict):
        return any(_sensitive(key, secrets) or _contains_sensitive(item, secrets) for key, item in value.items())
    return False


def _redact(value, secrets: tuple[str, ...], field: str = ""):
    if _CREDENTIAL_FIELD.fullmatch(field) and value is not None and value != "":
        return "[REDACTED]"
    if isinstance(value, str):
        if field in _ID_FIELDS:
            if _sensitive(value, secrets):
                raise ExtractionError("sensitive_source_identifier")
            return value
        if field == "content":
            try:
                decoded = _strict_json(value)
            except (ValueError, RecursionError):
                decoded = None
            if isinstance(decoded, (dict, list)):
                clean = _redact(decoded, secrets)
                return value if clean == decoded else json.dumps(clean, ensure_ascii=False, separators=(",", ":"))
        for secret in sorted(set(secrets), key=len, reverse=True):
            value = value.replace(secret, "[REDACTED]")
        for pattern in _SENSITIVE_PATTERNS:
            value = pattern.sub("[REDACTED]", value)
        return value
    if isinstance(value, list):
        return [_redact(item, secrets, field) for item in value]
    if isinstance(value, dict):
        if any(_sensitive(key, secrets) for key in value):
            raise ExtractionError("sensitive_source_field")
        return {key: _redact(item, secrets, key) for key, item in value.items()}
    return value


def _usage(value) -> TokenUsage | None:
    if not isinstance(value, TokenUsage):
        return None
    return TokenUsage(**{key: item if type(item) is int and item >= 0 else None for key, item in asdict(value).items()})


def _cost(value) -> float | None:
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _model_failure_details(error: Exception) -> dict:
    """Allowlisted diagnostics only: provider messages can contain keys/prompts.

    LiteLLM may synthesize status_code, so it is an SDK code, not necessarily an
    HTTP response received from the provider. Timeout/connection types take
    precedence over that code.
    """
    kinds = (
        (litellm.Timeout, "timeout"),
        (litellm.APIConnectionError, "connection_error"),
        (litellm.AuthenticationError, "authentication_error"),
        (litellm.PermissionDeniedError, "permission_denied"),
        (litellm.RateLimitError, "rate_limit"),
        (litellm.ContextWindowExceededError, "context_window_exceeded"),
        (litellm.UnsupportedParamsError, "unsupported_parameters"),
        (litellm.BadRequestError, "invalid_request"),
        (litellm.NotFoundError, "model_or_endpoint_not_found"),
        (litellm.ServiceUnavailableError, "service_unavailable"),
        (litellm.InternalServerError, "provider_server_error"),
        (TimeoutError, "timeout"),
        (ConnectionError, "connection_error"),
    )
    details = {"category": "unknown", "exception_type": "unknown"}
    for error_type, category in kinds:
        if isinstance(error, error_type):
            details.update(category=category, exception_type=error_type.__name__)
            break
    status = getattr(error, "status_code", None)
    if type(status) is int and 100 <= status <= 599:
        details["status_code"] = status
        if details["category"] == "unknown":
            details["category"] = {400: "invalid_request", 401: "authentication_error",
                                   403: "permission_denied", 404: "model_or_endpoint_not_found",
                                   408: "timeout", 429: "rate_limit"}.get(
                                       status, "provider_server_error" if status >= 500 else "unknown")
    hints = {
        "timeout": "Request timed out; check service latency or increase --timeout.",
        "connection_error": "Check endpoint connectivity, proxy, DNS and TLS settings.",
        "authentication_error": "Check the API key in shared model settings.",
        "permission_denied": "Check account permissions for this model and endpoint.",
        "rate_limit": "Check provider quota and request limits; retry later if appropriate.",
        "context_window_exceeded": "Reduce --max-input-tokens or --max-output-tokens.",
        "unsupported_parameters": "Check response-format support; JSON Schema may require --response-mode json_object.",
        "invalid_request": "Check model request limits and response-format support; consider --response-mode json_object.",
        "model_or_endpoint_not_found": "Check the model name and API base in shared settings.",
        "service_unavailable": "Provider service is unavailable; check provider status.",
        "provider_server_error": "Provider or gateway returned an error; check service status.",
        "unknown": "Unclassified model adapter error; raw provider text is withheld for privacy.",
    }
    details["hint"] = hints[details["category"]]
    return details


def _strict_json(text: str):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("non-JSON constant")

    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=constant)


def _validate_evidence(candidate: dict, events: dict[str, dict], truncated: set[str]) -> None:
    ids = candidate["evidence_ids"]
    if any(identifier not in events for identifier in ids):
        raise ExtractionError("unknown_evidence_id", details={"event_ids": [item for item in ids if item not in events]})
    cited = [events[identifier] for identifier in ids]
    if any(not (event["kind"] in {"tool_call", "tool_result"} or
                event["kind"] == "message" and event["role"] in {"user", "assistant"}) for event in cited):
        raise ExtractionError("non_evidence_event")
    status = candidate["evidence_status"]
    if status == "user_stated":
        if any(event["kind"] != "message" or event["role"] != "user" or event["event_id"] in truncated
               or event["content"].startswith(("Invalid response:", "[RepoPilot]"))
               or "\nThe following is a summary of earlier conversation, not a new request." in event["content"]
               for event in cited):
            raise ExtractionError("user_evidence_required")
    elif status == "verified":
        non_tool = [event["event_id"] for event in cited if event["kind"] not in {"tool_call", "tool_result"}]
        if non_tool:
            raise ExtractionError("verified_tool_evidence_required", details={
                "reason": "non_tool_evidence", "event_ids": non_tool})
        shortened = [event["event_id"] for event in cited if event["event_id"] in truncated]
        if shortened:
            raise ExtractionError("verified_tool_evidence_required", details={
                "reason": "truncated_tool_evidence", "event_ids": shortened})
        results = [event for event in cited if event["kind"] == "tool_result"]
        calls = {event["event_id"]: event for event in cited if event["kind"] == "tool_call"}
        matched = set()
        if not results:
            raise ExtractionError("verified_tool_evidence_required", details={"reason": "missing_tool_result"})
        for event in results:
            call = calls.get(event.get("call_event_id"))
            if (call is None or not call.get("tool_call_id") or call.get("tool_call_id") != event.get("tool_call_id")
                    or not call.get("tool_name") or call["tool_name"] != event.get("tool_name")
                    or call["tool_name"] == "finish"):
                raise ExtractionError("unlinked_verified_tool_result", details={"event_id": event["event_id"]})
            try:
                payload = _strict_json(event["content"])
            except (ValueError, TypeError, RecursionError):
                payload = None
            if (not isinstance(payload, dict) or payload.get("output_compacted") or payload.get("output_truncated")
                    or "_rollout_filter" in payload or not (
                        type(payload.get("returncode")) is int or type(payload.get("exit_code")) is int
                        or type(payload.get("is_error")) is bool)):
                raise ExtractionError("unverified_tool_result", details={"event_id": event["event_id"]})
            matched.add(call["event_id"])
        if matched != set(calls):
            raise ExtractionError("unpaired_verified_tool_call", details={"event_ids": sorted(set(calls) - matched)})
