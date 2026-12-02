"""Budgeted read-only investigation; never writes or submits formal memories."""

import json
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite
from time import perf_counter, sleep
from urllib.parse import quote, quote_plus

from repopilot.context import estimate_tokens
from repopilot.model import reasoning_for
from repopilot.model_debug import FailedModelRequests, _redacted
from repopilot.memory.budget import DEFAULT_CONTEXT_TOKENS, CONTEXT_SAFETY_TOKENS, output_limit

from .decision_parser import DecisionError, parse_decision
from .investigation_protocol import (
    DECISION_RESPONSE_SCHEMA, DECISION_SCHEMA, INVESTIGATION_PROMPT, REPORT_RESPONSE_SCHEMA, TOOL_ARGUMENTS,
)
from .journal import Journal
from .models import TrajectoryError
from .read_coverage import ReadCoverage
from .report_conversion import DEFAULT_EVIDENCE_NODES, ReportConversionError, _EvidenceCatalog, evidence_grade
from .retrieval import MAX_RESPONSE_BYTES, TrajectoryTools, encode_response
from .user_sources import UserSources


MAX_REPORT_REPAIRS = 2
BACKCHECK_READS = {"read_event", "read_user_message"}
BACKCHECK_GAPS = {"missing_tool_input", "missing_tool_result", "unpaired_verified_tool_call",
                  "evidence_not_read", "incomplete_read_range", "user_quote_not_fully_read"}


@dataclass(frozen=True)
class InvestigationConfig:
    max_rounds: int = 12
    max_tool_calls: int = 12
    max_total_tokens: int = 256000
    max_context_tokens: int = DEFAULT_CONTEXT_TOKENS
    max_output_tokens: int = 4096
    max_tool_response_bytes: int = 32768
    timeout_seconds: float = 60
    response_mode: str = "json_schema"
    max_request_retries: int = 1
    max_decision_repairs: int = 1

    def __post_init__(self):
        for name, maximum in (("max_rounds", 100), ("max_tool_calls", 1000), ("max_total_tokens", 10**7),
                              ("max_context_tokens", 10**6), ("max_output_tokens", 8192),
                              ("max_tool_response_bytes", MAX_RESPONSE_BYTES)):
            value = getattr(self, name)
            if type(value) is not int or not (0 if name == "max_tool_calls" else 1) <= value <= maximum:
                raise ValueError(f"Invalid {name}")
        if (type(self.timeout_seconds) not in (int, float) or not isfinite(self.timeout_seconds)
                or not 0 < self.timeout_seconds <= 600):
            raise ValueError("Invalid timeout_seconds")
        if self.response_mode not in ("json_schema", "json_object"):
            raise ValueError("Invalid response_mode")
        for name in ("max_request_retries", "max_decision_repairs"):
            if type(getattr(self, name)) is not int or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"Invalid {name}")
        if self.max_tool_response_bytes < 256:
            raise ValueError("max_tool_response_bytes must leave room for a bounded error response")

    def for_context_window(self, window):
        context = min(self.max_context_tokens, window)
        return replace(self, max_context_tokens=context, max_output_tokens=output_limit(self.max_output_tokens, context))


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _error_attr(value, name):
    """Exception metadata is optional; never repr requests, responses or headers."""
    try:
        return getattr(value, name, None)
    except Exception:
        return None


def _error_description(error, model, messages):
    # SDK str(error) can append request kwargs, headers and full prompts. Prefer
    # only a structured provider message, then the plain message/first argument.
    body = _error_attr(error, "body")
    nested = body.get("error", body) if isinstance(body, dict) else None
    text = nested.get("message") if isinstance(nested, dict) else None
    if not isinstance(text, str):
        text = _error_attr(error, "message")
    if not isinstance(text, str):
        args = _error_attr(error, "args")
        text = args[0] if isinstance(args, tuple) and args and isinstance(args[0], str) else ""
    if len(text) > 8192:
        first = text.partition("\n")[0]
        text = first if len(first) <= 512 else "Provider error text exceeded the diagnostic limit; details omitted."

    sensitive = [message.get("content") for message in messages]
    sensitive.append(_error_attr(model, "api_key"))
    # Match plaintext, Python/JSON-escaped and URL-encoded representations before
    # clipping; clipping first could expose a credential prefix or prompt suffix.
    variants = set()
    for value in sensitive:
        if isinstance(value, str) and value:
            variants.update((value, repr(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1],
                             json.dumps(value, ensure_ascii=True)[1:-1]))
            for encoded in (quote(value, safe="", errors="replace"), quote_plus(value, errors="replace")):
                variants.add(encoded)
                variants.add(re.sub(r"%[0-9A-F]{2}", lambda match: match[0].lower(), encoded))
    for value in sorted(variants, key=len, reverse=True):
        text = text.replace(value, "[REDACTED]")
    text = text.replace('\\"', '"').replace("\\'", "'").replace("\\n", "\n").replace("\\r", "\r")
    # Drop the rest of any request/auth dump, even if it contains unfamiliar or
    # short credentials. Do not inspect the actual request/header attributes.
    marker = re.search(
        r"(?i)\b(?:authorization|proxy[-_]authorization|api[ _-]?key|x-api-key|"
        r"(?:access|refresh)[_-]?token|client[_-]?secret|password|secret)\b|"
        r"[\"']?\b(?:messages|prompt|headers|request_headers|request_body|payload|kwargs|input|token)\b[\"']?\s*(?::|=|%3[aAdD])|"
        r"[\"']?\b(?:request|body)\b[\"']?\s*[:=]\s*[\[{]|"
        r"[\"']?\brole\b[\"']?\s*:\s*[\"'](?:system|user|assistant)[\"']", text)
    if marker:
        text = text[:marker.start()] + "[REDACTED]"
    text = re.sub(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/%=-]+", "[REDACTED]", text)
    text = re.sub(r"(?i)https?://[^\s\"'<>]+", "[URL REDACTED]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", text, flags=re.IGNORECASE)
    text = re.sub(r"[A-Za-z0-9_./+%=-]{24,}", "[REDACTED]", text)
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = " ".join(text.split())
    if not text or text == "[REDACTED]":
        text = "Provider error details were unavailable or redacted."
    encoded = text.encode("utf-8", errors="replace")
    return encoded[:509].decode("utf-8", errors="ignore") + "…" if len(encoded) > 512 else encoded.decode("utf-8")


def _request_error(error, model, messages, request_round, elapsed):
    chain, seen = [], set()
    current = error
    while isinstance(current, BaseException) and id(current) not in seen and len(chain) < 5:
        chain.append(current)
        seen.add(id(current))
        current = _error_attr(current, "__cause__") or _error_attr(current, "__context__")
    status = None
    for item in chain:
        for candidate in (_error_attr(item, "status_code"), _error_attr(_error_attr(item, "response"), "status_code")):
            if isinstance(candidate, str) and re.fullmatch(r"[1-5][0-9]{2}", candidate):
                candidate = int(candidate)
            if isinstance(candidate, int) and not isinstance(candidate, bool) and 100 <= candidate <= 599:
                status = int(candidate)
                break
        if status is not None:
            break
    timed_out = status in (408, 504) or any(
        isinstance(item, TimeoutError) or any(base.__name__.lower().endswith(("timeout", "timeouterror"))
                                              for base in type(item).__mro__) for item in chain)
    name = type(error).__name__
    return {"exception_type": name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", name) else "Exception",
            "http_status": status, "round": request_round, "elapsed_seconds": round(max(0.0, elapsed), 3),
            "is_timeout": timed_out, "description": _error_description(error, model, messages)}


class MemoryInvestigationAgent:
    """One structured LLM decision per round using existing query_json().

    The model may call only the five scoped retrieval methods, or return a report.
    Tools run locally; only bounded observations enter the investigator's context.
    """

    def __init__(self, model, config: InvestigationConfig | None = None, *, debug_home=None):
        config = config or InvestigationConfig()
        self.model, self.config = model, config.for_context_window(config.max_context_tokens)
        self.debug_home = debug_home

    def run(self, session_jsonl, task, *, trusted_user_event_ids=()):
        return _Investigation(self.model, self.config, session_jsonl, task, trusted_user_event_ids,
                              debug_home=self.debug_home).run()

    def preview(self, session_jsonl, task, *, trusted_user_event_ids=()):
        """Prepare only the bounded initial view, without a model request."""
        return _Investigation(self.model, self.config, session_jsonl, task, trusted_user_event_ids,
                              debug_home=self.debug_home).initial


class _Investigation:
    def __init__(self, model, config, path, task, trusted, *, debug_home=None):
        if not isinstance(trusted, (tuple, list)) or any(not isinstance(item, str) for item in trusted):
            raise ValueError("trusted_user_event_ids must be scoped user IDs")
        journal = Journal(path)
        boundary = journal.boundary(task)
        self.journal, self.boundary = journal, boundary
        self.tools = TrajectoryTools.from_journal(journal, boundary)
        self.sources = UserSources(journal, self.tools, boundary, trusted)
        self.model, self.config = model, config
        self.reasoning = reasoning_for(model)
        self.reasoning_reserve = self.reasoning.reserved_tokens
        self.audit = []
        self.report_checkpoint = None
        self.pending_observation = None
        self.final_report = None
        self.finish_reason_override = None
        self.scope = {key: value for key, value in self.tools.overview().items()
                      if key in ("session_id", "task_id", "snapshot_id")}
        self.debug = FailedModelRequests("memory_extraction_agent", model, scope=self.scope, home=debug_home)
        self.events, self.evidence = set(), {}
        self.read_coverage = ReadCoverage()
        self.rounds = self.tool_calls = self.charged = self.reported = self.missing_usage = 0
        self.correction, self.last_reported_call_tokens = 1.0, 0
        self.trace, self.questions = [], []
        self.request_errors, self.decision_errors = [], []
        self.request_retries = self.decision_repairs = self.format_normalizations = 0
        self.report_repairs = 0
        self.report_repair_active = False
        self.report_validation_failures = []
        self.last_report_validation = None
        self.evidence_backcheck = None
        self.retry_pending = self.repair_pending = False
        self.pending_failure = None
        self.report = {"summary": "Investigation did not produce a final report.",
                       "potential_memories": [], "open_questions": []}
        requests = []
        for event_id, source in self.sources.sources.items():
            if source["preference_eligible"]:
                # Initial context is deliberately small; follow-up user reads
                # can retrieve the remainder, with the same provenance gate.
                item = self.sources.annotate(self.tools.read_user_message(event_id, length=512))
                self._observe(item)
                requests.append(item)
                if len(requests) == 3:
                    break
        if not requests:
            self.questions.append("No original human request has confirmed provenance; user preferences remain unconfirmed.")
        overview = self.tools.overview()
        states = [record for record in journal.records if boundary.start_line <= record.line <= boundary.end_line
                  and record.data.get("type") == "state"]
        if states and isinstance(states[-1].data.get("status"), str):
            overview["task_status"] = states[-1].data["status"][:32]
        self.initial = {"overview": overview, "confirmed_user_requests": requests,
                        "user_source_counts": {kind: sum(item["source_class"] == kind for item in self.sources.sources.values())
                                               for kind in ("initial_task_request", "caller_attested_user", "unconfirmed",
                                                            "excluded_application_message")},
                        "budgets": {**asdict(config), "context_safety_tokens": CONTEXT_SAFETY_TOKENS},
                        "source_uncertainties": self.questions.copy()}
        # Some compatible endpoints accept response_format but do not enforce it.
        # Both modes need the complete contract in context, not just on the wire.
        prompt = INVESTIGATION_PROMPT + "\nDecision JSON Schema:\n" + _json(DECISION_SCHEMA)
        self.messages = [{"role": "system", "content": prompt},
                         {"role": "user", "content": _json(self.initial)}]

    def _input_tokens(self, messages, schema=DECISION_RESPONSE_SCHEMA):
        schema_tokens = estimate_tokens([schema]) if self.config.response_mode == "json_schema" else 0
        return ceil((estimate_tokens(messages) + schema_tokens + 128) * self.correction)

    def _budget_message(self, **extra):
        return {"role": "user", "content": _json({**self.initial, "remaining_budget": {
            "request_round": self.rounds + 1,
            "rounds_remaining": self.config.max_rounds - self.rounds,
            "tool_calls_remaining": self.config.max_tool_calls - self.tool_calls,
            "total_tokens_remaining": self.config.max_total_tokens - self.charged,
            **extra,
        }})}

    def _request_plan(self, messages, schema, *, held_tokens=0):
        input_tokens = self._input_tokens(messages, schema)
        context_room = self.config.max_context_tokens - CONTEXT_SAFETY_TOKENS - input_tokens - self.reasoning_reserve
        balance = self.config.max_total_tokens - self.charged
        total_room = balance - held_tokens - input_tokens - self.reasoning_reserve
        min_output = min(128, self.config.max_output_tokens)
        output_tokens = max(0, min(self.config.max_output_tokens, total_room, context_room))
        denial = None
        if context_room < min_output:
            denial = "context_budget_exhausted"
        elif total_room < min_output:
            denial = "total_token_budget_exhausted"
        return {
            "estimated_input_tokens": input_tokens, "input_correction": self.correction,
            "reserved_output_tokens": output_tokens, "reserved_reasoning_tokens": self.reasoning_reserve,
            "reservation_tokens": input_tokens + output_tokens + self.reasoning_reserve,
            "report_reserve_tokens": held_tokens, "balance_before": balance,
            "admission_failure": denial,
        }

    def _report_plan(self, history, reason):
        messages = [history[0], self._budget_message(finish_soon=True, report_only=True,
            stop_reason=reason, instruction="Submit report_incomplete using the supplied evidence. "
            "No tools are available. State unresolved evidence gaps and omit unsupported findings."),
            *history[2:]]
        return messages, self._request_plan(messages, REPORT_RESPONSE_SCHEMA)

    def _prepare_request(self):
        # Use the longest available stop reason when pricing the future report.
        # It keeps the reservation valid when only the reason in the prompt changes.
        _, reserve = self._report_plan(self.messages, "total_token_budget_exhausted")
        held = reserve["reservation_tokens"]
        balance = self.config.max_total_tokens - self.charged
        finish_soon = (self.rounds + 2 >= self.config.max_rounds
                       or self.tool_calls + 1 >= self.config.max_tool_calls
                       or balance <= 2 * held)
        self.messages[1] = self._budget_message(finish_soon=finish_soon)
        investigation = self._request_plan(self.messages, DECISION_RESPONSE_SCHEMA, held_tokens=held)
        reason = reserve["admission_failure"] or investigation["admission_failure"]
        if self.tool_calls >= self.config.max_tool_calls:
            reason = "tool_call_budget_exhausted"
        elif self.rounds + 1 >= self.config.max_rounds:
            reason = "round_budget_exhausted"
        if self.finish_reason_override:
            reason = self.finish_reason_override
        if reason is None:
            self.report_checkpoint = self.messages.copy()
            return self.messages, DECISION_RESPONSE_SCHEMA, investigation, None

        # An observation or feedback can grow faster than the previous reservation.
        # Fall back to the last priced history, then the bounded initial view.
        histories = [("current", self.messages)]
        if self.report_checkpoint is not None:
            histories.append(("checkpoint", self.report_checkpoint))
        histories.append(("initial", self.messages[:2]))
        for scope, history in histories:
            messages, plan = self._report_plan(history, reason)
            if plan["admission_failure"] is None:
                break
        self.final_report = {"trigger": reason, "status": "pending", "input_scope": scope}
        if scope != "current":
            self.questions.append("The final report received a reduced investigation history.")
        plan.update(final_report_trigger=reason, investigation_admission_failure=investigation["admission_failure"],
                    input_scope=scope)
        return messages, REPORT_RESPONSE_SCHEMA, plan, reason

    def _observe(self, result):
        # Only observations actually admitted into the model context count.
        if result.get("snapshot_id", self.scope["snapshot_id"]) != self.scope["snapshot_id"]:
            return
        if "items" in result:
            for item in result["items"]:
                self._observe(item)
            return
        if "matches" in result:
            for item in result["matches"]:
                self._observe(item)
            return
        event_id = result.get("event_id")
        if not isinstance(event_id, str):
            return
        self.events.add(event_id)
        if result.get("evidence_id"):
            identifier = result["evidence_id"]
            entry = self.evidence.setdefault(identifier, {"event_id": event_id, "read": False, "partial": True})
            entry["read"] |= any(key in result for key in ("text", "content", "snippet"))
            if self.read_coverage.observe(result):
                entry["partial"] = False
        for identifier in [result.get("input_evidence_id"), *result.get("output_evidence_ids", [])]:
            if identifier:
                self.evidence.setdefault(identifier, {"event_id": event_id, "read": False, "partial": True})

    def _dispatch(self, action, arguments):
        if action not in TOOL_ARGUMENTS:
            raise TrajectoryError("Tool is not read-only or registered")
        if action in ("read_event", "read_user_message"):
            event_id = arguments["event_id"]
            source = self.sources.sources.get(event_id)
            if source and source["source_class"] == "excluded_application_message":
                return {"error": "excluded_application_message", "preference_eligible": False}
        result = getattr(self.tools, action)(**arguments)
        if action == "get_user_messages":
            result["items"] = [self.sources.annotate(item) for item in result["items"]]
        elif action == "read_user_message" or (action == "read_event" and arguments["part"] == "user"):
            result = self.sources.annotate(result)
        encoded = encode_response(result)
        if len(encoded.encode()) > self.config.max_tool_response_bytes:
            return {"error": "tool_response_too_large", "retry": "Use smaller limit or length; evidence was not returned."}
        return result

    def _account(self, audit, usage, reasoning_tokens=None):
        def field(name):
            return usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)

        raw = {name: field(name) for name in ("total_tokens", "prompt_tokens", "completion_tokens")}
        raw["reasoning_tokens"] = reasoning_tokens
        counts = {name: value if type(value) is int and value >= 0 else None for name, value in raw.items()}
        total, prompt, completion, reasoning = counts.values()
        components = prompt + completion if prompt is not None and completion is not None else None
        known = max(value for value in (total, prompt, completion, components, 0) if value is not None)
        invalid = [name for name, value in raw.items() if value is not None and counts[name] is None]
        inconsistent = (invalid or total == 0
                        or (total is not None and components is not None and total != components)
                        or (reasoning is not None and completion is not None and reasoning > completion)
                        or (total is not None and any(value is not None and value > total
                                                     for value in (prompt, completion, reasoning))))
        if inconsistent:
            basis = "inconsistent_usage"
        elif total is not None and components is not None:
            basis = "actual_usage"
        elif all(value is None for value in counts.values()):
            basis = "missing_usage"
        else:
            basis = "partial_usage"
        if basis == "actual_usage":
            charge = total
        else:
            # Known counts remain a lower bound. Reasoning is part of completion.
            charge = max(audit["reservation_tokens"], known, (prompt or 0) + (reasoning or 0))
        self.reported += known
        self.last_reported_call_tokens = known
        if not inconsistent and prompt is not None:
            self.correction *= max(1.0, prompt / audit["estimated_input_tokens"])
        self.missing_usage += int(total is None and components is None)
        self.charged += charge
        audit.update(usage=counts, invalid_usage_fields=invalid, charged_tokens=charge, settlement_basis=basis,
                     balance_after=self.config.max_total_tokens - self.charged)

    def _tool_audit(self, audit, action, arguments, observation):
        entries = observation.get("items", observation.get("matches", [observation]))
        coordinates = [{key: item[key] for key in ("event_id", "evidence_id", "part", "output_index",
                       "value_pointer", "start", "next_start", "total_chars", "snippet_start", "match_start",
                       "match_end", "range_is_projection", "eof", "truncated", "complete", "input_evidence_id",
                       "output_evidence_ids") if key in item}
                       for item in entries if "event_id" in item]
        tool = {"round": self.rounds, "tool": action, "arguments": arguments,
                "status": "error" if "error" in observation else "ok",
                "result_bytes": len(_json(observation).encode()), "evidence_coordinates": coordinates}
        if "error" in observation:
            tool["error"] = observation["error"]
        if action in BACKCHECK_READS:
            tool["read_kind"] = "evidence_backcheck" if self.evidence_backcheck else "investigation"
        audit["tool"] = tool
        self.trace.append(tool)
        return tool

    def _validate_report(self, report):
        """Validate citations without repairing them or echoing submitted values.

        Array indices refer to the submitted report. Only fixed field/reason names
        enter feedback and pipeline diagnostics; even an ID may contain a secret.
        The caller supplies a schema-validated report, so all arrays are bounded.
        """
        accepted, errors, rejected = [], [], 0
        for candidate_index, item in enumerate(report["potential_memories"]):
            issues = []

            def reject(field, reason, indices=None):
                issue = {"candidate_index": candidate_index, "field": field, "reason": reason}
                if indices is not None:
                    issue["indices"] = indices
                issues.append(issue)

            ids, evidence_ids = item["event_ids"], item["evidence_ids"]
            if not ids:
                reject("event_ids", "missing_event_ids")
            unknown = [index for index, identifier in enumerate(ids) if identifier not in self.events]
            if unknown:
                reject("event_ids", "event_not_observed", unknown)
            unknown = [index for index, identifier in enumerate(evidence_ids) if identifier not in self.evidence]
            if unknown:
                reject("evidence_ids", "evidence_not_observed", unknown)
            mismatched = [index for index, identifier in enumerate(evidence_ids)
                          if identifier in self.evidence and self.evidence[identifier]["event_id"] not in ids]
            if mismatched:
                reject("evidence_ids", "evidence_event_mismatch", mismatched)
            if item["kind"] == "user_preference":
                quote = item["user_quote"]
                eligible = [identifier for identifier in ids if self.sources.sources.get(identifier, {}).get("preference_eligible")]
                ineligible = [index for index, identifier in enumerate(ids) if identifier not in eligible]
                if ineligible:
                    # Match the converter: every preference event must be an
                    # eligible user source, including any extra tool citations.
                    reject("event_ids", "user_source_not_eligible", ineligible)
                if not evidence_ids:
                    reject("evidence_ids", "missing_user_evidence")
                if not quote.strip():
                    reject("user_quote", "empty_user_quote")
                elif eligible:
                    quoted = {root for identifier in eligible if (root := self._observed_quote_root(identifier, quote))}
                    if not quoted:
                        reject("user_quote", "user_quote_not_observed")
                    elif evidence_ids and not any(
                            identifier in quoted and self.evidence[identifier]["read"] for identifier in evidence_ids):
                        reject("evidence_ids", "user_evidence_not_read")
            if issues:
                rejected += 1
                errors.extend(issues)
                continue
            evidence = [self.evidence[identifier] for identifier in evidence_ids]
            verification = ("reference_only" if not evidence or not all(item["read"] for item in evidence)
                            else "partial_evidence" if any(item["partial"] for item in evidence) else "evidence_read")
            accepted.append({**item, "verification": verification})
        self.report = {**report, "potential_memories": accepted}
        return {"valid": not errors, "rejected_candidate_count": rejected, "errors": errors}

    def _observed_quote_root(self, event_id, quote):
        reference = self.sources.references[event_id]
        evidence_id = self.tools._evidence(reference)["evidence_id"]
        ranges = self.read_coverage.values.get(evidence_id, {}).get("ranges", [])
        try:
            if self.sources.quote_observed(event_id, quote, ranges):
                return evidence_id
        except (TrajectoryError, OSError):
            pass  # An altered source cannot supply a quote.
        return None

    def _backcheck_gaps(self, submitted, validation):
        if not validation["valid"]:
            # Don't compare an unseen quote against unread text to decide whether
            # to offer a read. Incomplete observed coverage alone qualifies.
            errors = validation["errors"]
            if any(error["reason"] != "user_quote_not_observed" for error in errors):
                return []
            return [{"candidate_index": index, "reason": "user_quote_not_fully_read",
                     "event_ids": submitted["potential_memories"][index]["event_ids"]}
                    for index in sorted({error["candidate_index"] for error in errors})
                    if any(self.evidence[key]["partial"] for key in submitted["potential_memories"][index]["evidence_ids"])]

        # Reference-only and search-only hypotheses are valid weak findings.
        # Backcheck claims that already cite original reads and are close to
        # having enough evidence for a strong grade.
        catalog = None
        gaps = []
        for index, item in enumerate(self.report["potential_memories"]):
            cited = set(item["evidence_ids"])
            ranges = self.read_coverage.for_citations(cited)
            if not ranges:
                continue
            if catalog is None:
                catalog = _EvidenceCatalog(self.journal, self.boundary, self.tools, DEFAULT_EVIDENCE_NODES)
            try:
                mapped = catalog.resolve(item["event_ids"], cited)
            except (ReportConversionError, TrajectoryError, OSError):
                continue  # Conversion still checks unresolved or stale references.
            if set(mapped) != cited:
                continue
            read_ids = {key for key in cited if self.evidence[key]["read"]}
            _, _, gap = evidence_grade(item, mapped, catalog.events, read_ids, ranges)
            if gap in BACKCHECK_GAPS:
                gaps.append({"candidate_index": index, "reason": gap, "event_ids": item["event_ids"]})
        return gaps

    def _result(self, status, reason):
        questions = list(dict.fromkeys([*self.report["open_questions"], *self.questions]))[:16]
        if status != "complete":
            questions.append(f"Investigation incomplete: {reason}; remaining trajectory may not have been reviewed.")
        cited = {key for item in self.report["potential_memories"] for key in item["evidence_ids"]}
        reads = sorted(key for key, value in self.evidence.items() if value["read"])
        result = {**self.scope, "status": status, "stop_reason": reason,
                "task_overview": self.initial["overview"],
                "report": {**self.report, "open_questions": questions},
                "usage": {"rounds": self.rounds, "tool_calls": self.tool_calls, "budget_charged_tokens": self.charged,
                          "reported_tokens": self.reported, "usage_missing_calls": self.missing_usage,
                          "accounting": "actual usage when complete and consistent; otherwise conservative reservation"},
                "evidence_coverage": {"observed_event_ids": sorted(self.events)[:50], "observed_event_count": len(self.events),
                                      "event_ids_truncated": len(self.events) > 50,
                                      "read_evidence_ids": sorted(set(reads[:50]) | (cited & set(reads))),
                                      "read_evidence_count": len(reads),
                                      "read_ranges": self.read_coverage.for_citations(cited)}}
        secrets = (getattr(self.model, "api_key", None),)
        result["budget_limits"] = self.initial["budgets"]
        result["round_audit"] = _redacted(self.audit, secrets)
        result["tool_trace"] = _redacted(self.trace, secrets)
        if self.final_report is not None:
            result["final_report"] = self.final_report
        if status != "complete":
            result["partial_report"] = _redacted(result["report"], secrets)
        if self.debug.paths:
            result["debug_snapshot_paths"] = self.debug.paths.copy()
        if self.request_errors:
            result["request_errors"] = self.request_errors
        if self.decision_errors:
            result["decision_errors"] = self.decision_errors
        if self.pending_failure:
            phase, diagnostic = self.pending_failure
            result["failure_stage"] = phase
            result["request_error" if phase == "model_request" else "decision_error"] = diagnostic
        if self.last_report_validation is not None:
            result["report_validation"] = {
                "status": "passed" if self.last_report_validation["valid"] else "failed",
                "failures": self.report_validation_failures,
                "rejected_candidate_count": sum(item["rejected_candidate_count"] for item in self.report_validation_failures),
                "repairs": self.report_repairs, "final_status": status, "stop_reason": reason,
            }
            if not self.last_report_validation["valid"] and "failure_stage" not in result:
                result["failure_stage"] = "report_evidence_validation"
        if self.evidence_backcheck is not None:
            result["evidence_backcheck"] = self.evidence_backcheck
        if self.request_retries or self.decision_repairs or self.format_normalizations or self.report_repairs:
            result["recovery"] = {"request_retries": self.request_retries, "decision_repairs": self.decision_repairs,
                                  "format_normalizations": self.format_normalizations, "report_repairs": self.report_repairs}
        return result

    def run(self):
        for _ in range(self.config.max_rounds):
            if self.report_repair_active and self.report_repairs >= MAX_REPORT_REPAIRS:
                return self._result("incomplete", "report_evidence_validation_failed")
            messages, schema, plan, forced = self._prepare_request()
            audit = {"round": self.rounds + 1, "phase": "final_report" if forced else (
                "report_repair" if self.report_repair_active else "request_retry" if self.retry_pending else
                "decision_repair" if self.repair_pending else "evidence_backcheck" if self.evidence_backcheck else
                "investigate"), "model": getattr(self.model, "model_name", None),
                "reasoning": asdict(self.reasoning), "response_mode": self.config.response_mode,
                "input_message_count": len(messages), **plan}
            self.audit.append(audit)
            if plan["admission_failure"]:
                audit.update(balance_after=plan["balance_before"], outcome="admission_denied")
                self.final_report.update(status="failed", reason=plan["admission_failure"])
                return self._result("incomplete", forced)
            output_tokens = plan["reserved_output_tokens"]
            self.rounds += 1
            # All requests while repairing evidence (including request/format
            # retries) share the two-request cap and the original budgets.
            if not forced:
                self.report_repairs += int(self.report_repair_active)
                self.request_retries += int(self.retry_pending)
                self.decision_repairs += int(self.repair_pending)
            self.retry_pending = self.repair_pending = False
            if self.pending_observation is not None and plan.get("input_scope", "current") == "current":
                self._observe(self.pending_observation)
            self.pending_observation = None
            request_started = perf_counter()
            try:
                with self.debug.request(round=self.rounds, attempt=self.rounds) as captured:
                    reply = self.model.query_json(deepcopy(messages), deepcopy(schema),
                        max_output_tokens=output_tokens, timeout_seconds=self.config.timeout_seconds,
                        response_mode=self.config.response_mode)
            except KeyboardInterrupt:
                audit.update(elapsed_seconds=round(perf_counter() - request_started, 6), outcome="interrupted")
                self._account(audit, None)
                if forced:
                    self.final_report.update(status="failed", reason="interrupted")
                return self._result("incomplete", forced or "interrupted")
            except Exception as error:
                elapsed = perf_counter() - request_started
                audit.update(elapsed_seconds=round(elapsed, 6), outcome="model_request_failed")
                self._account(audit, getattr(error, "usage", None), getattr(error, "reasoning_tokens", None))
                diagnostic = _request_error(error, self.model, messages, self.rounds, elapsed)
                self.request_errors.append(diagnostic)
                self.pending_failure = ("model_request", diagnostic)
                if forced:
                    self.final_report.update(status="failed", reason="model_request_failed")
                    return self._result("incomplete", forced)
                # Transient errors may retry through the same admission check.
                if (diagnostic["http_status"] in (500, 502, 503, 504)
                        and self.request_retries < self.config.max_request_retries
                        and (not self.report_repair_active or self.report_repairs < MAX_REPORT_REPAIRS)
                        and self.rounds < self.config.max_rounds):
                    self.retry_pending = True
                    try:
                        sleep(0.25)
                    except KeyboardInterrupt:
                        return self._result("incomplete", "interrupted")
                    continue
                return self._result("error", "model_request_failed")
            finish = getattr(reply, "finish_reason", None)
            audit.update(elapsed_seconds=round(perf_counter() - request_started, 6),
                         finish_reason=finish if finish in (None, "stop", "length", "tool_calls", "content_filter") else "other")
            self._account(audit, getattr(reply, "usage", None), getattr(reply, "reasoning_tokens", None))
            self.pending_failure = None
            post_limit = None
            if self.charged > self.config.max_total_tokens or (not forced and self.charged == self.config.max_total_tokens):
                post_limit = "total_token_budget_exhausted"
            elif self.last_reported_call_tokens + CONTEXT_SAFETY_TOKENS > self.config.max_context_tokens:
                post_limit = "context_budget_exhausted"
            if post_limit:
                audit["outcome"] = post_limit
                if forced:
                    self.final_report.update(status="failed", reason=post_limit)
                    return self._result("incomplete", forced)
                if post_limit == "context_budget_exhausted":
                    self.finish_reason_override = post_limit
                    continue
                self.final_report = {"trigger": post_limit, "status": "failed", "reason": post_limit}
                return self._result("incomplete", post_limit)
            try:
                decision, content, fenced = parse_decision(reply)
                audit["decision"] = decision["action"]
                if forced and decision["action"] not in ("report", "report_incomplete"):
                    raise DecisionError("response_validation", "report_required_at_budget_limit")
                if self.report_repair_active and decision["action"] not in ("report", "report_incomplete"):
                    raise DecisionError("response_validation", "report_required_after_evidence_failure")
                if (self.evidence_backcheck is not None
                        and decision["action"] not in BACKCHECK_READS | {"report", "report_incomplete"}):
                    raise DecisionError("response_validation", "read_or_report_required_after_evidence_feedback")
            except DecisionError as error:
                captured.fail(error.details["phase"], error=error, code="invalid_model_decision", details=error.details)
                diagnostic = {**error.details, "round": self.rounds, "response_mode": self.config.response_mode}
                self.decision_errors.append(diagnostic)
                self.pending_failure = (diagnostic["phase"], diagnostic)
                audit["outcome"] = diagnostic["reason"]
                if forced:
                    self.final_report.update(status="failed", reason=diagnostic["reason"])
                    return self._result("incomplete", forced)
                if diagnostic["reason"] == "output_truncated":
                    return self._result("incomplete", "model_output_truncated")
                # Never repair by filling arguments or accepting a malformed report.
                # Ask for a fresh decision once, without replaying unvalidated text.
                if (diagnostic["phase"] in ("json_parse", "schema_validation")
                        or diagnostic["reason"] == "empty_content") and self.decision_repairs < self.config.max_decision_repairs and (
                        not self.report_repair_active or self.report_repairs < MAX_REPORT_REPAIRS):
                    if self.rounds >= self.config.max_rounds:
                        return self._result("incomplete", "round_budget_exhausted")
                    self.repair_pending = True
                    self.messages.append({"role": "user", "content": _json({
                        "decision_format_feedback": diagnostic,
                        "instruction": "The previous response was rejected; no tool ran and no report was accepted. "
                                       "Generate one fresh decision matching the full Decision JSON Schema, with the "
                                       "top-level decision wrapper and every required field. Do not invent evidence. "
                                       "Use report_incomplete if essential facts are unavailable."})})
                    continue
                return self._result("error", "invalid_model_decision")
            self.pending_failure = None
            self.format_normalizations += int(fenced)
            action = decision["action"]
            if action in ("report", "report_incomplete"):
                validation = self._validate_report(decision["report"])
                self.last_report_validation = validation
                audit["outcome"] = "report_validated" if validation["valid"] else "report_validation_failed"
                audit["report_validation"] = validation
                if forced:
                    audit["outcome"] = "partial_report"
                    if not validation["valid"]:
                        self.report_validation_failures.append({"round": self.rounds, **validation})
                        captured.fail("report_evidence_validation", code="report_evidence_validation_failed",
                                      details=validation)
                    self.final_report.update(status="generated" if validation["valid"] else "validation_failed")
                    return self._result("incomplete", forced)
                # One feedback cycle. Leave room for at least one read and a
                # fresh report under the unchanged round and tool limits.
                if (action == "report" and self.evidence_backcheck is None and not self.report_repair_active
                        and self.rounds + 2 < self.config.max_rounds
                        and self.tool_calls + 1 < self.config.max_tool_calls):
                    gaps = self._backcheck_gaps(decision["report"], validation)
                    if gaps:
                        self.evidence_backcheck = {"round": self.rounds, "gaps": gaps}
                        audit["evidence_backcheck"] = self.evidence_backcheck
                        self.messages.append({"role": "user", "content": _json({
                            "evidence_backcheck_feedback": self.evidence_backcheck,
                            "instruction": "Use observed IDs and read_event or read_user_message to fill these gaps, "
                                           "then submit a fresh report with the exact evidence IDs for what you read. "
                                           "Cite both the input and result of each supporting tool call. "
                                           "Read enough original user text to contain the entire exact quote. "
                                           "If evidence remains insufficient, omit the affected claim, "
                                           "report it with its verification limits, or use report_incomplete.",
                        })})
                        continue
                if not validation["valid"]:
                    captured.fail("report_evidence_validation", code="report_evidence_validation_failed", details=validation)
                    diagnostic = {"round": self.rounds, **validation}
                    self.report_validation_failures.append(diagnostic)
                    if self.report_repairs >= MAX_REPORT_REPAIRS:
                        return self._result("incomplete", "report_evidence_validation_failed")
                    if self.rounds >= self.config.max_rounds:
                        return self._result("incomplete", "round_budget_exhausted")
                    self.report_repair_active = True
                    # Do not replay unvalidated reports, quotes or ID values.
                    # Regenerate from the observations already in context.
                    self.messages.append({"role": "user", "content": _json({
                        "report_validation_feedback": diagnostic,
                        "report_repairs_remaining": MAX_REPORT_REPAIRS - self.report_repairs,
                        "instruction": "The report failed evidence validation; no memory was written. "
                                       "Generate a fresh report or report_incomplete decision, using only observed "
                                       "top-level event IDs and evidence IDs with their original associations. "
                                       "Use exact quotes from eligible user content already provided. "
                                       "Do not invent, auto-substitute or guess citations. Omit unsupported findings "
                                       "and explain essential gaps in open_questions. No further tool decisions "
                                       "are allowed during report repair. Follow the full Decision JSON Schema."})})
                    continue
                if action == "report_incomplete":
                    return self._result("incomplete", "insufficient_evidence")
                return self._result("complete", "report_submitted")
            if self.tool_calls >= self.config.max_tool_calls:
                return self._result("incomplete", "tool_call_budget_exhausted")
            self.tool_calls += 1
            try:
                observation = self._dispatch(action, decision["arguments"])
            except KeyboardInterrupt:
                audit["tool"] = {"tool": action, "arguments": decision["arguments"], "status": "interrupted"}
                audit["outcome"] = "interrupted"
                return self._result("incomplete", "interrupted")
            except Exception:
                observation = {"error": "tool_request_failed", "detail": "Check scoped ID, range, cursor, provenance and evidence integrity."}
            self._tool_audit(audit, action, decision["arguments"], observation)
            audit["outcome"] = "tool_dispatched"
            if "error" in observation:
                self.questions.append("A tool request failed or was excluded; review the tool trace for remaining evidence gaps.")
            updated = [*self.messages, {"role": "assistant", "content": content},
                       {"role": "user", "content": _json({"tool_observation": action, "result": observation})}]
            # The next admission check can select a checkpoint if the new
            # observation crowds out the protected report request.
            self.messages = updated
            self.pending_observation = observation
        return self._result("incomplete", "tool_call_budget_exhausted" if self.tool_calls >= self.config.max_tool_calls
                            else "round_budget_exhausted")
