"""Strict, bounded decision parsing with diagnostics that never quote model text."""

import json
import re
from itertools import islice

from jsonschema import Draft202012Validator

from repopilot.memory.extractor import _strict_json

from .investigation_protocol import DECISION_SCHEMA


_VALIDATOR = Draft202012Validator(DECISION_SCHEMA)
_FENCE = re.compile(r"```json[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.DOTALL | re.IGNORECASE)
_BRANCHES = DECISION_SCHEMA["properties"]["decision"]["anyOf"]
_PATH_KEYS = {"decision", "action", "arguments", "report", "summary", "potential_memories", "open_questions",
              "kind", "content", "event_ids", "evidence_ids", "user_quote", "verification_notes",
              "offset", "limit", "query", "fields", "cursor", "case_sensitive", "event_id", "part",
              "output_index", "start", "length", "value_pointer"}


class DecisionError(ValueError):
    def __init__(self, phase, reason, **details):
        super().__init__(reason)
        self.details = {"phase": phase, "reason": reason, **details}


def _schema_issues(data):
    if _VALIDATOR.is_valid(data):
        return []
    errors, prefix = _VALIDATOR.iter_errors(data), []
    # Report the selected branch, rather than six irrelevant anyOf failures.
    if isinstance(data, dict) and set(data) == {"decision"} and isinstance(data["decision"], dict):
        decision = data["decision"]
        for branch in _BRANCHES:
            if decision.get("action") in branch["properties"]["action"]["enum"]:
                errors, prefix = Draft202012Validator(branch).iter_errors(decision), ["decision"]
                break
    issues = []
    for error in islice(errors, 4):
        issue = {"path": [value if type(value) is int or value in _PATH_KEYS else "[field]"
                          for value in [*prefix, *error.path]][:8], "keyword": error.validator}
        if error.validator == "required" and isinstance(error.instance, dict):
            issue["missing_fields"] = [name for name in error.validator_value if name not in error.instance][:10]
        # jsonschema's message/instance/unknown property names can contain secrets.
        issues.append(issue)
    return issues


def parse_decision(reply):
    """Return (validated inner decision, normalized content, was_fenced).

    Only one whole JSON fence is recoverable locally. Never extract a substring,
    supply missing arguments, unwrap a flat decision or reinterpret native tools.
    """
    finish = getattr(reply, "finish_reason", None)
    safe_finish = finish if finish in (None, "stop", "length", "tool_calls", "content_filter") else "other"
    content = getattr(reply, "content", None)
    details = {"finish_reason": safe_finish,
               "content_type": type(content).__name__ if type(content) in (str, dict, list, int, float, bool, type(None)) else "other"}
    if finish not in (None, "stop"):
        raise DecisionError("response_validation", "output_truncated" if finish == "length" else "unexpected_finish_reason",
                            **details)
    if not isinstance(content, str):
        raise DecisionError("response_validation", "invalid_content_type", **details)
    try:
        details["response_bytes"] = len(content.encode("utf-8"))
    except UnicodeError:
        raise DecisionError("response_validation", "invalid_unicode", **details) from None
    if details["response_bytes"] > 16384:
        raise DecisionError("response_validation", "response_too_large", **details)
    body = content.strip()
    if not body:
        raise DecisionError("response_validation", "empty_content", **details)
    fenced = body.startswith("```")
    if fenced:
        match = _FENCE.fullmatch(body)
        if match is None:
            raise DecisionError("json_parse", "invalid_markdown_fence", **details)
        body = match.group(1)
    try:
        data = _strict_json(body)
    except json.JSONDecodeError as error:
        raise DecisionError("json_parse", "json_syntax_error", line=error.lineno, column=error.colno,
                            offset=error.pos, **details) from None
    except (ValueError, RecursionError):
        raise DecisionError("json_parse", "non_strict_json", **details) from None
    try:
        issues = _schema_issues(data)
    except RecursionError:
        raise DecisionError("schema_validation", "nesting_limit", **details) from None
    if issues:
        raise DecisionError("schema_validation", "schema_mismatch", issues=issues, **details)
    # All paths, including a whole fence, pass the FULL local schema above.
    return data["decision"], json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), fenced
