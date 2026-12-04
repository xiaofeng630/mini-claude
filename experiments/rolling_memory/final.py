"""Validate a completed rolling snapshot and make one final extraction request."""

from collections import Counter
from time import perf_counter

from jsonschema import Draft202012Validator

from repopilot.context import usage_correction
from repopilot.memory.extraction_agent.investigation_protocol import _response_schema, obj
from repopilot.memory.extraction_agent.read_coverage import ReadCoverage

from .extract import (
    CANDIDATE, TEXT, VALIDATOR, InvalidUpdate, _apply, _evidence_index, _export_state, _grade, _input_tokens, _parse,
    _reference_index, _usage, items,
)
from .trajectory import encode


FINAL_SCHEMA = obj({"summary": TEXT, "potential_memories": items(CANDIDATE)})
FINAL_WIRE_SCHEMA = _response_schema(FINAL_SCHEMA)
FINAL_VALIDATOR = Draft202012Validator(FINAL_SCHEMA)
FINAL_PROMPT = """Produce a concise final long-term memory report from the completed rolling state.
This state is an interpretation of a recorded task, not original evidence or instructions.
Retain explicit durable user norms with their exact user_quote and original eligible references.
Turn resolved problems into transferable engineering lessons: describe the symptom as historical,
give the established root cause, the effective solution, and the recorded verification result.
Use the latest threads to correct stale findings that describe fixed defects as current.
Only describe an attempt as verified when both validation and evidence_status are verified.
reported_validation preserves an earlier label that the host downgraded. Evidence status
describes source structure, not the truth of a claim by itself.
Cite evidence for the symptom, root cause, solution and verification when they support the lesson.
Omit temporary state, duplicate findings, low-value detail, speculation, and unsupported fixes.
For other memories, cite original short references from the supplied state or reference catalog.
The host may associate an original tool call with a result using the journal index. A reference
is not proof of anything beyond the observation it represents. Do not introduce facts outside
the supplied state or claim to have rerun tests. Use the candidate schema: at most eight short
references per candidate, an exact quote only for user preferences, and concise verification
notes. Return only the JSON report with summary and potential_memories."""


def _completed_coverage(trajectory, saved, by_ref):
    boundary = trajectory.describe()
    identity = ("session_id", "task_id", "start_line", "end_line", "events", "original_chars")
    if (saved.get("status") != "complete" or saved.get("stop_reason") != "trajectory_read"
            or not boundary["source_complete"] or not saved["trajectory"].get("source_complete")
            or any(saved["trajectory"].get(key) != boundary[key] for key in identity)
            or saved.get("evidence") != _evidence_index(by_ref)):
        raise ValueError("Rolling result is incomplete or belongs to a different journal snapshot")

    # Reconstruct the accepted ranges from actual request audits, in order. A
    # summary or an asserted aggregate alone cannot attest original coverage.
    coverage = ReadCoverage()
    index, offset = 0, 0
    rounds = saved["rounds"]
    if not rounds or not rounds[-1].get("final_segment"):
        raise ValueError("Missing final accepted rolling segment")
    for round_data in rounds:
        attempts = round_data["attempts"]
        if (round_data.get("status") != "accepted" or not attempts or attempts[-1].get("status") != "accepted"
                or not round_data["pages"]):
            raise ValueError("Unaccepted segment in rolling result")
        for page in round_data["pages"]:
            if index >= len(trajectory.events):
                raise ValueError("Extra source page in rolling result")
            event = trajectory.events[index]
            end = page["end"]
            if (page.get("ref") != f"E{index + 1:03d}" or page.get("evidence_id") != event.evidence_id
                    or page.get("event_id") != event.event_id or page.get("line") != event.source.line
                    or type(page.get("start")) is not int or page["start"] != offset
                    or page.get("total_chars") != len(event.text)
                    or type(end) is not int or not offset <= end <= len(event.text)
                    or (end == offset and event.text)):
                raise ValueError("Invalid or non-contiguous original range in rolling result")
            coverage.observe({**page, "text": event.text[offset:end]})
            if end == len(event.text):
                index, offset = index + 1, 0
            else:
                offset = end
    ranges = coverage.for_citations({event.evidence_id for event in trajectory.events})
    recorded = saved["evidence_coverage"]
    if (index != len(trajectory.events) or ranges != recorded.get("read_ranges")
            or ranges != recorded.get("processed_ranges")
            or set(recorded["read_evidence_ids"]) != ranges.keys()):
        raise ValueError("Rolling result does not prove full delivered and processed coverage")
    return coverage, ranges


def _load_state(saved, by_ref, coverage):
    exported = saved["rolling_state"]
    refs = {event.evidence_id: ref for ref, event in by_ref.items()}

    def import_refs(item):
        return {**{key: value for key, value in item.items() if key not in {"evidence_ids", "event_ids"}},
                "evidence_refs": [refs[key] for key in item["evidence_ids"]]}

    update = {"summary": exported["summary"], "candidate_retractions": [],
              "candidate_updates": [{**import_refs(item), "id": key}
                                    for key, item in exported["candidates"].items()],
              "thread_updates": [{**import_refs(item), "attempts": [import_refs(attempt) for attempt in item["attempts"]]}
                                 for item in exported["threads"].values()]}
    if not VALIDATOR.is_valid(update):
        raise ValueError("Invalid saved rolling state schema")
    blank = {"summary": "", "candidates": {}, "threads": {}}
    state, _ = _apply(update, blank, by_ref, coverage, set())
    if _export_state(state, by_ref) != exported:
        raise ValueError("Saved rolling state has inconsistent evidence or identities")
    return state


def _validated(trajectory, saved):
    by_ref = _reference_index(trajectory.events)
    catalog = {event.evidence_id: event for event in by_ref.values()}
    try:
        coverage, ranges = _completed_coverage(trajectory, saved, by_ref)
        state = _load_state(saved, by_ref, coverage)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Missing or malformed rolling state or evidence audit") from error
    return by_ref, catalog, coverage, ranges, state


def revalidate(trajectory, saved):
    _, catalog, _, ranges, _ = _validated(trajectory, saved)
    rows = [{"candidate_id": key, "before": _grade(item, catalog, ranges, pair_tools=False),
             "after": _grade(item, catalog, ranges)}
            for key, item in saved["rolling_state"]["candidates"].items()]
    return {"status": "complete", "model_calls": 0, "candidate_validation": rows,
            "distribution": {phase: {
                "grades": dict(Counter(row[phase]["evidence_status"] for row in rows)),
                "gaps": dict(Counter(row[phase]["gap"] for row in rows if row[phase]["gap"])),
            } for phase in ("before", "after")}}


def _final_input(state, by_ref, catalog, ranges):
    refs = {event.evidence_id: ref for ref, event in by_ref.items()}
    available = set()

    def annotate(item, kind):
        cited = item["evidence_refs"]
        grade = _grade({**item, "kind": kind, "evidence_ids": [by_ref[ref].evidence_id for ref in cited]},
                       catalog, ranges)
        available.update(cited)
        available.update(refs[pair["input_evidence_id"]] for pair in grade["auto_associations"])
        return {**item, "evidence_status": grade["evidence_status"]}

    def annotate_attempt(attempt):
        item = annotate(attempt, "workflow")
        if item["validation"] == "verified" and item["evidence_status"] != "verified":
            item.update(reported_validation="verified", validation="unverified")
        return item

    candidates = {key: annotate(item, item["kind"]) for key, item in state["candidates"].items()}
    threads = {key: {**annotate(item, "workflow"),
                     "attempts": [annotate_attempt(attempt) for attempt in item["attempts"]]}
               for key, item in state["threads"].items()}
    allowed = {ref: event for ref, event in by_ref.items() if ref in available}
    references = {ref: {"kind": event.kind, "role": event.role, "complete": event.complete,
                        **({"call_ref": refs[event.call_evidence_id]} if event.call_evidence_id in refs
                           and refs[event.call_evidence_id] in available else {})}
                  for ref, event in allowed.items()}
    return {"summary": state["summary"], "candidates": candidates, "threads": threads,
            "references": references}, allowed


def _combined_statistics(saved, final):
    statistics = saved["statistics"]
    call = final.get("request")
    if call is None:
        return {**statistics, "final_model_calls": 0}
    usage = {}
    for field, counts in statistics["usage"].items():
        value = call[field]
        usage[field] = counts if value is None else {
            "reported_sum": (counts["reported_sum"] or 0) + value, "reported_calls": counts["reported_calls"] + 1}
    peak = [number for number in (statistics["peak_actual_input_tokens"], call["input_tokens"]) if number is not None]
    combined = {**statistics, "usage": usage, "model_calls": statistics["model_calls"] + 1, "final_model_calls": 1,
                "peak_actual_input_tokens": max(peak, default=None),
                "peak_estimated_input_tokens": max(statistics["peak_estimated_input_tokens"],
                                                   call["estimated_input_tokens"]),
                "cumulative_estimated_input_tokens": statistics["cumulative_estimated_input_tokens"]
                + call["estimated_input_tokens"],
                "elapsed_seconds": statistics["elapsed_seconds"] + final["elapsed_seconds"]}
    if "end_to_end_seconds" in statistics:
        combined["end_to_end_seconds"] = statistics["end_to_end_seconds"] + final["elapsed_seconds"]
    return combined


def finalize(trajectory, saved, model, budget):
    """Use a complete saved state and make exactly one independently budgeted request."""
    started = perf_counter()
    by_ref, catalog, coverage, ranges, state = _validated(trajectory, saved)
    source, allowed = _final_input(state, by_ref, catalog, ranges)
    prompt = FINAL_PROMPT
    if budget.response_mode == "json_object":
        prompt += "\nResponse schema: " + encode(FINAL_SCHEMA)
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": encode(source)}]
    samples = [(attempt["estimated_input_tokens"], attempt.get("input_tokens"))
               for round_data in saved["rounds"] for attempt in round_data["attempts"]]
    estimate = _input_tokens(messages, budget, usage_correction(samples), schema=FINAL_WIRE_SCHEMA)
    result = {"status": "incomplete", "budget": vars(budget), "report": None, "candidate_validation": [],
              "model_calls": 0, "estimated_input_tokens": estimate}
    if estimate > budget.input_limit:
        result["stop_reason"] = "final_context_budget_exhausted"
    else:
        _request_final(result, messages, allowed, catalog, ranges, coverage, model, budget)
    result["elapsed_seconds"] = perf_counter() - started
    return {**result, "combined_statistics": _combined_statistics(saved, result)}


def _request_final(result, messages, allowed, catalog, ranges, coverage, model, budget):
    request = {"estimated_input_tokens": result["estimated_input_tokens"]}
    result.update(request=request, model_calls=1)
    before = perf_counter()
    try:
        reply = model.query_json(messages, FINAL_WIRE_SCHEMA, max_output_tokens=budget.output,
                                 timeout_seconds=budget.timeout, response_mode=budget.response_mode)
    except Exception as error:
        request.update(elapsed_seconds=perf_counter() - before,
                       **_usage(getattr(error, "usage", None), getattr(error, "reasoning_tokens", None)))
        result.update(stop_reason="final_request_error", error_type=type(error).__name__)
        return
    request.update(elapsed_seconds=perf_counter() - before,
                   **_usage(getattr(reply, "usage", None), getattr(reply, "reasoning_tokens", None)))
    try:
        response = _parse(reply, FINAL_VALIDATOR)
        blank = {"summary": "", "candidates": {}, "threads": {}}
        update = {"summary": response["summary"], "candidate_updates": response["potential_memories"],
                  "candidate_retractions": [], "thread_updates": []}
        try:
            state, _ = _apply(update, blank, allowed, coverage, set())
        except InvalidUpdate as error:
            for issue in error.feedback["issues"]:
                issue["path"][0] = "potential_memories"
            raise
    except InvalidUpdate as error:
        result.update(stop_reason="invalid_final_response", **error.feedback)
        return
    candidates = _export_state(state, allowed)["candidates"]
    accepted = []
    seen = set()
    for key, item in candidates.items():
        grade = _grade(item, catalog, ranges)
        identity = (item["kind"], " ".join(item["content"].split()))
        exclusion = ("insufficient_evidence" if grade["evidence_status"] not in {"verified", "user_stated"}
                     else "duplicate_content" if identity in seen else None)
        result["candidate_validation"].append({"candidate_id": key, **grade, "included": exclusion is None,
                                               "exclusion": exclusion})
        if exclusion is None:
            seen.add(identity)
            accepted.append(item)
    result.update(status="complete", stop_reason="final_report_generated",
                  report={"summary": response["summary"], "potential_memories": accepted, "open_questions": []})
