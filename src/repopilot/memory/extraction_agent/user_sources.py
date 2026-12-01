"""Conservative provenance for original requests; unclassified is never proof."""

from dataclasses import asdict

from .journal import Journal, pointer_value, resolve_evidence
from .models import TrajectoryError
from .read_coverage import quote_in_ranges


class UserSources:
    def __init__(self, journal: Journal, tools, boundary, trusted_user_event_ids=()):
        self.sources, self.proof_refs, self.references = {}, {}, {}
        self.path, self.boundary = journal.path, boundary
        self._build(journal, tools, boundary, trusted_user_event_ids)

    def _build(self, journal, tools, boundary, trusted):
        requested = set(trusted)
        selected = [record for record in journal.records if boundary.start_line <= record.line <= boundary.end_line]
        initial = next((record for record in selected if record.data.get("type") == "state"), None)
        request = initial.data.get("current_task") if initial else None
        project = initial.data.get("project_directory") if initial else None
        initial_is_clean = (initial is not None and initial.data.get("status") == "running"
                            and not any(record.data.get("type") in ("model_call", "tool_call")
                                        for record in selected if record.line < initial.line))
        wrappers = {"Task: " + request} if isinstance(request, str) and request.strip() else set()
        if wrappers and isinstance(project, str):
            wrappers.add(f"Project directory: {project}\nTask: {request}")
        offset = 0
        confirmed_initial = False
        while True:
            page = tools.get_user_messages(offset=offset, limit=20)
            for item in page["items"]:
                event_id = item["event_id"]
                data = journal.by_line[item["source_ref"]["line"]].data
                value = pointer_value(data, item["source_ref"]["pointer"])
                hint = item["origin_hint"]
                generated = hint != "unclassified" or (isinstance(value, str)
                    and value.startswith("Invalid response: ") and value.endswith("Give a nonempty answer or call one tool."))
                classification, proof = "unconfirmed", None
                if generated:
                    classification = "excluded_application_message"
                elif event_id in requested:
                    classification = "caller_attested_user"
                elif (not confirmed_initial and initial_is_clean and isinstance(value, str) and value in wrappers
                      and item["source_ref"]["line"] < initial.line):
                    classification = "initial_task_request"
                    confirmed_initial = True
                    proof = journal.reference(initial.line, "/current_task")
                eligible = classification in ("initial_task_request", "caller_attested_user")
                self.sources[event_id] = {"source_class": classification, "preference_eligible": eligible,
                                          "origin_hint": hint}
                if eligible:
                    self.references[event_id] = journal.reference(item["source_ref"]["line"], item["source_ref"]["pointer"])
                if proof:
                    self.proof_refs[event_id] = proof
            if page["next_offset"] is None:
                break
            offset = page["next_offset"]
        if requested - self.sources.keys():
            raise TrajectoryError("Attested user event ID is outside this task or unavailable")
        if any(self.sources[event_id]["source_class"] == "excluded_application_message" for event_id in requested):
            raise TrajectoryError("Application/history messages cannot be attested as new user preferences")

    def quote_observed(self, event_id, quote, ranges):
        if not ranges or event_id not in self.references:
            return False
        text = resolve_evidence(self.path, self.references[event_id], boundary=self.boundary)
        return quote_in_ranges(text, quote, ranges)

    def annotate(self, item):
        if item["event_id"] in self.proof_refs:
            resolve_evidence(self.path, self.proof_refs[item["event_id"]], boundary=self.boundary)
        result = {**item, **self.sources[item["event_id"]]}
        if item["event_id"] in self.proof_refs:
            result["origin_proof"] = {"kind": "initial_state_exact_match",
                                      "source_ref": asdict(self.proof_refs[item["event_id"]])}
        if result["source_class"] == "excluded_application_message":
            result.pop("content", None)
            result["excluded_reason"] = "Application/history content is excluded from new preference evidence"
        return result
