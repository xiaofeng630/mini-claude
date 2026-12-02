"""Bridge scoped investigation/conversion to the existing post-task Pipeline."""

from collections import Counter

from .investigator import MemoryInvestigationAgent
from .report_conversion import InvestigationReportConverter, ReportConversionError


class AgentExtractionError(ValueError):
    def __init__(self, code, details=None):
        super().__init__(code)
        self.code, self.details = code, details or {}


class AgentPipelineExtractor:
    def __init__(self, model, config, *, debug_home=None):
        self.investigator = MemoryInvestigationAgent(model, config, debug_home=debug_home)
        key = getattr(model, "api_key", None)
        self.converter = InvestigationReportConverter(secrets=(key,) if isinstance(key, str) and key else ())

    def extract(self, log, boundary, report):
        report.stage = "investigate"
        investigation = self.investigator.run(log, boundary)
        diagnostic = {key: investigation[key] for key in ("status", "stop_reason", "usage", "evidence_coverage")}
        for key in ("failure_stage", "request_error", "request_errors", "decision_error", "decision_errors", "recovery",
                    "report_validation", "evidence_backcheck", "debug_snapshot_paths"):
            if key in investigation:
                diagnostic[key] = investigation[key]  # Bounded controller diagnostics.
        report.extraction_input["investigation"] = {
            **diagnostic, "snapshot_id": investigation["snapshot_id"],
            "budget_limits": investigation["budget_limits"], "round_audit": investigation["round_audit"],
        }
        for key in ("final_report", "partial_report"):
            if key in investigation:
                report.extraction_input["investigation"][key] = investigation[key]
        report.calls.append({"stage": "investigate", "usage": None, "cost_usd": None,
                             "agent_usage": investigation["usage"], "failed": investigation["status"] != "complete"})
        if investigation["status"] != "complete":
            raise AgentExtractionError("agent_investigation_" + investigation["status"], diagnostic)
        report.stage = "convert"
        try:
            converted = self.converter.convert(investigation, log, boundary)
        except ReportConversionError as error:
            raise AgentExtractionError("agent_conversion_failed", {"conversion_reason": str(error)}) from None
        # Persist only audit coordinates/statuses in the existing pipeline log,
        # never memory bodies, quoted requests, prompts or large observations.
        audits = []
        for item in converted.candidate_provenance:
            audit = {key: item[key] for key in ("source_index", "candidate_index", "disposition", "reason", "evidence_mapping")}
            if item["finding"] is not None:
                audit.update({key: item["finding"][key] for key in ("event_ids", "evidence_ids", "verification")})
            if "evidence_gap" in item:
                audit["evidence_gap"] = item["evidence_gap"]
            audits.append(audit)
        conversion = {"status": converted.status, "counts": dict(Counter(
            item["disposition"] for item in converted.candidate_provenance)), "candidates": audits}
        report.extraction_input["conversion"] = conversion
        if converted.status not in ("converted", "partial", "empty") or converted.raw_memory is None:
            raise AgentExtractionError("agent_conversion_rejected", {"conversion_status": converted.status})
        if converted.status == "partial":
            report.warnings.append("agent_candidates_downgraded_or_skipped")
        return converted.raw_memory
