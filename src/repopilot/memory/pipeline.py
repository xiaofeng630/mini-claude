"""Synchronous post-task orchestration of the existing memory components."""

import fcntl
import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

from repopilot.memory.consolidator import ConsolidationConfig, ConsolidationError, MemoryConsolidator
from repopilot.memory.budget import input_limit, output_limit
from repopilot.memory.extractor import ExtractionConfig, ExtractionError
from repopilot.memory.index import MemoryIndex
from repopilot.memory.long_term_store import LongTermMemoryError, LongTermMemoryStore, _memories
from repopilot.memory.pipeline_config import MemoryConfigurationError, MemoryPipelineConfig, load_memory_config, load_memory_context_window
from repopilot.memory.extraction_agent.journal import Journal
from repopilot.memory.extraction_agent.pipeline_adapter import AgentExtractionError, AgentPipelineExtractor
from repopilot.memory.rollout import build_rollouts
from repopilot.model import reasoning_for
from repopilot.session_log import SUCCESSFUL_COMPLETION_REASONS, read_events, replay


logger = logging.getLogger(__name__)


class MemoryPipelineError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass
class MemoryPipelineResult:
    status: str = "running"
    stage: str = "rollout"
    session_id: str | None = None
    task_id: str | None = None
    raw_record_id: str | None = None
    candidate_count: int = 0
    applied_operations: int = 0
    reused: bool = False
    reason: str | None = None
    error_type: str | None = None
    details: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    index_path: str | None = None
    extraction_input: dict = field(default_factory=dict)
    consolidation: dict = field(default_factory=dict)
    extractor_mode: str = "agent"


def pipeline_failure(report: MemoryPipelineResult, error: BaseException) -> MemoryPipelineResult:
    """Keep stage/code diagnostics, never raw provider errors, prompts or keys."""
    report.status = "error"
    report.error_type = type(error).__name__
    if isinstance(error, (MemoryPipelineError, MemoryConfigurationError, AgentExtractionError,
                          ExtractionError, ConsolidationError, LongTermMemoryError)):
        report.reason = error.code
        report.details = getattr(error, "details", {})
        if isinstance(error, ConsolidationError) and report.stage == "consolidate":
            usage = getattr(error, "usage", None)
            report.calls.append({"stage": report.stage, "usage": asdict(usage) if usage else None,
                                 "cost_usd": getattr(error, "cost_usd", None), "failed": True})
    elif isinstance(error, KeyboardInterrupt):
        report.reason = "memory_processing_interrupted"
    else:
        report.reason = "memory_pipeline_failed"
        if isinstance(error, OSError):
            report.details = {"errno": error.errno}
    logger.error("Memory processing failed at %s: %s (%s)", report.stage, report.reason, report.error_type)
    if isinstance(error, MemoryConfigurationError) and report.reason in {
        "legacy_extractor_retired", "legacy_extraction_config_retired",
    }:
        logger.error("%s", report.details["hint"])
    return report


class MemoryPipeline:
    def __init__(self, repo: Path, model, *, max_context_tokens: int | None = None,
                 home: Path | None = None, extraction_config: ExtractionConfig | None = None,
                 consolidation_config: ConsolidationConfig | None = None,
                 extractor_mode: str | None = None, investigation_config=None):
        configured = load_memory_config(home) if extractor_mode is None else MemoryPipelineConfig(extractor_mode)
        if extraction_config is not None:
            raise MemoryConfigurationError("legacy_extraction_config_retired", details={
                "hint": "extraction_config belonged to the retired Legacy Extractor. "
                        "Use investigation_config or memory.agent for Agent extraction budgets.",
            })
        self.extractor_mode = configured.extractor_mode
        self.reasoning = reasoning_for(model)
        self.store = LongTermMemoryStore(repo, home=home)
        self.raw_store = self.store.raw_store
        self.index = MemoryIndex(self.store)
        window = max_context_tokens if max_context_tokens is not None else load_memory_context_window(home)
        consolidation_config = consolidation_config or ConsolidationConfig(timeout_seconds=120)
        consolidation_window = min(window, consolidation_config.max_context_tokens)
        consolidation_config = replace(consolidation_config, max_context_tokens=consolidation_window,
                                       max_output_tokens=output_limit(consolidation_config.max_output_tokens, consolidation_window))
        consolidation_input = input_limit(consolidation_config.max_input_tokens, consolidation_config.max_output_tokens, consolidation_window)
        if consolidation_input <= 0:
            raise MemoryPipelineError("context_window_too_small")
        consolidation_config = replace(consolidation_config, max_input_tokens=consolidation_input)
        agent_config = configured.agent if investigation_config is None else investigation_config
        agent_config = MemoryPipelineConfig("agent", agent_config).agent
        agent_config = agent_config.for_context_window(window)
        self.extractor = AgentPipelineExtractor(model, agent_config, debug_home=home)
        self.consolidator = MemoryConsolidator(model, consolidation_config, debug_home=home)

    def process(self, log: Path, *, task_id: str | None = None) -> MemoryPipelineResult:
        """Serialize post-task processing on the existing journal, without writing it.

        Nonblocking session lock prevents concurrent callers from both extracting
        before Raw publication. A later retry reuses the winning immutable Raw.
        """
        report = MemoryPipelineResult(extractor_mode=self.extractor_mode)
        try:
            with Path(log).open("rb") as stream:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    report.status, report.reason = "skipped", "memory_processing_in_progress"
                    return report
                return self._process(log, task_id=task_id)
        except (Exception, KeyboardInterrupt) as error:
            return pipeline_failure(report, error)

    def _task(self, log, events, task_id):
        """Match legacy/structured IDs by recorded coordinates, never task text."""
        rollouts = build_rollouts(log)
        legacy = next((item for item in rollouts if item.task_id == task_id), None) if task_id else (
            rollouts[-1] if rollouts else None)
        journal = Journal(log) if any(event.get("type") == "task_start" for event in events) else None
        boundaries = journal.tasks() if journal else []
        boundary = next((item for item in boundaries if item.task_id == task_id), None) if task_id else (
            boundaries[-1] if boundaries else None)
        if boundary is None and legacy is not None:
            state_lines = [event.source_line for event in legacy.events if event.kind == "state"]
            boundary = next((item for item in boundaries if state_lines
                             and item.start_line <= state_lines[-1] <= item.end_line), None)
        aliases = set()
        if boundary is not None:
            bounded_legacy = []
            for item in rollouts:
                relevant = [event.source_line for event in item.events
                            if event.kind in ("state", "message", "tool_call", "tool_result")]
                if relevant and all(boundary.start_line <= line <= boundary.end_line for line in relevant):
                    aliases.add(item.task_id)
                    bounded_legacy.append(item)
                elif any(boundary.start_line <= line <= boundary.end_line for line in relevant):
                    # A historical text-split rollout spanning structured tasks
                    # cannot be safely reused as either task's canonical Raw.
                    if self.raw_store.get(boundary.session_id, item.task_id) is not None:
                        raise MemoryPipelineError("ambiguous_legacy_task_identity")
            if legacy is None and bounded_legacy:
                legacy = bounded_legacy[-1]
            aliases.add(boundary.task_id)
        if task_id is not None and legacy is None and boundary is None:
            raise MemoryPipelineError("task_not_found")
        if boundary is None:
            raise MemoryPipelineError("reliable_task_boundary_required")
        selected = journal.rollout(boundary)
        if selected is None:
            raise MemoryPipelineError("task_not_found")
        aliases.add(selected.task_id)
        return selected, boundary, aliases

    def _process(self, log: Path, *, task_id: str | None = None) -> MemoryPipelineResult:
        """Process a successful task. The Agent journals this report after return.

        Existing Raw extraction is immutable and reused. Any receipt for this
        record proves an earlier atomic operation batch committed, including
        valid proposals which intentionally omitted some candidates. Do not ask
        the model to decide those same candidates again. Omitted candidates are
        left unmarked, as required by the Store's acknowledgement policy.
        """
        report = MemoryPipelineResult(extractor_mode=self.extractor_mode)
        try:
            events = read_events(log)
            state = replay(events)
            if not state.get("project_directory") or Path(state["project_directory"]).resolve() != self.store.repo:
                raise MemoryPipelineError("project_mismatch")
            rollout, boundary, aliases = self._task(log, events, task_id)
            report.session_id, report.task_id = rollout.session_id, rollout.task_id
            if boundary is not None:
                report.extraction_input["structured_task_id"] = boundary.task_id
            if rollout.status != "submitted":
                report.status, report.reason = "skipped", "task_not_successful"
                return report
            if rollout.completion_reason not in SUCCESSFUL_COMPLETION_REASONS:
                # Legacy submitted states could come from a truncated reply.
                report.status, report.reason = "skipped", "task_completion_unverified"
                return report

            report.stage = "raw_read"
            existing = [record for alias in sorted(aliases)
                        if (record := self.raw_store.get(rollout.session_id, alias)) is not None]
            if len(existing) > 1:
                raise MemoryPipelineError("conflicting_raw_task_aliases")
            record = existing[0] if existing else None
            report.reused = record is not None
            if record is None:
                converted = self.extractor.extract(log, boundary, report)
                report.stage = "raw_save"
                record = self.raw_store.save(converted.session_id, converted.task_id, converted.extraction,
                                             extracted_at=datetime.fromisoformat(converted.extracted_at))
            report.raw_record_id = record.record_id
            # Historical records retain their original identity and receipts.
            report.task_id = record.task_id
            report.candidate_count = len(record.extraction.candidates)
            if record.extraction.rejected_candidates:
                report.stage = "extract_validation"
                report.warnings.append("extraction_candidates_rejected")
                report.details["rejected_candidate_count"] = len(record.extraction.rejected_candidates)
                if not record.extraction.candidates:
                    raise ExtractionError("all_extraction_candidates_rejected")

            report.stage = "consolidate"
            report.consolidation.update(store_path=str(self.store.path), index_path=str(self.index.path))
            snapshot = self.store.read_snapshot()
            report.consolidation["existing_active_memories"] = sum(
                memory["status"] == "active" for memory in snapshot["memories"])
            receipts = snapshot["processed_candidates"]
            committed = any(f"{record.record_id}:candidate:{index}" in receipts
                            for index in range(len(record.extraction.candidates)))
            journaled = any(event.get("type") == "memory_pipeline" and
                            event.get("record", {}).get("task_id") == record.task_id and
                            event["record"].get("raw_record_id") == record.record_id and
                            event["record"].get("status") == "completed" for event in events)
            if committed:
                # Includes recovery after JSON commit but before Raw marking or
                # index publication. Re-sync/acknowledge without a new LLM call.
                report.stage = "recover"
                recovery = self.store.recover_pending()
                if record.record_id in recovery.raw_mark_errors:
                    report.warnings.append("raw_ack_pending")
                    report.details["raw_ack_error"] = recovery.raw_mark_errors[record.record_id]
            if record.consolidated or committed or journaled:
                report.reused = True
                report.reason = "already_processed"
                report.consolidation["decision"] = "already_processed"
            elif not record.extraction.candidates:
                report.reason = "no_candidates"
                report.consolidation["decision"] = "no_candidates"
            else:
                # Include invalidated entries too: the existing semantic policy
                # can see that old knowledge expired and must not be revived.
                try:
                    proposal = self.consolidator.consolidate([record], _memories(snapshot))
                finally:
                    paths = getattr(self.consolidator, "debug_snapshot_paths", [])
                    if paths:
                        report.consolidation["debug_snapshot_paths"] = paths.copy()
                report.consolidation["decision"] = "operations_proposed" if proposal.operations else "empty_operations"
                # Validated reasons explain SKIP; never log memory bodies or raw model responses.
                report.consolidation["operations"] = [{
                    "operation": operation.operation, "target_memory_id": operation.target_memory_id,
                    "source_candidate_ids": operation.source_candidate_ids, "reason": operation.reason,
                } for operation in proposal.operations]
                handled = {candidate_id for operation in proposal.operations for candidate_id in operation.source_candidate_ids}
                report.consolidation["omitted_candidate_ids"] = [
                    f"{record.record_id}:candidate:{index}" for index in range(len(record.extraction.candidates))
                    if f"{record.record_id}:candidate:{index}" not in handled]
                report.calls.append({"stage": "consolidate", "usage": asdict(proposal.usage) if proposal.usage else None,
                                     "cost_usd": proposal.cost_usd})
                report.stage = "apply"
                applied = self.store.apply(proposal)
                report.applied_operations = applied.applied_operations
                report.consolidation.update(replayed_operations=applied.replayed_operations,
                                            operation_memory_ids=applied.operation_memory_ids,
                                            marked_raw_record_ids=applied.marked_raw_record_ids,
                                            unmarked_raw_record_ids=applied.unmarked_raw_record_ids)
                if record.record_id in applied.raw_mark_errors:
                    report.warnings.append("raw_ack_pending")
                    report.details["raw_ack_error"] = applied.raw_mark_errors[record.record_id]
                if not proposal.operations:
                    report.reason = "no_changes"

            report.stage = "index"
            generated = self.index.generate()
            report.index_path = str(generated.index_path)
            if generated.cleanup_pending:
                report.warnings.append("index_cleanup_pending")
                report.details["cleanup_pending_count"] = len(generated.cleanup_pending)
            report.stage, report.status = "done", "completed"
            if report.warnings:
                logger.warning("Memory processing completed with warnings: %s", ", ".join(report.warnings))
            return report
        except (Exception, KeyboardInterrupt) as error:
            return pipeline_failure(report, error)
        finally:
            if self.reasoning.reasoning_effort is not None or self.reasoning.thinking_budget is not None:
                controls = asdict(self.reasoning)
                for call in report.calls:
                    call.update(controls)
