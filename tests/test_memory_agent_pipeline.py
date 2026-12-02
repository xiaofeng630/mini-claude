"""Agent extraction through real Consolidator/Store/Index in temporary projects."""

import fcntl
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

import repopilot.memory.pipeline as pipeline_module
from repopilot.memory.consolidation_prompt import CONSOLIDATION_API_SCHEMA
from repopilot.memory.extraction_agent.investigation_protocol import DECISION_RESPONSE_SCHEMA, REPORT_RESPONSE_SCHEMA
from repopilot.memory.extraction_agent.report_conversion import InvestigationReportConverter, ReportConversionError
from repopilot.memory.index import MemoryIndex
from repopilot.memory.long_term_store import LongTermMemoryStore
from repopilot.memory.pipeline import MemoryPipeline
from repopilot.memory.pipeline_config import MemoryConfigurationError, load_memory_config
from repopilot.memory.rollout import build_rollouts
from repopilot.model import JsonReply, TokenUsage
from repopilot.session_log import read_session
from repopilot.storage import settings_path
from test_memory_investigator import finding, observation, report as model_report, tool
from memory_test_support import PipelineModel, project, reports, run
from test_trajectory_indexer import Journal


class AgentModel(PipelineModel):
    def __init__(self, *, investigation="preference", mode="ADD", upgrade=False):
        super().__init__(mode=mode)
        self.investigation, self.upgrade = investigation, upgrade

    def query_json(self, messages, schema, **options):
        assert self.log is None or read_session(self.log)["status"] == "submitted"
        if schema in (DECISION_RESPONSE_SCHEMA, REPORT_RESPONSE_SCHEMA):
            initial = json.loads(messages[1]["content"])
            self.json_calls.append(("investigate", deepcopy(initial), options))
            if self.investigation == "failure":
                raise RuntimeError(self.api_key + " must not escape diagnostics")
            if self.investigation in ("index", "mixed", "no_evidence"):
                if initial["remaining_budget"]["request_round"] == 1:
                    decision = tool("list_events")
                else:
                    event = observation(messages)["items"][0]
                    item = finding(event["event_id"], event["input_evidence_id"] if self.investigation != "no_evidence" else None,
                                   content="Architecture: useful but unresolved workflow observation.")
                    decision = model_report(item)
                    if self.investigation == "mixed":
                        decision["decision"]["report"]["potential_memories"].append(finding(
                            event["event_id"], content="Another candidate lacking evidence."))
            elif self.investigation == "empty":
                decision = model_report(summary="Routine task; no durable candidates.")
            else:
                user = initial["confirmed_user_requests"][0]
                text = user["text"].partition("Task: ")[2]
                decision = model_report(finding(user["event_id"], user["evidence_id"], kind="user_preference",
                                                quote=text, content="Architecture: " + text))
                if self.investigation == "incomplete":
                    decision["decision"]["action"] = "report_incomplete"
                    decision["decision"]["report"]["open_questions"] = ["A key result is still unavailable."]
            return JsonReply(json.dumps(decision), TokenUsage(200, 50, 250), "stop", 0.002)
        reply = super().query_json(messages, schema, **options)
        if schema == CONSOLIDATION_API_SCHEMA:
            # The model double preserves source confidence; a test can request
            # an invalid upgrade to exercise the unchanged semantic validator.
            data = json.loads(reply.content)
            payload = json.loads(messages[1]["content"])
            for operation in data["operations"]:
                if operation["operation"] not in ("SKIP", "INVALIDATE"):
                    operation["evidence_status"] = "verified" if self.upgrade else payload["candidates"][0]["source"]["evidence_status"]
            return JsonReply(json.dumps(data), reply.usage, reply.finish_reason, reply.cost_usd)
        return reply


def configure(mode="agent", **agent):
    path = settings_path()
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"memory": {"extractor_mode": mode, "agent": agent}}))


def journal(project, filename="synthetic.jsonl", session="session"):
    source = Journal(project / filename, session=session)
    source.start("t1")
    source.message({"role": "user", "content": "Task: Keep project configuration files in future tasks."})
    source.add("state", status="running", current_task="Keep project configuration files in future tasks.",
               project_directory=str(project), steps=0)
    source.result(source.call(command="cat config.py", step=1), {"returncode": 0, "output": "configuration contents"})
    source.add("state", status="submitted", completion_reason="text_reply",
               current_task="Keep project configuration files in future tasks.",
               project_directory=str(project), steps=1)
    source.write()
    return source


def assert_not_written(project):
    store = LongTermMemoryStore(project)
    assert not store.path.exists() and not store.raw_store.directory.exists() and not MemoryIndex(store).path.exists()


def test_legacy_submitted_journal_is_readable_but_cannot_trigger_offline_extraction(project):
    source = journal(project)
    records = [json.loads(line) for line in source.path.read_text().splitlines()]
    records[-1].pop("completion_reason")
    source.path.write_text("".join(json.dumps(record) + "\n" for record in records))

    saved = read_session(source.path)
    assert saved["status"] == "submitted" and saved["completion_reason"] is None
    model = AgentModel()
    report = MemoryPipeline(project, model).process(source.path)
    assert (report.status, report.reason) == ("skipped", "task_completion_unverified")
    assert model.json_calls == []
    assert_not_written(project)


@pytest.mark.parametrize("failure,after_tool", [("server", False), ("json", False), ("schema", False), ("schema", True)])
def test_live_failure_shapes_survive_pipeline_logging_without_any_memory_write(project, monkeypatch, failure, after_tool):
    configure()
    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", lambda _: None)

    class BrokenModel(AgentModel):
        def query_json(self, messages, schema, **options):
            if schema != DECISION_RESPONSE_SCHEMA:
                pytest.fail("Neither legacy extraction nor consolidation may run after investigation failure")
            self.json_calls.append(("investigate", {}, options))
            if after_tool and len(self.json_calls) == 1:
                return JsonReply(json.dumps(tool("list_events")), TokenUsage(200, 50, 250), "stop")
            if failure == "server":
                error = RuntimeError("InternalServerError; Authorization: Bearer " + self.api_key)
                error.status_code = 500
                raise error
            data = "not JSON " + self.api_key if failure == "json" else json.dumps({
                "action": "report", "summary": self.api_key, "potential_memories": []})
            return JsonReply(data, TokenUsage(200, 50, 250), "stop")

    model, _, coding = run(project, BrokenModel())
    logged = reports(model.log)[-1]
    phase = {"server": "model_request", "json": "json_parse", "schema": "schema_validation"}[failure]
    assert coding.status == "submitted" and logged["status"] == "error" and logged["stage"] == "investigate"
    assert logged["details"]["failure_stage"] == phase
    assert logged["extraction_input"]["investigation"]["failure_stage"] == phase
    assert logged["details"]["usage"]["rounds"] == (3 if after_tool else 2)
    assert logged["details"]["usage"]["tool_calls"] == int(after_tool)
    if failure == "server":
        assert logged["details"]["request_error"]["http_status"] == 500
        assert len(logged["details"]["request_errors"]) == 2
    else:
        assert len(logged["details"]["decision_errors"]) == 2
    assert model.api_key not in json.dumps(logged) and "Authorization" not in json.dumps(logged)
    assert_not_written(project)


def test_recovered_server_failure_runs_consolidator_and_store_only_once(project, monkeypatch):
    configure()
    monkeypatch.setattr("repopilot.memory.extraction_agent.investigator.sleep", lambda _: None)

    class TransientModel(AgentModel):
        failed = False

        def query_json(self, messages, schema, **options):
            if schema == DECISION_RESPONSE_SCHEMA and not self.failed:
                self.failed = True
                self.json_calls.append(("investigate", {}, options))
                error = RuntimeError("InternalServerError")
                error.status_code = 500
                raise error
            return super().query_json(messages, schema, **options)

    model, _, coding = run(project, TransientModel())
    logged = reports(model.log)[-1]
    assert coding.status == "submitted" and logged["status"] == "completed"
    assert [stage for stage, _, _ in model.json_calls] == ["investigate", "investigate", "consolidate"]
    audit = logged["extraction_input"]["investigation"]
    assert audit["recovery"]["request_retries"] == 1 and "request_error" not in audit
    assert len(audit["request_errors"]) == 1
    assert LongTermMemoryStore(project).raw_store.get(logged["session_id"], coding.task_id).consolidated


def test_agent_mode_runs_existing_task_end_hook_adds_and_journals_without_legacy(project, monkeypatch):
    configure()
    assert not hasattr(pipeline_module, "MemoryExtractor")
    model, _, result = run(project, AgentModel(), task="以后这个项目的 CLI 错误提示都使用中文。")
    diagnostic = reports(model.log)[-1]
    assert result.status == "submitted" and diagnostic["status"] == "completed"
    assert diagnostic["extractor_mode"] == "agent" and diagnostic["task_id"] == result.task_id
    assert [stage for stage, _, _ in model.json_calls] == ["investigate", "consolidate"]
    assert diagnostic["calls"][0]["agent_usage"]["reported_tokens"] == 250
    store = LongTermMemoryStore(project)
    raw = store.raw_store.get(diagnostic["session_id"], result.task_id)
    assert raw.consolidated and raw.extraction.candidates[0].evidence_status == "user_stated"
    assert len(list(store.raw_store.directory.glob("*.json"))) == len(store.list_active()) == 1
    assert MemoryIndex(store).path.exists()
    assert store.list_active()[0].sources[0].evidence_ids == raw.extraction.candidates[0].evidence_ids
    conversion = diagnostic["extraction_input"]["conversion"]
    assert conversion["status"] == "converted" and conversion["candidates"][0]["verification"] == "evidence_read"
    assert "Architecture:" not in json.dumps(diagnostic) and model.api_key not in json.dumps(diagnostic)


def test_one_task_requirement_can_be_skipped_despite_user_preference_label(project):
    configure()
    model, _, result = run(project, AgentModel(mode="SKIP"), task="本次只实现项目骨架，不做业务功能。")
    diagnostic = reports(model.log)[-1]
    store = LongTermMemoryStore(project)
    raw = store.raw_store.get(diagnostic["session_id"], result.task_id)
    assert raw.extraction.candidates[0].evidence_status == "user_stated" and raw.consolidated
    assert diagnostic["status"] == "completed" and diagnostic["consolidation"]["operations"][0]["operation"] == "SKIP"
    assert not store.list_active() and not store.read_snapshot()["memories"]
    assert [stage for stage, _, _ in model.json_calls] == ["investigate", "consolidate"]


@pytest.mark.parametrize("mode", ["failure", "incomplete"])
def test_failed_or_incomplete_investigation_never_falls_back_or_writes(project, mode):
    configure()
    model, _, coding = run(project, AgentModel(investigation=mode))
    diagnostic = reports(model.log)[-1]
    expected = "error" if mode == "failure" else "incomplete"
    assert coding.status == read_session(model.log)["status"] == "submitted"
    assert diagnostic["status"] == "error" and diagnostic["stage"] == "investigate"
    assert diagnostic["reason"] == "agent_investigation_" + expected
    assert [stage for stage, _, _ in model.json_calls] == ["investigate"]
    if mode == "failure":
        assert diagnostic["details"]["request_error"]["exception_type"] == "RuntimeError"
    assert model.api_key not in json.dumps(diagnostic)
    assert_not_written(project)


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_report_validation_recovery_is_logged_and_only_valid_reports_reach_raw_store(project, failures):
    configure()

    class ReportRepairModel(AgentModel):
        def query_json(self, messages, schema, **options):
            if schema != DECISION_RESPONSE_SCHEMA:
                return super().query_json(messages, schema, **options)
            initial = json.loads(messages[1]["content"])
            self.json_calls.append(("investigate", deepcopy(initial), options))
            request_round = initial["remaining_budget"]["request_round"]
            if request_round == 1:
                decision = tool("list_events")
            else:
                user = initial["confirmed_user_requests"][0]
                quote = user["text"].partition("Task: ")[2]
                invalid = request_round <= 1 + failures
                decision = model_report(finding(user["event_id"], user["evidence_id"], kind="user_preference",
                    quote=self.api_key if invalid else quote,
                    content=self.api_key if invalid else "Architecture: preserve the current project convention."))
                if request_round > 2:
                    feedback = json.loads(messages[-1]["content"])["report_validation_feedback"]
                    assert feedback["errors"] == [{"candidate_index": 0, "field": "user_quote",
                                                    "reason": "user_quote_not_observed"}]
                    assert self.api_key not in json.dumps(messages)
            return JsonReply(json.dumps(decision), TokenUsage(200, 50, 250), "stop")

    model, _, coding = run(project, ReportRepairModel())
    logged = reports(model.log)[-1]  # Read the actual appended JSONL event.
    assert coding.status == "submitted"
    audit = logged["extraction_input"]["investigation"]
    validation = audit["report_validation"]
    assert validation["repairs"] == min(failures, 2)
    assert validation["rejected_candidate_count"] == failures
    assert len(validation["failures"]) == failures
    assert audit["recovery"]["report_repairs"] == min(failures, 2)
    assert model.api_key not in json.dumps(logged)
    if failures < 3:
        assert logged["status"] == "completed" and validation["final_status"] == "complete"
        assert validation["status"] == "passed" and validation["stop_reason"] == "report_submitted"
        store = LongTermMemoryStore(project)
        raw = store.raw_store.get(logged["session_id"], logged["task_id"])
        assert raw and len(raw.extraction.candidates) == 1
        assert raw.extraction.candidates[0].evidence_status == "user_stated"
        assert len(store.list_active()) == 1
        assert [stage for stage, _, _ in model.json_calls].count("consolidate") == 1
    else:
        assert logged["status"] == "error" and logged["stage"] == "investigate"
        assert validation["status"] == "failed" and validation["final_status"] == "incomplete"
        assert validation["stop_reason"] == "report_evidence_validation_failed"
        assert audit["failure_stage"] == "report_evidence_validation"
        assert not any(stage in ("extract", "consolidate") for stage, _, _ in model.json_calls)
        assert_not_written(project)


@pytest.mark.parametrize("budget,reason", [({"max_rounds": 1}, "round_budget_exhausted"),
    ({"max_tool_calls": 0}, "tool_call_budget_exhausted"), ({"max_total_tokens": 1}, "total_token_budget_exhausted"),
    ({"max_context_tokens": 1}, "context_budget_exhausted")])
def test_agent_budget_failures_remain_incomplete_without_store_effects(project, budget, reason):
    configure(**budget)
    source = journal(project)
    model = AgentModel(investigation="index")
    result = MemoryPipeline(project, model).process(source.path)
    assert result.status == "error" and result.reason == "agent_investigation_incomplete"
    assert result.details["stop_reason"] == reason
    assert not any(stage in ("extract", "consolidate") for stage, _, _ in model.json_calls)
    assert_not_written(project)


def test_forced_partial_report_is_journaled_without_entering_memory(project):
    configure(max_rounds=1)
    class FinalModel(AgentModel):
        def query_json(self, messages, schema, **options):
            reply = super().query_json(messages, schema, **options)
            if schema == REPORT_RESPONSE_SCHEMA:
                model_decision = json.loads(reply.content)
                model_decision["decision"]["report"]["summary"] = "Credential in reply: " + self.api_key
                return JsonReply(json.dumps(model_decision), reply.usage, reply.finish_reason)
            return reply

    model = FinalModel()
    _, _, coding = run(project, model)
    logged = reports(model.log)[-1]
    audit = logged["extraction_input"]["investigation"]
    assert coding.status == "submitted" and logged["status"] == "error"
    assert audit["stop_reason"] == "round_budget_exhausted"
    assert audit["final_report"]["status"] == "generated"
    assert model.api_key not in json.dumps(logged)
    assert "[REDACTED]" in audit["partial_report"]["summary"]
    assert audit["budget_limits"]["max_total_tokens"] == 256000
    assert audit["partial_report"]["potential_memories"][0]["verification"] == "evidence_read"
    assert audit["report_validation"]["status"] == "passed"
    final = audit["round_audit"][0]
    assert final["phase"] == "final_report" and final["decision"] == "report"
    assert final["balance_before"] - final["balance_after"] == final["charged_tokens"] == 250
    assert final["settlement_basis"] == "actual_usage"
    assert "round_audit" not in logged["details"]
    assert [stage for stage, _, _ in model.json_calls] == ["investigate"]
    assert_not_written(project)


@pytest.mark.parametrize("error", [ReportConversionError("bad_evidence"), RuntimeError("PRIVATE_CONVERSION_ERROR")])
def test_conversion_failure_is_isolated_and_never_saved(project, monkeypatch, error):
    configure()
    monkeypatch.setattr(InvestigationReportConverter, "convert", Mock(side_effect=error))
    model, _, coding = run(project, AgentModel())
    diagnostic = reports(model.log)[-1]
    assert coding.status == "submitted" and diagnostic["status"] == "error" and diagnostic["stage"] == "convert"
    assert [stage for stage, _, _ in model.json_calls] == ["investigate"]
    assert "PRIVATE_CONVERSION_ERROR" not in json.dumps(diagnostic)
    assert_not_written(project)


def test_all_candidates_rejected_is_failure_not_empty_success(project):
    source = journal(project)
    model = AgentModel(investigation="no_evidence")
    result = MemoryPipeline(project, model, extractor_mode="agent").process(source.path)
    assert result.status == "error" and result.reason == "agent_conversion_rejected"
    assert result.extraction_input["conversion"]["status"] == "rejected"
    assert_not_written(project)


def test_empty_report_saves_summary_without_calling_consolidator(project):
    configure()
    model, _, coding = run(project, AgentModel(investigation="empty"))
    diagnostic = reports(model.log)[-1]
    store = LongTermMemoryStore(project)
    raw = store.raw_store.get(diagnostic["session_id"], coding.task_id)
    assert diagnostic["status"] == "completed" and diagnostic["reason"] == "no_candidates"
    assert raw.extraction.candidates == [] and raw.extraction.rollout_summary
    assert [stage for stage, _, _ in model.json_calls] == ["investigate"]
    assert not store.path.exists() and not store.list_active() and MemoryIndex(store).path.exists()


@pytest.mark.parametrize("mode", ["index", "mixed"])
def test_reference_only_and_partial_conversion_retain_weak_confidence(project, mode):
    source = journal(project)
    model = AgentModel(investigation=mode)
    result = MemoryPipeline(project, model, extractor_mode="agent").process(source.path)
    assert result.status == "completed" and "agent_candidates_downgraded_or_skipped" in result.warnings
    store = LongTermMemoryStore(project)
    raw = store.raw_store.get("session", "t1")
    assert len(raw.extraction.candidates) == 1 and raw.extraction.candidates[0].evidence_status == "unverified"
    memory, = store.list_active()
    assert memory.evidence_status == memory.sources[0].evidence_status == "unverified"
    audit = result.extraction_input["conversion"]
    assert audit["candidates"][0]["verification"] == "reference_only"
    if mode == "mixed":
        assert audit["counts"]["skipped"] == 1


def test_original_consolidator_rejects_attempt_to_upgrade_unverified_source(project):
    source = journal(project)
    result = MemoryPipeline(project, AgentModel(investigation="index", upgrade=True), extractor_mode="agent").process(source.path)
    assert result.status == "error" and result.stage == "consolidate"
    store = LongTermMemoryStore(project)
    assert store.raw_store.get("session", "t1").extraction.candidates[0].evidence_status == "unverified"
    assert not store.path.exists() and not MemoryIndex(store).path.exists()


@pytest.mark.parametrize("failure", ["consolidate", "index"])
def test_agent_recovers_existing_raw_after_downstream_failure(project, monkeypatch, failure):
    configure()
    model = AgentModel()
    generate = MemoryIndex.generate
    if failure == "consolidate":
        model.fail_at = "consolidate"
    else:
        monkeypatch.setattr(MemoryIndex, "generate", Mock(side_effect=OSError("index failed")))
    model, _, coding = run(project, model)
    first = reports(model.log)[-1]
    assert coding.status == "submitted" and first["status"] == "error" and first["stage"] == failure
    store = LongTermMemoryStore(project)
    raw = store.raw_store.get(first["session_id"], first["task_id"])
    assert raw is not None
    assert bool(store.list_active()) == (failure == "index")
    model.fail_at = None
    monkeypatch.setattr(MemoryIndex, "generate", generate)
    recovered = MemoryPipeline(project, model, extractor_mode="agent").process(model.log)
    assert recovered.status == "completed" and recovered.reused and len(store.list_active()) == 1
    stages = [stage for stage, _, _ in model.json_calls]
    assert stages == ["investigate", "consolidate"] + (["consolidate"] if failure == "consolidate" else [])
    assert len(list(store.raw_store.directory.glob("*.json"))) == 1


def test_agent_requires_structured_boundaries_without_guessing(project):
    source = journal(project)
    source.records.pop(0)
    for record in source.records:
        record.pop("task_id", None)
    source.write()
    model = AgentModel()
    result = MemoryPipeline(project, model, extractor_mode="agent").process(source.path)
    assert result.status == "error" and result.reason == "reliable_task_boundary_required"
    assert model.json_calls == []
    assert_not_written(project)
    assert_not_written(project)


def test_sessions_tasks_and_same_step_ids_remain_isolated(project):
    source = journal(project)
    source.start("t2")
    source.message({"role": "user", "content": "Task: SECOND_TASK_PREF applies in future tasks."})
    source.add("state", status="running", current_task="SECOND_TASK_PREF applies in future tasks.", project_directory=str(project))
    source.result(source.call(step=1), {"returncode": 0, "output": "SECOND_PRIVATE_OUTPUT"})
    source.add("state", status="submitted", completion_reason="text_reply",
               current_task="SECOND_TASK_PREF applies in future tasks.", project_directory=str(project))
    source.write()
    model = AgentModel()
    pipeline = MemoryPipeline(project, model, extractor_mode="agent")
    first = pipeline.process(source.path, task_id="t1")
    assert first.status == "completed" and first.task_id == "t1"
    assert "SECOND_TASK_PREF" not in json.dumps(model.json_calls[0][1])
    assert LongTermMemoryStore(project).raw_store.get("session", "t2") is None
    second = pipeline.process(source.path, task_id="t2")
    assert second.status == "completed" and second.task_id == "t2" and second.raw_record_id != first.raw_record_id
    other_session = journal(project, "another-session.jsonl", "session2")
    third = pipeline.process(other_session.path, task_id="t1")
    assert third.status == "completed" and third.session_id == "session2"
    assert len({first.raw_record_id, second.raw_record_id, third.raw_record_id}) == 3


def test_agent_projects_are_isolated_and_mismatched_log_cannot_be_processed(project):
    other = project.parent / "other-project"
    other.mkdir()
    one, two = journal(project), journal(other)
    model = AgentModel()
    first = MemoryPipeline(project, model, extractor_mode="agent").process(one.path)
    second = MemoryPipeline(other, model, extractor_mode="agent").process(two.path)
    assert first.status == second.status == "completed"
    assert len(LongTermMemoryStore(project).list_active()) == len(LongTermMemoryStore(other).list_active()) == 1
    assert LongTermMemoryStore(project).path != LongTermMemoryStore(other).path
    calls = len(model.json_calls)
    rejected = MemoryPipeline(other, model, extractor_mode="agent").process(one.path)
    assert rejected.reason == "project_mismatch" and len(model.json_calls) == calls


def test_conflicting_legacy_and_structured_raw_records_stop_before_more_model_calls(project):
    model, _, coding = run(project, AgentModel())
    original = reports(model.log)[-1]
    store = LongTermMemoryStore(project)
    raw = store.raw_store.get(original["session_id"], original["task_id"])
    # Emulate conflicting historical records; Pipeline must not choose or merge
    # one arbitrarily, or apply a second operation batch.
    store.raw_store.save(raw.session_id, build_rollouts(model.log)[-1].task_id, raw.extraction)
    before, count = store.path.read_bytes(), len(model.json_calls)
    result = MemoryPipeline(project, model, extractor_mode="agent").process(model.log)
    assert result.status == "error" and result.reason == "conflicting_raw_task_aliases"
    assert len(model.json_calls) == count and store.path.read_bytes() == before


def test_agent_settings_are_forwarded_without_changing_consolidation_options(project):
    configure(max_rounds=4, max_tool_calls=3, timeout_seconds=17, response_mode="json_object")
    model, _, _ = run(project, AgentModel())
    assert reports(model.log)[-1]["status"] == "completed"
    assert model.json_calls[0][2]["timeout_seconds"] == 17
    assert model.json_calls[0][2]["response_mode"] == "json_object"
    assert model.json_calls[0][1]["budgets"]["max_rounds"] == 4
    assert model.json_calls[-1][2]["timeout_seconds"] == 120
    assert model.json_calls[-1][2]["response_mode"] == "json_schema"


def test_session_lock_excludes_concurrent_modes_without_creating_memory_files(project):
    source = journal(project)
    model = AgentModel()
    with source.path.open("rb") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = MemoryPipeline(project, model).process(source.path)
        assert result.status == "skipped" and result.reason == "memory_processing_in_progress"
    assert model.json_calls == []
    assert_not_written(project)
    assert MemoryPipeline(project, model, extractor_mode="agent").process(source.path).status == "completed"


@pytest.mark.parametrize("settings", [None, {}, {"memory": {}}, {"memory": {"agent": {}}},
                                    {"memory": {"extractor_mode": "agent"}}])
def test_missing_and_explicit_settings_always_construct_agent(project, settings):
    if settings is not None:
        settings_path().parent.mkdir(exist_ok=True)
        settings_path().write_text(json.dumps(settings))
    assert load_memory_config().extractor_mode == "agent"
    model, _, coding = run(project, AgentModel())
    assert coding.status == "submitted"
    assert reports(model.log)[-1]["extractor_mode"] == "agent"
    assert [stage for stage, _, _ in model.json_calls] == ["investigate", "consolidate"]


def test_explicit_legacy_is_rejected_with_migration_hint_before_any_memory_write(project, caplog):
    configure("legacy")
    with pytest.raises(MemoryConfigurationError, match="memory.extractor_mode") as caught:
        load_memory_config()
    assert caught.value.code == "legacy_extractor_retired"
    with pytest.raises(MemoryConfigurationError, match="retired"):
        MemoryPipeline(project, AgentModel(), extractor_mode="legacy")
    model, _, coding = run(project, AgentModel())
    diagnostic = reports(model.log)[-1]
    assert coding.status == "submitted" and diagnostic["reason"] == "legacy_extractor_retired"
    assert "agent" in diagnostic["details"]["hint"] and model.json_calls == []
    assert "Set memory.extractor_mode to 'agent'" in caplog.text
    assert_not_written(project)


@pytest.mark.parametrize("memory", [None, [], {"extractor_mode": "unknown"}, {"unknown": 1},
    {"agent": {"max_rounds": 0}}, {"agent": {"unrecognized": 1}}, {"agent": []}])
def test_invalid_configuration_is_isolated_after_coding_success(project, memory):
    settings_path().parent.mkdir(exist_ok=True)
    settings_path().write_text(json.dumps({"memory": memory}))
    model, _, coding = run(project, AgentModel())
    assert coding.status == "submitted" and model.json_calls == []
    assert reports(model.log)[-1]["reason"] == "invalid_memory_configuration"
    assert_not_written(project)


@pytest.mark.parametrize("committed", [False, True])
def test_historical_raw_alias_and_receipts_are_reused_without_investigation(project, committed):
    from repopilot.memory.extractor import ExtractionResult, MemoryCandidate
    source = journal(project)
    legacy = build_rollouts(source.path)[-1]
    store = LongTermMemoryStore(project)
    raw = store.raw_store.save(legacy.session_id, legacy.task_id, ExtractionResult(
        "Historical extraction", [MemoryCandidate("Architecture: preserve project conventions.",
                                                  [legacy.events[0].event_id], "user_stated")]))
    model = AgentModel()
    if committed:
        proposal = MemoryPipeline(project, model).consolidator.consolidate([raw], [])
        store.apply(proposal)
    raw_path = store.raw_store.directory / f"{raw.record_id}.json"
    raw_before = raw_path.read_bytes()
    store_before = store.path.read_bytes() if store.path.exists() else None
    calls_before = len(model.json_calls)
    for selector in (None, "t1", legacy.task_id):
        result = MemoryPipeline(project, model).process(source.path, task_id=selector)
        assert result.status == "completed" and result.reused
        assert result.raw_record_id == raw.record_id and result.task_id == legacy.task_id
    assert [stage for stage, _, _ in model.json_calls[calls_before:]] == ([] if committed else ["consolidate"])
    assert len(list(store.raw_store.directory.glob("*.json"))) == 1
    assert len(store.list_active()) == 1
    if committed:
        assert raw_path.read_bytes() == raw_before and store.path.read_bytes() == store_before
