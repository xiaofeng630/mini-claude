"""Real component integration with an offline structured-model double."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from repopilot.agent import Agent, RunResult
from repopilot.memory.consolidation_prompt import CONSOLIDATION_API_SCHEMA
from repopilot.memory.extraction_agent.investigator import InvestigationConfig
from repopilot.memory.pipeline_config import MemoryConfigurationError
from repopilot.memory.extractor import ExtractionConfig
from repopilot.memory.index import MemoryIndex
from repopilot.memory.loading import is_memory_context
from repopilot.memory.long_term_store import LongTermMemoryStore
from repopilot.memory.pipeline import MemoryPipeline
from repopilot.memory.raw_store import RawMemoryStore
from repopilot.memory.rollout import build_rollouts
from repopilot.model import JsonReply, TextReply, parse_reply
from repopilot.session_log import read_events, read_session
from memory_test_support import PipelineModel as Model, project, reports, run


@pytest.mark.parametrize("terminal", ["text", "finish"])
def test_successful_task_runs_entire_chain_after_checkpoint_and_updates_index(project, terminal):
    model, _, result = run(project, Model(terminal=terminal))
    report = reports(model.log)[-1]
    assert result.status == read_session(model.log)["status"] == "submitted"
    assert result.summary == "Coding completed" and result.error is None
    assert report["status"] == "completed" and report["stage"] == "done"
    assert report["candidate_count"] == report["applied_operations"] == 1
    assert [stage for stage, _, _ in model.json_calls] == ["investigate", "consolidate"]
    store = LongTermMemoryStore(project)
    raw = store.raw_store.get(report["session_id"], report["task_id"])
    assert raw and raw.consolidated and raw.extraction.rollout_summary
    assert store.list_active()[0].sources[0].evidence_ids == raw.extraction.candidates[0].evidence_ids
    assert Path(report["index_path"]).exists()
    assert "architecture-" in Path(report["index_path"]).read_text()
    assert report["calls"][0]["agent_usage"]["reported_tokens"] == 250
    assert report["calls"][1]["cost_usd"] == 0.002
    assert report["consolidation"]["store_path"] == str(store.path)
    assert report["consolidation"]["operations"][0]["operation"] == "ADD"
    assert report["consolidation"]["marked_raw_record_ids"] == [raw.record_id]
    events = read_events(model.log)
    assert next(i for i, event in enumerate(events) if event.get("status") == "submitted") < next(
        i for i, event in enumerate(events) if event["type"] == "memory_pipeline")
    assert len(build_rollouts(model.log)) == 1


def test_replay_uses_raw_and_durable_receipts_without_repeating_model_calls(project):
    model, _, _ = run(project)
    store = LongTermMemoryStore(project)
    before = store.path.read_bytes()
    index_before = MemoryIndex(store).path.read_bytes()
    report = MemoryPipeline(project, model).process(model.log)
    assert report.status == "completed" and report.reused and report.reason == "already_processed"
    assert len(model.json_calls) == 2 and not report.calls
    assert store.path.read_bytes() == before and MemoryIndex(store).path.read_bytes() == index_before


def test_repeated_task_text_has_distinct_task_ids_and_updates_same_project_memory(project):
    model, agent, _ = run(project, Model(mode="MERGE"), task="Same task text")
    first = reports(model.log)[-1]
    index_before = Path(first["index_path"]).read_text()
    run(project, model, task="Same task text", agent=agent)
    second = reports(model.log)[-1]
    assert first["session_id"] == second["session_id"] and first["task_id"] != second["task_id"]
    store = LongTermMemoryStore(project)
    memories = store.list_active()
    assert len(memories) == 1 and memories[0].version == 2 and len(memories[0].sources) == 2
    assert Path(second["index_path"]).read_text() != index_before
    assert len(model.json_calls) == 4
    assert any(is_memory_context(message) for message in model.inputs[1])
    extracted = model.json_calls[2][1]
    assert extracted["confirmed_user_requests"]
    assert not any(item["text"].startswith("[RepoPilot] Historical memory index")
                   for item in extracted["confirmed_user_requests"])
    assert len(build_rollouts(model.log)) == 2


def test_projects_are_isolated(project):
    other = project.parent / "other" / project.name
    other.mkdir(parents=True)
    first, _, _ = run(project)
    second, _, _ = run(other)
    one, two = LongTermMemoryStore(project), LongTermMemoryStore(other)
    assert one.path != two.path
    assert len(one.list_active()) == len(two.list_active()) == 1
    assert one.list_active()[0].memory_id != two.list_active()[0].memory_id
    assert first.json_calls[1][1]["memories"] == second.json_calls[1][1]["memories"] == []


def test_pipeline_agent_budgets_do_not_change_consolidator_configuration(project):
    pipeline = MemoryPipeline(project, Model(), max_context_tokens=65536,
                              investigation_config=InvestigationConfig(max_output_tokens=8192, timeout_seconds=90))
    assert pipeline.extractor.investigator.config.max_output_tokens == 8192
    assert pipeline.extractor.investigator.config.timeout_seconds == 90
    assert pipeline.consolidator.config.max_output_tokens == 6144
    assert pipeline.consolidator.config.timeout_seconds == 120
    with pytest.raises(MemoryConfigurationError, match="investigation_config") as caught:
        MemoryPipeline(project, Model(), extraction_config=ExtractionConfig())
    assert caught.value.code == "legacy_extraction_config_retired"


def test_invalidation_updates_index_and_expired_entries_remain_visible_to_consolidator(project):
    model, agent, _ = run(project)
    model.mode = "INVALIDATE"
    run(project, model, task="The old project rule no longer applies", agent=agent)
    store = LongTermMemoryStore(project)
    assert not store.list_active()
    assert "暂无有效长期记忆" in MemoryIndex(store).path.read_text()
    model.mode = "NONE"
    run(project, model, task="Inspect current project rules", agent=agent)
    assert model.json_calls[-1][0] == "consolidate"
    assert model.json_calls[-1][1]["memories"][0]["status"] == "invalidated"


@pytest.mark.parametrize("mode,count,reason", [("ADD", 0, "no_candidates"), ("NONE", 1, "no_changes"), ("SKIP", 1, None)])
def test_no_valuable_changes_are_valid_and_summary_only_raw_is_saved(project, mode, count, reason):
    model, _, _ = run(project, Model(mode=mode, candidate_count=count))
    report = reports(model.log)[-1]
    store = LongTermMemoryStore(project)
    assert report["status"] == "completed" and report["reason"] == reason
    raw = store.raw_store.get(report["session_id"], report["task_id"])
    assert raw.extraction.rollout_summary and len(raw.extraction.candidates) == count
    assert not store.list_active() and "暂无有效长期记忆" in Path(report["index_path"]).read_text()
    assert raw.consolidated == (mode == "SKIP")  # Omission/empty arrays are never invented SKIP decisions.
    assert store.path.exists() == (mode == "SKIP")
    diagnostic = report["consolidation"]
    assert diagnostic["existing_active_memories"] == 0
    assert diagnostic["decision"] == {"ADD": "no_candidates", "NONE": "empty_operations", "SKIP": "operations_proposed"}[mode]
    if mode == "SKIP":
        assert diagnostic["operations"][0]["operation"] == "SKIP"
        assert diagnostic["operations"][0]["reason"] == "Supported by task evidence under the stated project scope."
        assert not diagnostic["omitted_candidate_ids"]
    elif mode == "NONE":
        assert diagnostic["operations"] == []
        assert diagnostic["omitted_candidate_ids"] == [f"{raw.record_id}:candidate:0"]
    before = len(model.json_calls)
    assert MemoryPipeline(project, model).process(model.log).status == "completed"
    assert len(model.json_calls) == before


def test_partial_valid_decisions_do_not_duplicate_applied_candidates_or_falsely_mark_omissions(project):
    model, _, _ = run(project, Model(mode="PARTIAL", candidate_count=2))
    report = reports(model.log)[-1]
    store = LongTermMemoryStore(project)
    assert report["status"] == "completed" and len(store.list_active()) == 1
    assert not store.raw_store.get(report["session_id"], report["task_id"]).consolidated
    before = len(model.json_calls)
    assert MemoryPipeline(project, model).process(model.log).status == "completed"
    assert len(model.json_calls) == before and len(store.list_active()) == 1


@pytest.mark.parametrize("stage", ["investigate", "raw_save", "consolidate", "apply", "index"])
def test_pipeline_failure_is_journaled_but_coding_task_stays_successful(project, monkeypatch, caplog, stage):
    model = Model()
    if stage in {"investigate", "consolidate"}:
        model.fail_at = stage
    else:
        owner, method = {"raw_save": (RawMemoryStore, "save"), "apply": (LongTermMemoryStore, "apply"),
                         "index": (MemoryIndex, "generate")}[stage]
        monkeypatch.setattr(owner, method, Mock(side_effect=OSError(13, "private-pipeline-test-secret")))
    _, _, result = run(project, model)
    report = reports(model.log)[-1]
    assert result.status == read_session(model.log)["status"] == "submitted"
    assert result.summary == "Coding completed" and result.error is None
    assert report["status"] == "error" and report["stage"] == stage and report["reason"]
    assert "Memory processing failed" in caplog.text
    assert model.api_key not in caplog.text and model.api_key not in model.log.read_text()


def test_retry_after_consolidation_failure_reuses_immutable_raw_extraction(project):
    model = Model()
    model.fail_at = "consolidate"
    run(project, model)
    first = reports(model.log)[-1]
    store = LongTermMemoryStore(project)
    raw_path = store.raw_store.directory / f"{first['raw_record_id']}.json"
    before = store.raw_store.get(first["session_id"], first["task_id"]).extraction
    assert raw_path.exists()
    model.fail_at = None
    report = MemoryPipeline(project, model).process(model.log)
    assert report.status == "completed" and report.reused
    assert [stage for stage, _, _ in model.json_calls] == ["investigate", "consolidate", "consolidate"]
    assert store.raw_store.get(first["session_id"], first["task_id"]).extraction == before


def test_invalid_schema_leaves_raw_pending_then_valid_retry_persists_and_indexes(project, monkeypatch):
    model = Model()
    query_json = model.query_json
    preference = "该项目及后续开发中，API 路由统一使用 /api/v1 前缀，函数和变量采用 snake_case。"

    def malformed_reply(messages, schema, **options):
        reply = query_json(messages, schema, **options)
        data = json.loads(reply.content)
        if schema == CONSOLIDATION_API_SCHEMA:
            del data["operations"][0]["expected_version"]
        else:
            data["decision"]["report"]["potential_memories"][0]["content"] = preference
        return JsonReply(json.dumps(data), reply.usage, reply.finish_reason, reply.cost_usd)

    monkeypatch.setattr(model, "query_json", malformed_reply)
    _, _, result = run(project, model, task="API routes must use /api/v1 and names snake_case in future development")
    report = reports(model.log)[-1]
    store = LongTermMemoryStore(project)
    raw = store.raw_store.get(report["session_id"], report["task_id"])
    before = (store.raw_store.directory / f"{raw.record_id}.json").read_bytes()
    assert result.status == "submitted"
    assert raw.extraction.candidates[0].evidence_status == "user_stated" and not raw.consolidated
    assert report["stage"] == "consolidate" and report["reason"] == "invalid_consolidation_schema"
    assert report["details"]["attempts"] == 2
    assert report["details"]["schema_errors"][0]["missing_fields"] == ["expected_version"]
    assert report["consolidation"]["store_path"] == str(store.path)
    assert "operations" not in report["consolidation"]  # No validated decision; this is not SKIP.
    assert not store.path.exists() and report["index_path"] is None
    assert not MemoryIndex(store).path.exists()

    monkeypatch.setattr(model, "query_json", query_json)
    retried = MemoryPipeline(project, model).process(model.log)
    assert retried.status == "completed" and retried.reused
    assert [stage for stage, _, _ in model.json_calls] == ["investigate", "consolidate", "consolidate", "consolidate"]
    assert len(store.list_active()) == 1 and store.path.exists()
    assert store.list_active()[0].content == preference
    updated = store.raw_store.get(report["session_id"], report["task_id"])
    assert updated.consolidated and updated.extraction == raw.extraction
    assert (store.raw_store.directory / f"{raw.record_id}.json").read_bytes() != before  # Acknowledgement only.
    assert Path(retried.index_path).exists()


def test_consolidator_repairs_wrong_fields_before_store_and_index_are_called(project, monkeypatch):
    model = Model()
    query_json = model.query_json
    malformed_once = True

    def reply(messages, schema, **options):
        nonlocal malformed_once
        response = query_json(messages, schema, **options)
        if schema == CONSOLIDATION_API_SCHEMA and malformed_once:
            malformed_once = False
            data = json.loads(response.content)
            operation = data["operations"][0]
            operation["candidate_ids"] = operation.pop("source_candidate_ids")
            operation["rationale"] = operation.pop("reason")
            return JsonReply(json.dumps(data), response.usage, response.finish_reason, response.cost_usd)
        return response

    monkeypatch.setattr(model, "query_json", reply)
    _, _, result = run(project, model)
    report = reports(model.log)[-1]
    store = LongTermMemoryStore(project)
    assert result.status == "submitted" and report["status"] == "completed"
    assert [stage for stage, _, _ in model.json_calls] == ["investigate", "consolidate", "consolidate"]
    assert len(store.list_active()) == report["applied_operations"] == 1
    assert store.raw_store.get(report["session_id"], report["task_id"]).consolidated
    assert Path(report["index_path"]).exists()
    assert report["calls"][-1]["usage"]["total_tokens"] == 500
    assert report["calls"][-1]["cost_usd"] == 0.004


def test_retry_after_index_failure_does_not_reapply_or_extract(project, monkeypatch):
    generate = MemoryIndex.generate
    monkeypatch.setattr(MemoryIndex, "generate", Mock(side_effect=OSError("index write failed")))
    model, _, _ = run(project)
    store = LongTermMemoryStore(project)
    before = store.path.read_bytes()
    assert reports(model.log)[-1]["stage"] == "index"
    monkeypatch.setattr(MemoryIndex, "generate", generate)
    report = MemoryPipeline(project, model).process(model.log)
    assert report.status == "completed" and report.reused and Path(report.index_path).exists()
    assert len(model.json_calls) == 2 and store.path.read_bytes() == before


def test_commit_before_raw_ack_failure_is_recovered_without_new_model_decisions(project, monkeypatch):
    mark = RawMemoryStore.mark_consolidated
    monkeypatch.setattr(RawMemoryStore, "mark_consolidated", Mock(side_effect=OSError("raw ack failed")))
    model, _, _ = run(project)
    first = reports(model.log)[-1]
    assert first["status"] == "completed" and "raw_ack_pending" in first["warnings"]
    store = LongTermMemoryStore(project)
    assert not store.raw_store.get(first["session_id"], first["task_id"]).consolidated
    monkeypatch.setattr(RawMemoryStore, "mark_consolidated", mark)
    report = MemoryPipeline(project, model).process(model.log)
    assert report.status == "completed" and not report.warnings
    assert store.raw_store.get(first["session_id"], first["task_id"]).consolidated
    assert len(model.json_calls) == 2 and len(store.list_active()) == 1


def test_commit_then_directory_sync_failure_can_be_recovered_from_receipts(project, monkeypatch):
    sync = LongTermMemoryStore._sync_directory
    monkeypatch.setattr(LongTermMemoryStore, "_sync_directory", Mock(side_effect=OSError("sync failed")))
    model, _, _ = run(project)
    first = reports(model.log)[-1]
    assert first["status"] == "error" and first["stage"] == "apply"
    monkeypatch.setattr(LongTermMemoryStore, "_sync_directory", sync)
    report = MemoryPipeline(project, model).process(model.log)
    store = LongTermMemoryStore(project)
    assert report.status == "completed" and report.reused
    assert store.raw_store.get(first["session_id"], first["task_id"]).consolidated
    assert len(model.json_calls) == 2 and len(store.list_active()) == 1


def test_interrupting_memory_work_does_not_interrupt_the_completed_coding_task(project, monkeypatch):
    monkeypatch.setattr(MemoryIndex, "generate", Mock(side_effect=KeyboardInterrupt))
    model, _, result = run(project)
    assert result.status == read_session(model.log)["status"] == "submitted"
    assert reports(model.log)[-1]["reason"] == "memory_processing_interrupted"


def test_diagnostic_write_failure_is_visible_and_preserves_successful_task_checkpoint(project, monkeypatch, caplog):
    save = RunResult.save

    def fail_report(result, path):
        if any(event["type"] == "memory_pipeline" for event in result._extra_events):
            raise OSError("journal write failed")
        return save(result, path)

    monkeypatch.setattr(RunResult, "save", fail_report)
    model, _, result = run(project)
    assert result.status == read_session(model.log)["status"] == "submitted"
    assert "Cannot save memory processing report" in caplog.text
    assert result._extra_events[0]["type"] == "memory_pipeline"


@pytest.mark.parametrize("terminal", ["error", "interrupt"])
def test_failed_or_interrupted_coding_tasks_do_not_trigger_pipeline(project, terminal):
    model = Model(terminal=terminal)
    if terminal == "error":
        with pytest.raises(RuntimeError, match="Coding failed"):
            run(project, model)
    else:
        _, _, result = run(project, model)
        assert result.status == "interrupted"
    assert model.json_calls == [] and reports(model.log) == []
    assert not LongTermMemoryStore(project).raw_store.directory.exists()


def test_without_a_durable_log_no_implicit_memory_model_calls_are_made(project):
    model, _, result = run(project, output=False)
    assert result.status == "submitted" and model.json_calls == []
    assert list(Path.home().iterdir()) == []


def test_budget_failure_prevents_memory_model_requests_without_affecting_completed_task(project):
    log = project / "session.jsonl"
    coding = SimpleNamespace(query=lambda messages: TextReply({"role": "assistant", "content": "Done"}, "Done"))
    result = Agent(coding, SimpleNamespace(cwd=project)).run("Finish small task", output=log)
    model = Model()
    report = MemoryPipeline(project, model, max_context_tokens=2048).process(log)
    assert report.status == "error" and report.stage == "investigate" and report.reason == "agent_investigation_incomplete"
    assert result.status == read_session(log)["status"] == "submitted" and model.json_calls == []


def test_failed_terminal_tool_does_not_trigger_memory_pipeline(project):
    model = Model()
    model.query = lambda messages: parse_reply({"role": "assistant", "tool_calls": [{
        "id": "download", "type": "function", "function": {"name": "download_file", "arguments": json.dumps({
            "url": "https://example.test/model.bin", "path": "model.bin", "progress": "Download model",
        })},
    }]})
    environment = SimpleNamespace(cwd=project, download=lambda *args: SimpleNamespace(returncode=1, output="Download failed"))
    log = project / "session.jsonl"
    result = Agent(model, environment).run("Download", output=log)
    assert "Download" in result.summary and model.json_calls == [] and reports(log) == []
    assert read_session(log)["completion_reason"] == "terminal_tool_error"
    report = MemoryPipeline(project, model).process(log)
    assert (report.status, report.reason) == ("skipped", "task_completion_unverified")
    assert model.json_calls == [] and not LongTermMemoryStore(project).raw_store.directory.exists()


def test_project_mismatch_and_unknown_task_fail_safely_before_models(project):
    model, _, _ = run(project)
    before = len(model.json_calls)
    other = project.parent / "other"
    other.mkdir()
    assert MemoryPipeline(other, model).process(model.log).reason == "project_mismatch"
    assert MemoryPipeline(project, model).process(model.log, task_id="missing").reason == "task_not_found"
    assert len(model.json_calls) == before


