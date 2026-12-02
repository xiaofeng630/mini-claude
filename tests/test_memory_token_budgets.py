"""Default alignment, actual-window admission and cumulative accounting; no LLM."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot.memory.budget import CONTEXT_SAFETY_TOKENS
from repopilot.memory.consolidation_prompt import CONSOLIDATION_API_SCHEMA
from repopilot.memory.consolidator import ConsolidationConfig, ConsolidationError, MemoryConsolidator
from repopilot.memory.extraction_agent.investigation_cli import main as investigate_cli
from repopilot.memory.extraction_agent.investigator import InvestigationConfig, _Investigation
from repopilot.memory.extraction_agent.investigation_protocol import REPORT_RESPONSE_SCHEMA
from repopilot.memory.extractor import ExtractionConfig
from repopilot.memory.loading import DEFAULT_INDEX_TOKENS
from repopilot.memory.pipeline import MemoryPipeline
from repopilot.memory.pipeline_config import load_memory_config, load_memory_context_window
from repopilot.model import ReasoningSettings
from repopilot.storage import settings_path
from test_memory_consolidator import Model as ConsolidationModel, record
from test_memory_investigator import Model, journal, report, run, tool
from memory_test_support import PipelineModel, project


def settings(window=64000, agent=None):
    path = settings_path()
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"max_context_tokens": window,
                               "memory": {"extractor_mode": "agent", "agent": agent or {}}}))


def test_requested_defaults_and_unchanged_memory_index_cap():
    agent = asdict(InvestigationConfig())
    assert {key: agent[key] for key in ("max_context_tokens", "max_total_tokens", "max_output_tokens",
                                       "max_rounds", "max_tool_calls", "max_tool_response_bytes")} == {
        "max_context_tokens": 64000, "max_total_tokens": 256000, "max_output_tokens": 4096,
        "max_rounds": 12, "max_tool_calls": 12, "max_tool_response_bytes": 32768}
    assert ExtractionConfig().max_output_tokens == 4096
    assert (ConsolidationConfig().max_input_tokens, ConsolidationConfig().max_output_tokens) == (48000, 6144)
    assert DEFAULT_INDEX_TOKENS == 2048
    # Adding the actual window must not shift preexisting positional arguments.
    assert ExtractionConfig(4096, 60, "json_schema", 128000).max_context_tokens == 64000
    assert ConsolidationConfig(6144, 60, "json_schema", 128000, 48000).max_input_tokens == 48000


@pytest.mark.parametrize("window", [8192, 16000, 32000, 64000, 128000])
def test_pipeline_adapts_agent_without_mixing_total_and_context_limits(project, window):
    settings(window)
    pipeline = MemoryPipeline(project, PipelineModel(), max_context_tokens=window)
    consolidation = pipeline.consolidator.config
    assert consolidation.max_input_tokens + consolidation.max_output_tokens + CONTEXT_SAFETY_TOKENS <= window
    assert consolidation.max_input_tokens <= 48000
    config = pipeline.extractor.investigator.config
    assert config.max_context_tokens == min(64000, window)
    assert config.max_total_tokens == 256000
    assert config.max_output_tokens == min(4096, window // 4)
    if window == 64000:
        assert consolidation.max_input_tokens == 48000 and consolidation.max_output_tokens == 6144



def test_pipeline_without_explicit_window_uses_settings_and_larger_agent_configuration(project):
    settings(128000, {"max_context_tokens": 96000, "max_total_tokens": 512000, "max_output_tokens": 8192})
    pipeline = MemoryPipeline(project, PipelineModel())
    config = pipeline.extractor.investigator.config
    assert config.max_context_tokens == 96000 and config.max_total_tokens == 512000 and config.max_output_tokens == 8192
    settings(16000)
    pipeline = MemoryPipeline(project, PipelineModel())
    assert pipeline.extractor.investigator.config.max_context_tokens == 16000
    assert load_memory_context_window() == 16000


@pytest.mark.parametrize("thinking_budget", [0, 8192])
@pytest.mark.parametrize("input_tokens,expected_output", [(58880, 4096), (58881, 4095), (62848, 128), (62849, None)])
def test_agent_exact_64000_window_boundary_reserves_output_and_safety(
        journal, monkeypatch, input_tokens, expected_output, thinking_budget):
    input_tokens -= thinking_budget
    monkeypatch.setattr(_Investigation, "_input_tokens", lambda self, messages, schema: input_tokens)
    model = Model(report())
    model.reasoning = ReasoningSettings(thinking_budget=thinking_budget or None)
    result = run(journal, model, InvestigationConfig())
    if expected_output is None:
        assert result["status"] == "incomplete" and result["stop_reason"] == "context_budget_exhausted"
        assert model.calls == []
    else:
        assert result["status"] == "complete"
        assert model.calls[0][2]["max_output_tokens"] == expected_output
        assert input_tokens + expected_output + thinking_budget + CONTEXT_SAFETY_TOKENS == 64000
        assert result["usage"]["budget_charged_tokens"] == input_tokens + expected_output + thinking_budget


def test_cumulative_investigation_can_exceed_one_window_without_context_failure(journal):
    model = Model(tool("get_user_messages"), tool("get_user_messages"), tool("get_user_messages"), report(),
                  usage={"total_tokens": 36000})
    result = run(journal, model, InvestigationConfig())
    assert result["status"] == "complete" and result["usage"]["rounds"] == 4
    assert 64000 < result["usage"]["budget_charged_tokens"] == 144000 < 256000
    assert result["usage"]["tool_calls"] == 3


def test_cumulative_token_balance_shrinks_output_and_never_claims_completion_at_limit(journal, monkeypatch):
    monkeypatch.setattr(_Investigation, "_input_tokens", lambda self, messages, schema: 58880)
    model = Model(report())
    result = run(journal, model, replace(InvestigationConfig(), max_total_tokens=60000))
    assert model.calls[0][2]["max_output_tokens"] == 1120
    assert result["usage"]["budget_charged_tokens"] == 60000
    assert result["status"] == "incomplete" and result["stop_reason"] == "total_token_budget_exhausted"
    assert result["final_report"]["status"] == "generated"




@pytest.mark.parametrize("usage,reasoning,basis,charge", [
    ({"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}, 70, "actual_usage", 1000),
    (None, None, "missing_usage", 2500),
    ({"total_tokens": 1000}, None, "partial_usage", 2500),
    ({"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 900}, 70, "inconsistent_usage", 2500),
    ({"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}, 101, "inconsistent_usage", 2500),
    ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, 0, "inconsistent_usage", 2500),
    ({"prompt_tokens": True, "completion_tokens": -1, "total_tokens": 1000}, None, "inconsistent_usage", 2500),
    ({"prompt_tokens": 1700, "completion_tokens": 1000, "total_tokens": 2700}, 950, "actual_usage", 2700),
    ({"prompt_tokens": 1700, "total_tokens": 2700}, None, "partial_usage", 2700),
])
def test_settlement_keeps_reasoning_inside_completion(journal, monkeypatch, usage, reasoning, basis, charge):
    monkeypatch.setattr(_Investigation, "_input_tokens", lambda self, messages, schema: 1000)
    reply = SimpleNamespace(content=json.dumps(report()), usage=usage, reasoning_tokens=reasoning, finish_reason="stop")
    model = Model(reply)
    model.reasoning = ReasoningSettings("medium", 1000)
    result = run(journal, model, replace(InvestigationConfig(), max_output_tokens=500))
    entry, = result["round_audit"]
    assert entry["reservation_tokens"] == 2500 and entry["charged_tokens"] == charge
    assert entry["balance_before"] - entry["balance_after"] == charge
    assert entry["settlement_basis"] == basis
    assert entry["usage"]["reasoning_tokens"] == reasoning
    assert entry["decision"] == "report" and entry["finish_reason"] == "stop" and entry["elapsed_seconds"] >= 0


@pytest.mark.parametrize("limit,reason", [
    ({"max_total_tokens": 7600}, "total_token_budget_exhausted"),
    ({"max_rounds": 2}, "round_budget_exhausted"),
    ({"max_tool_calls": 1}, "tool_call_budget_exhausted"),
    ({"max_context_tokens": 6500}, "context_budget_exhausted"),
])
def test_report_reserve_survives_last_tool_and_context_growth(journal, monkeypatch, limit, reason):
    def estimate(self, messages, schema):
        if len(messages) == 2:
            return 2000
        return 7000 if reason == "context_budget_exhausted" else 4000

    monkeypatch.setattr(_Investigation, "_input_tokens", estimate)
    model = Model(tool("list_events"), report(summary="Partial findings"),
                  usage={"prompt_tokens": 1900, "completion_tokens": 100, "total_tokens": 2000})
    config = replace(InvestigationConfig(), max_output_tokens=1000, **limit)
    result = run(journal, model, config)
    assert (result["status"], result["stop_reason"]) == ("incomplete", reason)
    first, final = result["round_audit"]
    assert first["report_reserve_tokens"] == 3000
    assert first["tool"]["tool"] == "list_events"
    assert first["tool"]["arguments"]["offset"] == 0
    assert first["tool"]["result_bytes"] > 0 and first["tool"]["status"] == "ok"
    assert final["phase"] == "final_report" and final["final_report_trigger"] == reason
    assert final["input_scope"] == ("checkpoint" if reason == "context_budget_exhausted" else "current")
    assert model.calls[-1][1] == REPORT_RESPONSE_SCHEMA
    assert result["partial_report"]["summary"] == "Partial findings"
    assert result["report_validation"]["status"] == "passed"


def test_final_report_failure_saves_host_progress_without_retrying(journal):
    model = Model(tool("list_events"), TimeoutError("Model unavailable"))
    result = run(journal, model, replace(InvestigationConfig(), max_tool_calls=1))
    assert result["stop_reason"] == "tool_call_budget_exhausted"
    assert result["final_report"]["reason"] == "model_request_failed"
    assert result["round_audit"][-1]["settlement_basis"] == "missing_usage"
    assert result["usage"]["tool_calls"] == 1 and len(model.calls) == 2
    assert result["partial_report"]["potential_memories"] == []
    assert result["partial_report"]["open_questions"]


@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("thinking_budget", [0, 8192])
def test_consolidator_exact_request_window_boundary_includes_output_and_margin(monkeypatch, extra, thinking_budget):
    model = ConsolidationModel()
    model.reasoning = ReasoningSettings(thinking_budget=thinking_budget or None)
    consolidator = MemoryConsolidator(model, ConsolidationConfig(max_input_tokens=100000))
    limit = 64000 - 6144 - CONTEXT_SAFETY_TOKENS - thinking_budget
    monkeypatch.setattr("repopilot.memory.consolidator.estimate_tokens",
                        lambda messages: 0 if messages == [CONSOLIDATION_API_SCHEMA] else limit + extra)
    if extra:
        with pytest.raises(ConsolidationError, match="input_budget_exceeded"):
            consolidator.consolidate([record()], [])
        assert model.calls == []
    else:
        consolidator.consolidate([record()], [])
        assert len(model.calls) == 1 and model.calls[0][2]["max_output_tokens"] == 6144


def test_consolidation_structural_repair_cannot_consume_context_safety_margin(monkeypatch):
    model = ConsolidationModel(raw="not JSON")
    consolidator = MemoryConsolidator(model, ConsolidationConfig(max_input_tokens=100000))
    limit = 64000 - 6144 - CONTEXT_SAFETY_TOKENS
    monkeypatch.setattr("repopilot.memory.consolidator.estimate_tokens", lambda messages:
                        0 if messages == [CONSOLIDATION_API_SCHEMA] else limit + int(len(messages) > 2))
    with pytest.raises(ConsolidationError) as caught:
        consolidator.consolidate([record()], [])
    assert caught.value.details["repair_skipped"] == "input_budget_exceeded" and len(model.calls) == 1



def test_cli_uses_config_defaults_overrides_and_actual_window_offline(project, journal, capsys):
    settings()
    path = str(journal.write())
    assert investigate_cli([path, "--task", "t1", "--dry-run"]) == 0
    budget = json.loads(capsys.readouterr().out)["initial_view"]["budgets"]
    assert budget["max_context_tokens"] == 64000 and budget["max_total_tokens"] == 256000
    assert budget["max_tool_response_bytes"] == 32768 and budget["context_safety_tokens"] == 1024
    settings(16000, {"max_context_tokens": 96000, "max_rounds": 16, "max_total_tokens": 512000})
    assert investigate_cli([path, "--task", "t1", "--dry-run", "--max-rounds", "14"]) == 0
    budget = json.loads(capsys.readouterr().out)["initial_view"]["budgets"]
    assert budget["max_context_tokens"] == 16000 and budget["max_output_tokens"] == 4000
    assert budget["max_rounds"] == 14 and budget["max_total_tokens"] == 512000
    assert load_memory_config().agent.max_rounds == 16  # CLI override did not write settings.
