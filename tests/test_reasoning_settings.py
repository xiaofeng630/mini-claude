"""Validate shared reasoning configuration and the actual HTTP payload without network access."""

import json
import logging

import httpx
import litellm
import pytest
import typer
from openai import OpenAI

from repopilot.cli import load_settings
from repopilot.context import ContextBudgetError, estimate_tokens, summary_messages, summary_source
from repopilot.model import LitellmModel, ReasoningSettings
from repopilot.storage import settings_path


MODEL = "openai/glm-5.2"
BASE = "https://example.invalid/v1"
KEY = "fake-reasoning-test-key"
CONTEXT = 128000


def write_settings(home, settings):
    path = settings_path(home)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "model": MODEL, "api_base": BASE, "api_key": KEY, "max_context_tokens": CONTEXT,
        "context": {"reserved_output_tokens": 8192},
        **settings,
    }))


@pytest.mark.parametrize("settings,controls", [
    ({}, {}),
    ({"reasoning": {}}, {}),
    ({"reasoning": {"reasoning_effort": "medium"}}, {"reasoning_effort": "medium"}),
    ({"reasoning": {"thinking_budget": 8192}}, {"thinking_budget": 8192}),
    ({"reasoning": {"reasoning_effort": "medium", "thinking_budget": 8192}},
     {"reasoning_effort": "medium", "thinking_budget": 8192}),
])
def test_settings_and_http_payload_for_every_model_entry_point(tmp_path, monkeypatch, caplog, settings, controls):
    write_settings(tmp_path, settings)
    assert load_settings(tmp_path) == (MODEL, BASE, KEY, CONTEXT)
    name, base, key, window, context, reasoning = load_settings(
        tmp_path, include_context=True, include_reasoning=True)
    assert load_settings(tmp_path, include_context=True)[-1] == context
    assert reasoning == ReasoningSettings(**controls)
    assert context.output_reserve(window) == 8192
    assert context.input_limit(window, thinking_budget=reasoning.reserved_tokens) == (
        118784 - controls.get("thinking_budget", 0))
    wire = []

    def handle(request):
        wire.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "test", "created": 1, "model": "glm-5.2", "object": "chat.completion",
            "choices": [{
                "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{}"},
            }],
        })

    completion = litellm.completion
    with OpenAI(base_url=base, api_key=key, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
        monkeypatch.setattr(litellm, "completion", lambda **kwargs: completion(client=client, **kwargs))
        model = LitellmModel(name, base, key, max_output_tokens=8192, reasoning=reasoning)
        messages = [{"role": "user", "content": "Give a short answer"}]
        with caplog.at_level(logging.INFO, logger="repopilot.model"):
            model.query(messages)
            model.query_json(messages, {}, max_output_tokens=2048, response_mode="json_object")
            model.summarize("history", window, max_output_tokens=1200)
    assert [body["max_tokens"] for body in wire] == [8192, 2048, 1200]
    for body in wire:
        assert {key: body[key] for key in ("reasoning_effort", "thinking_budget") if key in body} == controls
    messages = [entry.message for entry in caplog.records if entry.name == "repopilot.model"]
    assert len(messages) == (3 if controls else 0)
    assert KEY not in caplog.text


@pytest.mark.parametrize("settings,error", [
    ({"reasoning": None}, "JSON object"),
    ({"reasoning": {"effort": "low"}}, "Unknown reasoning"),
    ({"reasoning": {"reasoning_effort": "extreme"}}, "reasoning_effort"),
    ({"reasoning": {"reasoning_effort": 1}}, "reasoning_effort"),
    ({"reasoning": {"thinking_budget": True}}, "positive integer"),
    ({"reasoning": {"thinking_budget": "8192"}}, "positive integer"),
    ({"reasoning": {"thinking_budget": 0}}, "positive integer"),
    ({"reasoning": {"thinking_budget": -1}}, "positive integer"),
    ({"reasoning": {"thinking_budget": None}}, "cannot be null"),
    ({"reasoning": {"thinking_budget": 118784}}, "Context window.*thinking budget"),
    ({"reasoning": {"thinking_budget": 8192}, "model": "glm-5.2"}, "openai/"),
    ({"reasoning": {"thinking_budget": 8192}, "model": "openai/glm-5.3"}, "ignored by this model"),
])
def test_invalid_reasoning_fails_during_settings_load(tmp_path, settings, error):
    write_settings(tmp_path, settings)
    with pytest.raises(typer.BadParameter, match=error):
        load_settings(tmp_path)


def test_configured_control_cannot_be_dropped_by_global_litellm_policy(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", True)
    model = LitellmModel(MODEL, BASE, KEY, reasoning=ReasoningSettings("medium"))
    with pytest.raises(ValueError, match="drop_params=False"):
        model.query([{"role": "user", "content": "hello"}])


def test_summary_source_reserves_the_actual_output_and_thinking_allowance():
    history = [{"role": "system", "content": "system"},
               {"role": "assistant", "content": "old material " * 2400}]
    source = summary_source(history, 6000, safety_margin=200, thinking_budget=3000, max_output_tokens=350)
    assert estimate_tokens(summary_messages(source)) + 200 + 3000 + 350 <= 6000
    assert "omitted for summary" in source
    with pytest.raises(ContextBudgetError):
        summary_source(history, 6000, safety_margin=200, thinking_budget=5500, max_output_tokens=350)
