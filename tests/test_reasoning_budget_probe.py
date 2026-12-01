"""Exercise the manual probe with an in-memory HTTP transport."""

import json
from pathlib import Path
from urllib.parse import quote

import httpx

import test_reasoning_budget_live as probe


KEY = "mock/key-only+123"
MODEL = "openai/glm-5.2"
BASE = "https://example.invalid/v1"


def completion(*, reasoning_tokens=None, text_tokens=None):
    details = {}
    if reasoning_tokens is not None:
        details["reasoning_tokens"] = reasoning_tokens
    if text_tokens is not None:
        details["text_tokens"] = text_tokens
    return {
        "id": "mock-completion",
        "object": "chat.completion",
        "created": 1,
        "model": "glm-5.2",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "答案", "reasoning_content": "abc"},
        }],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "completion_tokens_details": details,
        },
        "provider_extension": {"keep": True},
    }


def test_round_trip_for_all_groups_and_repeats():
    matrix = [
        {}, {"reasoning_effort": "low"}, {"reasoning_effort": "medium"}, {"reasoning_effort": "high"},
        {"thinking_budget": 1024}, {"thinking_budget": 2048}, {"thinking_budget": 4096},
        {"reasoning_effort": "low", "thinking_budget": 2048},
        {"reasoning_effort": "medium", "thinking_budget": 4096},
    ]
    requests = []

    def handle(request):
        assert str(request.url) == BASE + "/chat/completions"
        assert request.headers["authorization"] == f"Bearer {KEY}"
        requests.append(json.loads(request.content))
        if len(requests) == 3:
            return httpx.Response(400, json={
                "error": {"message": f"unsupported for {KEY}"}, "usage": "unknown", "choices": {"error": True},
            })
        return httpx.Response(200, json=completion(reasoning_tokens=0, text_tokens=20))

    results = probe.run_experiments(MODEL, BASE, KEY, probe.GROUPS, 2, transport=httpx.MockTransport(handle))
    assert len(requests) == len(results) == 18
    assert [row["group"] for row in results] == [group for group in probe.GROUPS for _ in range(2)]
    assert [row["attempt"] for row in results] == [1, 2] * 9
    for index, (row, request) in enumerate(zip(results, requests)):
        assert request["messages"] == [{"role": "user", "content": probe.PROMPT}]
        assert request["max_tokens"] == 8192
        assert {name: request[name] for name in ("reasoning_effort", "thinking_budget")
                if name in request} == matrix[index // 2]
        assert row["wire_requests"] == [request]
        assert row["passthrough"] == {"status": "verified", "differences": []}
        assert row["elapsed_seconds"] >= 0
        if index == 2:
            assert not row["success"] and row["responses"][0]["status_code"] == 400
            assert "unsupported" in row["error"]["message"]
            assert row["reasoning_tokens"] == "unavailable"
        else:
            assert row["success"] and row["error"] is None and row["finish_reason"] == "stop"
            assert (row["input_tokens"], row["output_tokens"], row["reasoning_tokens"], row["text_tokens"]) == (100, 20, 0, 20)
            assert (row["reasoning_content_chars"], row["content_chars"]) == (3, 2)
            assert row["responses"][0]["body"] == completion(reasoning_tokens=0, text_tokens=20)
    assert KEY not in json.dumps(results)


def test_wire_check_detects_a_silently_dropped_parameter(monkeypatch):
    real_completion = probe.litellm.completion

    def drop_budget(**kwargs):
        kwargs.pop("extra_body")
        return real_completion(**kwargs)

    monkeypatch.setattr(probe.litellm, "completion", drop_budget)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=completion()))
    result, = probe.run_experiments(MODEL, BASE, KEY, ["combined_low"], 1, transport=transport)
    assert result["success"]
    assert result["passthrough"] == {"status": "mismatch", "differences": ["thinking_budget"]}
    assert result["reasoning_tokens"] == result["text_tokens"] == "unavailable"


def test_cli_uses_shared_settings_and_saves_redacted_report(tmp_path, monkeypatch, capsys):
    settings = tmp_path / ".repopilot/settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({
        "model": MODEL, "api_base": BASE, "api_key": KEY, "max_context_tokens": 32768,
    }))
    test_dir = tmp_path / "tests"
    test_dir.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(probe, "__file__", str(test_dir / "test_reasoning_budget_live.py"))
    monkeypatch.setattr(probe.litellm, "suppress_debug_info", True)
    real_run = probe.run_experiments

    def handle(_):
        assert "Sending request" in capsys.readouterr().err
        body = completion(reasoning_tokens=16)
        body["provider_extension"] = {"echo": KEY, "encoded": quote(KEY, safe=""), "api_key": KEY}
        return httpx.Response(200, json=body)

    monkeypatch.setattr(probe, "run_experiments",
                        lambda *args: real_run(*args, transport=httpx.MockTransport(handle)))
    assert probe.main(["--group", "budget_2048", "--repeat", "2"]) == 0
    report, = (tmp_path / "logs").glob("reasoning-budget-*.json")
    saved = report.read_text()
    terminal = capsys.readouterr()
    assert KEY not in saved + terminal.out + terminal.err
    assert quote(KEY, safe="") not in saved + terminal.out + terminal.err
    assert "[budget_2048 2/2] HTTP 200" in terminal.err
    assert str(report) in terminal.out
    assert "baseline" not in terminal.out and "verified" in terminal.out
    results = json.loads(saved)["results"]
    assert [(row["group"], row["attempt"]) for row in results] == [("budget_2048", 1), ("budget_2048", 2)]
    assert all(row["reasoning_tokens"] == 16 and row["text_tokens"] == "unavailable" for row in results)
