"""Shared offline models and isolated projects for post-task memory tests."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot.agent import Agent
from repopilot.memory.consolidation_prompt import CONSOLIDATION_API_SCHEMA
from repopilot.memory.extraction_agent.investigation_protocol import DECISION_RESPONSE_SCHEMA
from repopilot.model import JsonReply, TextReply, TokenUsage, parse_reply
from repopilot.session_log import read_events, read_session


class PipelineModel:
    api_key = "private-pipeline-test-secret"

    def __init__(self, *, terminal="text", mode="ADD", candidate_count=1):
        self.terminal, self.mode, self.candidate_count = terminal, mode, candidate_count
        self.fail_at = None
        self.inputs, self.json_calls = [], []
        self.log = None

    def query(self, messages):
        self.inputs.append(deepcopy(messages))
        if self.terminal == "error":
            raise RuntimeError("Coding failed")
        if self.terminal == "interrupt":
            raise KeyboardInterrupt
        if self.terminal == "finish":
            return parse_reply({"role": "assistant", "tool_calls": [{
                "id": f"finish-{len(self.inputs)}", "type": "function", "function": {
                    "name": "finish", "arguments": json.dumps({"summary": "Coding completed"}),
                },
            }]})
        return TextReply({"role": "assistant", "content": "Coding completed"}, "Coding completed")

    def query_json(self, messages, schema, **options):
        if self.log is not None:
            assert read_session(self.log)["status"] == "submitted"
        payload = json.loads(messages[1]["content"])
        assert schema in (DECISION_RESPONSE_SCHEMA, CONSOLIDATION_API_SCHEMA)
        stage = "investigate" if schema == DECISION_RESPONSE_SCHEMA else "consolidate"
        self.json_calls.append((stage, deepcopy(payload), options))
        if self.fail_at == stage:
            raise RuntimeError(self.api_key + " must never appear in diagnostics")
        if stage == "investigate":
            user = payload["confirmed_user_requests"][0]
            quote = user["text"].partition("Task: ")[2] or user["text"]
            data = {"decision": {"action": "report", "report": {
                "summary": "Coding task completed successfully.", "open_questions": [],
                "potential_memories": [{
                    "kind": "user_preference", "content": f"Architecture: project rule {index} under its documented scope.",
                    "event_ids": [user["event_id"]], "evidence_ids": [user["evidence_id"]],
                    "user_quote": quote[:256], "verification_notes": "Original confirmed user request.",
                } for index in range(self.candidate_count)],
            }}}
        else:
            operations = []
            for candidate in payload["candidates"]:
                if self.mode == "NONE" or self.mode == "PARTIAL" and operations:
                    continue
                target = payload["memories"][0] if payload["memories"] and self.mode in {"MERGE", "INVALIDATE"} else None
                kind = self.mode if target else "ADD"
                if self.mode == "SKIP":
                    kind = "SKIP"
                operations.append({"operation": kind, "target_memory_id": target["memory_id"] if target else None,
                                   "expected_version": target["version"] if target else None,
                                   "source_candidate_ids": [candidate["candidate_id"]],
                                   "content": (target["content"] + " Additional scoped rule." if target else candidate["content"])
                                   if kind not in {"SKIP", "INVALIDATE"} else None,
                                   "evidence_status": candidate["source"]["evidence_status"] if kind not in {"SKIP", "INVALIDATE"} else None,
                                   "reason": "Supported by task evidence under the stated project scope."})
            data = {"operations": operations}
        return JsonReply(json.dumps(data), TokenUsage(200, 50, 250), "stop", 0.002)


@pytest.fixture
def project(tmp_path, monkeypatch):
    repo, home = tmp_path / "project", tmp_path / "home"
    repo.mkdir()
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    return repo


def run(project, model=None, *, task="Implement project changes", agent=None, output=True):
    model = model or PipelineModel()
    model.log = project / "session.jsonl" if output else None
    agent = agent or Agent(model, SimpleNamespace(cwd=project), max_context_tokens=65536)
    result = agent.run(task, output=model.log)
    return model, agent, result


def reports(log):
    return [event["record"] for event in read_events(log) if event["type"] == "memory_pipeline"]
