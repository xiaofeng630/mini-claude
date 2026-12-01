"""Check API finish reasons through the Agent, checkpoints and memory replay."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from memory_test_support import PipelineModel, project, reports
from repopilot.agent import Agent
from repopilot.memory.index import MemoryIndex
from repopilot.memory.long_term_store import LongTermMemoryStore
from repopilot.memory.pipeline import MemoryPipeline
from repopilot.model import IncompleteModelResponse, LitellmModel, ReasoningSettings
from repopilot.session_log import read_events, read_session


def text_message(content):
    return {"role": "assistant", "content": content}


def tool_message(name, identifier, **arguments):
    return {"role": "assistant", "tool_calls": [{
        "id": identifier, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


def completion(message, finish_reason, usage=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(model_dump=lambda **_: message), finish_reason=finish_reason,
    )], usage=usage)


def setup_agent(project, monkeypatch, *responses):
    replies = iter(responses)
    requests = []

    def complete(**request):
        requests.append(deepcopy(request))
        return next(replies)

    monkeypatch.setattr("repopilot.model.litellm.completion", complete)
    model = LitellmModel("openai/test", "https://example.test", "test", max_output_tokens=8192)
    memory = PipelineModel()
    monkeypatch.setattr(model, "query_json", memory.query_json)
    execute = Mock(return_value=SimpleNamespace(output="previous tool result", returncode=0))
    agent = Agent(model, SimpleNamespace(cwd=project, execute=execute))
    return agent, memory, requests, execute


@pytest.mark.parametrize("truncated,reason", [
    (text_message("Let") | {"reasoning_content": "partial reasoning"}, "length"),
    (tool_message("bash", "partial", command="cat later", progress="Read next file"), "length"),
    (tool_message("finish", "partial", summary="Premature"), "length"),
    (text_message("Blocked"), "content_filter"),
    (text_message("Missing tool call"), "tool_calls"),
])
def test_unusable_completion_retries_before_accepting_text_or_tools(project, monkeypatch, truncated, reason):
    usage = {"prompt_tokens": 17829, "completion_tokens": 8192,
             "completion_tokens_details": {"reasoning_tokens": 8191}}
    agent, memory, requests, execute = setup_agent(project, monkeypatch,
        completion(truncated, reason, usage), completion(text_message("Done"), "stop"))
    log = project / "session.jsonl"

    result = agent.run("Inspect project", output=log)

    assert (result.status, result.summary, result.steps) == ("submitted", "Done", 2)
    assert requests[0]["messages"] == requests[1]["messages"]
    assert all(request["max_tokens"] == 8192 for request in requests)
    execute.assert_not_called()
    saved = read_session(log)
    assert saved["messages"][-1] == text_message("Done") and truncated not in saved["messages"]
    assert saved["completion_reason"] == "text_reply"
    assert saved["model_calls"][0]["finish_reason"] == reason
    assert saved["model_calls"][0]["max_output_tokens"] == 8192
    assert saved["model_calls"][0]["reasoning_tokens"] == 8191
    assert saved["model_calls"][1]["finish_reason"] == "stop"
    assert [event["step"] for event in read_events(log) if event["type"] == "incomplete_model_response"] == [1]
    assert len(reports(log)) == 1 and reports(log)[0]["status"] == "completed"
    assert [stage for stage, *_ in memory.json_calls] == ["investigate", "consolidate"]


def test_exhausted_retries_can_resume_without_replaying_completed_tool(project, monkeypatch):
    bash = tool_message("bash", "completed", command="cat config", progress="Read configuration")
    truncated = completion(text_message("Let"), "length", SimpleNamespace(
        prompt_tokens=100, completion_tokens=8192,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=8191)))
    finish = tool_message("finish", "done", summary="Finished")
    agent, memory, requests, execute = setup_agent(project, monkeypatch,
        completion(bash, "tool_calls"), truncated, truncated, truncated, completion(finish, "tool_calls"))
    agent.model.reasoning = ReasoningSettings("medium", 8192)
    log = project / "session.jsonl"

    with pytest.raises(IncompleteModelResponse, match="3 consecutive times.*length"):
        agent.run("Inspect project", output=log)

    saved = read_session(log)
    assert (saved["status"], saved["steps"], saved["completion_reason"]) == ("error", 4, "incomplete_model_response")
    assert len(requests) == 4
    assert all(request["reasoning_effort"] == "medium" and request["extra_body"] == {"thinking_budget": 8192}
               for request in requests)
    assert saved["messages"][-1]["tool_call_id"] == "completed"
    assert all(request["messages"] == saved["messages"] for request in requests[1:])
    assert memory.json_calls == [] and reports(log) == []
    offline = MemoryPipeline(project, memory).process(log)
    assert (offline.status, offline.reason) == ("skipped", "task_not_successful")
    store = LongTermMemoryStore(project)
    assert not store.path.exists() and not store.raw_store.directory.exists() and not MemoryIndex(store).path.exists()

    resumed = Agent(agent.model, agent.environment).run("", output=log, resume=log)

    assert (resumed.status, resumed.steps, resumed.summary) == ("submitted", 5, "Finished")
    assert execute.call_count == 1 and requests[-1]["messages"] == saved["messages"]
    assert resumed.completion_reason == read_session(log)["completion_reason"] == "terminal_tool"
    assert resumed.model_calls[1].finish_reason == "length"
    assert resumed.model_calls[1].max_output_tokens == 8192
    assert resumed.model_calls[1].reasoning_tokens == 8191
    assert (resumed.model_calls[1].reasoning_effort, resumed.model_calls[1].thinking_budget) == ("medium", 8192)
    assert [stage for stage, *_ in memory.json_calls] == ["investigate", "consolidate"]
    record, = reports(log)
    assert [call["stage"] for call in record["calls"]] == ["investigate", "consolidate"]
    assert all((call["reasoning_effort"], call["thinking_budget"]) == ("medium", 8192)
               for call in record["calls"])
