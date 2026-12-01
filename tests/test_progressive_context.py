"""渐进压缩的协议边界、原始日志、预算与恢复回归。"""

import json
import shlex
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import typer

from repopilot.agent import Agent, ModelCall, RunResult
from repopilot.cli import load_settings
from repopilot.context import (ContextBudgetError, ContextSettings, estimate_tokens, limit_tool_message,
                              microcompact, split_for_summary, summary_source, SUMMARY_INSTRUCTION)
from repopilot.environment import LocalEnvironment, Observation
from repopilot.model import LitellmModel, ReasoningSettings, SummaryReply, TextReply, TokenUsage, parse_reply
from repopilot.session_log import read_events, read_session
from repopilot.storage import save_tool_output


SUMMARY = ("User goals: inspect project\nCompleted work: read old report\nModified files: none\n"
           "Key errors: none\nDesign decisions: use current environment\n"
           "Unfinished tasks: continue checking\nNext actions: inspect recent result")


def pair(identifier, output, returncode=0):
    return [{"role": "assistant", "tool_calls": [{
        "id": identifier, "type": "function", "function": {
            "name": "bash", "arguments": json.dumps({"command": "read report", "progress": "Read"}),
        },
    }]}, {"role": "tool", "tool_call_id": identifier,
          "content": json.dumps({"returncode": returncode, "output": output})}]


def initial(root, *, text="", old_output="old report"):
    return [{"role": "system", "content": "Coding assistant"},
            {"role": "user", "content": f"Project directory: {root}\nTask: Inspect"},
            *([{"role": "assistant", "content": text}] if text else []),
            *pair("old", old_output), *pair("recent", "recent result")]


def assert_pairs(test, messages):
    calls = [call["id"] for message in messages for call in message.get("tool_calls") or []]
    results = [message["tool_call_id"] for message in messages if message.get("role") == "tool"]
    test.assertEqual(calls, results)


class Environment:
    def __init__(self, root, output="ok"):
        self.cwd = root
        self.output = output

    def execute(self, command):
        return Observation(self.output, 0)


class Model:
    def __init__(self, *, fail_summary=False, fail_query=False):
        self.inputs = []
        self.sources = []
        self.fail_summary = fail_summary
        self.fail_query = fail_query

    def query(self, messages):
        self.inputs.append(deepcopy(messages))
        if self.fail_query:
            raise RuntimeError("query unavailable")
        return TextReply({"role": "assistant", "content": "Done"}, "Done", TokenUsage(30, 10, 40))

    def summarize(self, conversation, window):
        self.sources.append(json.loads(conversation))
        if self.fail_summary:
            raise RuntimeError("summary unavailable")
        return SummaryReply(SUMMARY, TokenUsage(50, 20, 70), 0.012)


def agent_with_history(root, model, history, **settings):
    agent = Agent(model, Environment(root), max_context_tokens=6000,
                  context_settings=ContextSettings(keep_recent_turns=1, **settings))
    agent._session = RunResult("submitted", 3, deepcopy(history),
                               project_directory=str(root), current_task="Inspect")
    return agent


class ProgressiveContextTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        home_patch = patch.object(Path, "home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def test_micro_cleans_old_success_without_summary_and_preserves_recent_pair(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            history = initial(root, old_output="report " * 4000)
            model = Model()
            agent = agent_with_history(root, model, history)
            path = root / "session.jsonl"
            result = agent.run("Continue", output=path)
            self.assertFalse(model.sources)
            self.assertEqual(model.inputs[0][-3:-1], history[-2:])
            assert_pairs(self, model.inputs[0])
            events = read_events(path)
            cleanup = next(event for event in events if event["type"] == "microcompaction")
            self.assertLess(cleanup["estimated_tokens_after"], cleanup["estimated_tokens_before"])
            artifact = Path(cleanup["changes"][0]["output_file"])
            self.assertEqual(json.loads(artifact.read_text())["output"], "report " * 4000)
            raw = next(event["message"] for event in events if event["type"] == "message"
                       and event["message"].get("tool_call_id") == "old")
            self.assertEqual(raw, history[-3])
            self.assertEqual(read_session(path)["messages"], result.messages)

    def test_full_summary_follows_cleanup_keeps_recent_and_records_usage_cost(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            history = initial(root, text="Design history. " * 1800, old_output="report " * 3000)
            model = Model()
            agent = agent_with_history(root, model, history)
            path = root / "session.jsonl"
            result = agent.run("Continue", output=path)
            self.assertEqual(len(model.sources), 1)
            self.assertFalse(any(item.get("tool_call_id") == "recent" for item in model.sources[0]))
            self.assertEqual(model.inputs[0][-3:-1], history[-2:])
            self.assertEqual(model.inputs[0][-1]["content"], "Task: Continue")
            assert_pairs(self, model.inputs[0])
            self.assertEqual(result.token_totals["total_tokens"], 110)
            events = read_events(path)
            kinds = [event["type"] for event in events]
            self.assertLess(kinds.index("microcompaction"), kinds.index("compaction"))
            record = next(event["record"] for event in events if event["type"] == "compaction")
            self.assertEqual(record["usage"]["total_tokens"], 70)
            self.assertEqual(record["cost_usd"], 0.012)
            self.assertLess(record["estimated_tokens_after"], record["estimated_tokens_before"])

    def test_litellm_summary_response_is_preserved_in_compaction_event(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            history = initial(root, text="Design history. " * 1800, old_output="report " * 3000)
            response_message = {"role": "assistant", "content": SUMMARY,
                                "reasoning_content": "Checked the earlier decisions."}
            response_usage = {"prompt_tokens": 50, "completion_tokens": 20,
                              "total_tokens": 70,
                              "completion_tokens_details": {"reasoning_tokens": 8}}

            def completion(**kwargs):
                self.assertEqual(kwargs["reasoning_effort"], "medium")
                self.assertEqual(kwargs["extra_body"], {"thinking_budget": 600})
                if "tools" not in kwargs:
                    message = SimpleNamespace(content=SUMMARY,
                        model_dump=lambda **options: response_message.copy())
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=message, finish_reason="stop")],
                        usage=response_usage,
                        _hidden_params={"response_cost": 0.012})
                message = SimpleNamespace(model_dump=lambda **options: {
                    "role": "assistant", "content": "Done"})
                return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                                       usage={"prompt_tokens": 30, "completion_tokens": 10,
                                              "total_tokens": 40})

            model = LitellmModel("openai/test", "https://example.com/v1", "secret",
                                 reasoning=ReasoningSettings("medium", 600))
            agent = agent_with_history(root, model, history)
            path = root / "session.jsonl"
            with patch.object(litellm, "completion", side_effect=completion):
                result = agent.run("Continue", output=path)
            events = read_events(path)
            kinds = [event["type"] for event in events]
            self.assertLess(kinds.index("microcompaction"), kinds.index("compaction"))
            record = next(event["record"] for event in events if event["type"] == "compaction")
            self.assertEqual((record["reasoning_effort"], record["thinking_budget"]), ("medium", 600))
            call = next(event["record"] for event in events if event["type"] == "model_call")
            self.assertEqual((call["reasoning_effort"], call["thinking_budget"]), ("medium", 600))
            self.assertEqual(call["max_output_tokens"], 600)
            self.assertEqual(record["response_message"], response_message)
            self.assertEqual(record["finish_reason"], "stop")
            self.assertEqual(record["response_usage"], response_usage)
            self.assertEqual(record["usage"]["total_tokens"], 70)
            self.assertEqual(result.token_totals["total_tokens"], 110)
            self.assertEqual(read_session(path)["compactions"][0]["response_message"], response_message)

    def test_summary_without_reasoning_content(self):
        message = SimpleNamespace(content="  Summary  ",
            model_dump=lambda **options: {"role": "assistant", "content": "  Summary  "})
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage={"total_tokens": 5})
        model = LitellmModel("openai/test", "https://example.com/v1", "secret")
        with patch.object(litellm, "completion", return_value=response):
            reply = model.summarize("history", 3000)
        self.assertEqual(reply.summary, "Summary")
        self.assertNotIn("reasoning_content", reply.response_message)
        self.assertEqual(reply.response_usage, {"total_tokens": 5})

    def test_failed_summary_has_bounded_attempts_and_original_session_can_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            history = initial(root, text="Original facts. " * 2000)
            model = Model(fail_summary=True)
            agent = agent_with_history(root, model, history)
            path = root / "session.jsonl"
            with self.assertRaisesRegex(RuntimeError, "summary unavailable"):
                agent.run("Continue", output=path)
            self.assertEqual(len(model.sources), 2)
            self.assertFalse(model.inputs)
            self.assertEqual(agent._session.messages[:-1], history)
            self.assertFalse(agent._session.compactions)
            restored, task = RunResult.load_for_resume(path, root)
            self.assertEqual(task, "Continue")
            self.assertEqual(restored.messages[:-1], history)
            self.assertEqual(len(restored.compaction_failures), 2)
            resumed = Agent(Model(), Environment(root), max_context_tokens=6000,
                            context_settings=ContextSettings(keep_recent_turns=1)).run("", resume=path, output=path)
            self.assertEqual(resumed.status, "submitted")
            self.assertEqual(len(read_session(path)["compaction_failures"]), 2)

    def test_compacted_session_restores_pairs_and_continues_after_query_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            history = initial(root, text="Earlier findings. " * 1800)
            model = Model(fail_query=True)
            agent = agent_with_history(root, model, history)
            path = root / "session.jsonl"
            with self.assertRaisesRegex(RuntimeError, "query unavailable"):
                agent.run("Continue", output=path)
            restored, task = RunResult.load_for_resume(path, root)
            self.assertEqual(restored.messages[-3:-1], history[-2:])
            self.assertEqual(restored.compactions[0].cost_usd, 0.012)
            assert_pairs(self, restored.messages)
            continued = Agent(Model(), Environment(root), max_context_tokens=6000,
                              context_settings=ContextSettings(keep_recent_turns=1)).run(task, resume=path, output=path)
            self.assertEqual(continued.status, "submitted")
            events = read_events(path)
            self.assertEqual([e["parent_id"] for e in events], [None] + [e["id"] for e in events[:-1]])
            self.assertTrue(any(e["type"] == "message" and e["message"].get("content") == history[2]["content"]
                                for e in events))

    def test_summary_failure_after_micro_keeps_original_tool_output_recoverable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            history = initial(root, text="Important facts. " * 2000, old_output="full report " * 3000)
            agent = agent_with_history(root, Model(fail_summary=True), history)
            path = root / "session.jsonl"
            with self.assertRaisesRegex(RuntimeError, "summary unavailable"):
                agent.run("Continue", output=path)
            events = read_events(path)
            raw = next(e["message"] for e in events if e["type"] == "message"
                       and e["message"].get("tool_call_id") == "old")
            self.assertEqual(raw, history[-3])
            cleaned = next(e for e in events if e["type"] == "microcompaction")
            self.assertEqual(Path(cleaned["changes"][0]["output_file"]).read_text(), raw["content"])
            restored, _ = RunResult.load_for_resume(path, root)
            assert_pairs(self, restored.messages)
            self.assertFalse(restored.compactions)

    def test_nonreducing_summaries_are_not_committed_and_usage_is_still_counted(self):
        class NonReducing(Model):
            def summarize(self, conversation, window):
                self.sources.append(conversation)
                return SummaryReply("Too large " * 10000, TokenUsage(10, 10, 20), 0.5)

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            history = initial(root, text="Original facts. " * 2000)
            agent = agent_with_history(root, NonReducing(), history)
            path = root / "session.jsonl"
            with self.assertRaisesRegex(ContextBudgetError, "did not reduce"):
                agent.run("Continue", output=path)
            self.assertEqual(agent._session.messages[:-1], history)
            self.assertEqual(agent._session.token_totals["total_tokens"], 20)
            state = read_session(path)
            self.assertEqual(len(state["compaction_failures"]), 1)
            self.assertEqual(state["compaction_failures"][0]["cost_usd"], 0.5)

    def test_checkpoint_failure_does_not_repeat_a_completed_summary_call(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = Model()
            history = initial(root, text="Original facts. " * 2000)
            agent = agent_with_history(root, model, history)
            path = root / "session.jsonl"
            original_save = RunResult.save
            saves = 0

            def failing_save(result, destination):
                nonlocal saves
                saves += 1
                if saves == 3:
                    raise OSError("disk full")
                original_save(result, destination)

            with patch.object(RunResult, "save", failing_save), self.assertRaisesRegex(OSError, "disk full"):
                agent._prepare_context(agent._session, path, 0)
            self.assertEqual(len(model.sources), 1)
            self.assertTrue(any(e["type"] == "message" and e["message"].get("content") == history[2]["content"]
                                for e in read_events(path)))

    def test_provider_limit_cleans_first_and_never_retries_forever(self):
        class ProviderModel(Model):
            def query(self, messages):
                self.inputs.append(deepcopy(messages))
                if len(self.inputs) == 1:
                    raise litellm.ContextWindowExceededError("Too much", "test", "openai")
                return TextReply({"role": "assistant", "content": "Done"}, "Done")

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = ProviderModel()
            agent = agent_with_history(root, model, initial(root, old_output="report " * 1000))
            agent.max_context_tokens = 100000
            agent.run("Continue")
            self.assertFalse(model.sources)
            self.assertEqual(len(model.inputs), 2)
            assert_pairs(self, model.inputs[-1])

            class AlwaysLimited(ProviderModel):
                def query(self, messages):
                    self.inputs.append(deepcopy(messages))
                    raise litellm.ContextWindowExceededError("Too much", "test", "openai")

            model = AlwaysLimited()
            agent = Agent(model, Environment(root), max_context_tokens=100000,
                          context_settings=ContextSettings(keep_recent_turns=0))
            agent._session = RunResult("submitted", 3, initial(root, text="Older facts. " * 1000),
                                       project_directory=str(root), current_task="Inspect")
            with self.assertRaises(ContextBudgetError):
                agent.run("Continue")
            self.assertLessEqual(len(model.sources), 2)
            self.assertLessEqual(len(model.inputs), 4)

    def test_repeated_successful_compactions_reset_attempt_budget(self):
        class LongAnswers(Model):
            def query(self, messages):
                self.inputs.append(deepcopy(messages))
                return TextReply({"role": "assistant", "content": "Work log. " * 3000}, "Long answer")

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = LongAnswers()
            agent = Agent(model, Environment(root), max_context_tokens=6000,
                          context_settings=ContextSettings(keep_recent_turns=0))
            for index in range(4):
                result = agent.run(f"Task {index}")
                self.assertEqual(result.status, "submitted")
            self.assertEqual(len(model.inputs), 4)
            self.assertEqual(len(model.sources), 3)

    def test_output_limit_runs_before_next_query_and_raw_result_remains_in_journal(self):
        class BashModel(Model):
            def query(self, messages):
                self.inputs.append(deepcopy(messages))
                if len(self.inputs) == 1:
                    return parse_reply(pair("large", "unused")[0])
                return TextReply({"role": "assistant", "content": "Done"}, "Done")

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = BashModel()
            path = root / "session.jsonl"
            Agent(model, Environment(root, "log " * 20000),
                  context_settings=ContextSettings(tool_output_max_chars=1500)).run("Read", output=path)
            message = model.inputs[-1][-1]
            self.assertLessEqual(len(message["content"]), 1500)
            content = json.loads(message["content"])
            artifact = Path(content["output_file"])
            self.assertEqual(json.loads(artifact.read_text())["output"], "log " * 20000)
            self.assertEqual(content["returncode"], 0)
            assert_pairs(self, model.inputs[-1])
            events = read_events(path)
            raw = next(e for e in events if e["type"] == "message" and e["message"].get("tool_call_id") == "large")
            self.assertEqual(json.loads(raw["message"]["content"])["output"], "log " * 20000)
            self.assertTrue(any(e["type"] == "tool_output_limit" for e in events))

    def test_error_preview_preserves_middle_diagnostic_and_tail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            original = "head\n" + "noise\n" * 3000 + "RuntimeError: missing CUDA\n" + "noise\n" * 3000 + "final failure\n"
            message = pair("failed", original, 1)[1]
            preview, _ = limit_tool_message(message, "bash", 1500,
                                            lambda text: save_tool_output(root, "test", text))
            data = json.loads(preview["content"])
            self.assertEqual(data["returncode"], 1)
            self.assertIn("RuntimeError: missing CUDA", data["output"])
            self.assertIn("final failure", data["output"])
            self.assertLessEqual(len(preview["content"]), 1500)

    @unittest.skipUnless(sys.platform == "darwin", "macOS sandbox-exec required")
    def test_archived_output_is_readable_by_sandbox_bash(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = save_tool_output(root, "test", '{"output":"complete result"}')
            result = LocalEnvironment(root).execute(f"cat {shlex.quote(str(path))}")
            self.assertEqual(result.returncode, 0, result.output)
            self.assertEqual(json.loads(result.output)["output"], "complete result")

    def test_budget_includes_schema_reserves_usage_correction_and_model_output_limit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            settings = ContextSettings(reserved_output_tokens=200, safety_margin_tokens=100)
            model = LitellmModel("openai/test", "http://localhost", "key")
            agent = Agent(model, Environment(root), max_context_tokens=10000, context_settings=settings)
            result = RunResult("running", 0, initial(root))
            raw = agent._request_size(result, calibrated=False)
            self.assertGreater(raw, estimate_tokens(result.messages))
            self.assertEqual(settings.input_limit(10000), 9700)
            result.model_calls.append(ModelCall(1, 0, TokenUsage(prompt_tokens=raw * 2), raw))
            self.assertEqual(agent._request_size(result), raw)
            result.model_calls.extend(ModelCall(step, 0, TokenUsage(prompt_tokens=raw * 2), raw) for step in (2, 3))
            self.assertEqual(agent._request_size(result), raw * 2)
            result.status = "error"
            result.project_directory = str(root)
            path = root / "session.jsonl"
            result.save(path)
            restored, _ = RunResult.load_for_resume(path, root)
            self.assertEqual(agent._request_size(restored), raw * 2)
            message = SimpleNamespace(model_dump=lambda **kw: {"role": "assistant", "content": "Done"})
            response = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)
            with patch.object(litellm, "completion", return_value=response) as completion:
                model.query(result.messages)
                self.assertEqual(completion.call_args.kwargs["max_tokens"], 200)

    def test_summary_request_budget_and_invalid_response_preserve_billed_usage(self):
        messages = [{"role": "system", "content": "system"},
                    {"role": "assistant", "content": '\\"' * 20000}]
        source = summary_source(messages, 3000, safety_margin=100)
        self.assertLess(estimate_tokens([{"role": "system", "content": SUMMARY_INSTRUCTION},
                                        {"role": "user", "content": source}]), 1951)
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))],
                                   usage={"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
                                   _hidden_params={"response_cost": 0.01})
        model = LitellmModel("openai/test", "http://localhost", "key")
        with patch.object(litellm, "completion", return_value=response) as completion:
            with self.assertRaises(ValueError) as caught:
                model.summarize(source, 3000)
            self.assertEqual(caught.exception.usage.total_tokens, 22)
            self.assertEqual(caught.exception.cost_usd, 0.01)
            instruction = completion.call_args.kwargs["messages"][0]["content"]
            for heading in ("User goals", "Completed work", "Modified files", "Key errors",
                            "Design decisions", "Unfinished tasks", "Next actions"):
                self.assertIn(heading, instruction)

    def test_cleanup_prioritizes_success_and_preserves_two_recent_interactions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            messages = initial(root, old_output="success " * 2000)
            messages[2:2] = pair("failed", "RuntimeError: diagnostic\n" * 1000, 1)
            messages.extend(pair("newest", "newest output"))
            settings = ContextSettings(keep_recent_turns=2)
            cleaned, changes = microcompact(messages, settings, estimate_tokens(messages) - 1000,
                                             estimate_tokens, lambda text: save_tool_output(root, "test", text))
            self.assertEqual([item["tool_call_id"] for item in changes], ["old"])
            self.assertEqual(cleaned[3], messages[3])
            older, recent = split_for_summary(cleaned, 2)
            self.assertFalse(any(item.get("tool_call_id") in {"recent", "newest"} for item in older))
            self.assertEqual(recent[-4:], messages[-4:])
            assert_pairs(self, recent)

    def test_context_settings_are_optional_validated_and_loaded_from_shared_file(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            path = home / ".repopilot" / "settings.json"
            path.parent.mkdir()
            settings = {"model": "openai/test", "api_base": "https://example.com/v1", "api_key": "key",
                        "max_context_tokens": 10000,
                        "context": {"keep_recent_turns": 2, "micro_threshold": 0.5, "summary_threshold": 0.75}}
            path.write_text(json.dumps(settings))
            self.assertEqual(load_settings(home, include_context=True)[-1].keep_recent_turns, 2)
            for context in ({"keep_recent_turns": True}, {"micro_threshold": 0.9},
                            {"max_compaction_attempts": 0}, {"reserved_output_tokens": 20000}, {"typo": 1}):
                settings["context"] = context
                path.write_text(json.dumps(settings))
                with self.subTest(context=context), self.assertRaises(typer.BadParameter):
                    load_settings(home, include_context=True)


if __name__ == "__main__":
    unittest.main()
