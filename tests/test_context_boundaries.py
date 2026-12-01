"""完整交互、摘要预算、二级清理及 Usage 异常的边界回归。"""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import litellm

from repopilot.agent import Agent, ModelCall, RunResult
from repopilot.context import (ContextBudgetError, ContextSettings, estimate_tokens, history_cutoff,
                              microcompact, split_for_summary, usage_correction)
from repopilot.model import LitellmModel, SummaryReply, TextReply, TokenUsage
from repopilot.session_log import read_events, read_session
from repopilot.storage import save_tool_output


def user(text):
    return {"role": "user", "content": text}


def pair(identifier, output="report", code=0):
    return [{"role": "assistant", "tool_calls": [{
        "id": identifier, "type": "function", "function": {"name": "bash", "arguments": '{}'},
    }]}, {"role": "tool", "tool_call_id": identifier,
          "content": json.dumps({"returncode": code, "output": output})}]


def assert_pairs(test, messages):
    calls = [call["id"] for message in messages for call in message.get("tool_calls") or []]
    results = [message["tool_call_id"] for message in messages if message.get("role") == "tool"]
    test.assertCountEqual(calls, results)


class Model:
    def __init__(self, summary="Completed: read earlier logs. Next: continue the original request.", fail_query=False):
        self.summary = summary
        self.sources = []
        self.requests = []
        self.fail_query = fail_query

    def summarize(self, source, window):
        self.sources.append(source)
        return SummaryReply(self.summary, TokenUsage(20, 7, 27), 0.01)

    def query(self, messages):
        self.requests.append(deepcopy(messages))
        if self.fail_query:
            raise RuntimeError("query unavailable")
        return TextReply({"role": "assistant", "content": "Done"}, "Done")


def make_agent(root, model, *, keep=0, window=6000):
    return Agent(model, SimpleNamespace(cwd=root), max_context_tokens=window,
                 context_settings=ContextSettings(keep_recent_turns=keep))


class ContextBoundaryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        home_patch = patch.object(Path, "home", return_value=Path(temporary.name).resolve())
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def test_cut_keeps_user_with_its_reply_and_a_pending_request(self):
        messages = [{"role": "system", "content": "system"}, user("Task: first"), *pair("first"),
                    user("Task: second"), *pair("second"), user("Task: third")]
        self.assertEqual(history_cutoff(messages, 1), 4)
        older, recent = split_for_summary(messages, 1, "third")
        self.assertEqual(recent, messages[4:])
        self.assertNotIn(user("Task: second"), older)
        assert_pairs(self, older)
        assert_pairs(self, recent)

    def test_multicall_results_form_one_complete_unit_and_incomplete_unit_is_protected(self):
        assistant = {"role": "assistant", "tool_calls": [
            {"id": name, "function": {"name": "bash", "arguments": '{}'}} for name in ("a", "b")
        ]}
        results = [{"role": "tool", "tool_call_id": name, "content": '{}'} for name in ("b", "a")]
        messages = [{"role": "system", "content": "system"}, user("Task: old"), *pair("old"),
                    user("Task: new"), assistant, *results]
        self.assertEqual(history_cutoff(messages, 1), 4)
        older, recent = split_for_summary(messages, 1, "new")
        assert_pairs(self, older)
        assert_pairs(self, recent)
        incomplete = messages[:-1] + [user("Invalid response: retry")]
        self.assertEqual(history_cutoff(incomplete, 0), 4)
        self.assertEqual(history_cutoff(incomplete, 1), 1)
        original = deepcopy(incomplete)
        split_for_summary(incomplete, 0, "new")
        self.assertEqual(incomplete, original)

    def test_original_task_is_pinned_instead_of_internal_user_feedback(self):
        request = user("Project directory: /project\nTask: build the app\nKeep the API unchanged")
        messages = [{"role": "system", "content": "system"}, request, *pair("old"), *pair("new"),
                    user("Invalid response: use one tool"), user("[RepoPilot] interrupted")]
        older, recent = split_for_summary(messages, 1, "build the app\nKeep the API unchanged")
        self.assertEqual(recent[0], request)
        self.assertEqual(recent.count(request), 1)
        self.assertIn(messages[-1], recent)
        assert_pairs(self, older)
        assert_pairs(self, recent)
        legacy = [messages[0], user("Project directory: /project\nThe following is a summary of earlier conversation"),
                  *pair("new"), user("Invalid response: retry")]
        _, restored_recent = split_for_summary(legacy, 0, "original task stored in metadata")
        self.assertIn(user("Task: original task stored in metadata"), restored_recent)

    def test_original_request_and_pairs_survive_compaction_error_and_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = user(f"Project directory: {root}\nTask: Original request\nDo not change the API")
            history = [{"role": "system", "content": "system"}, request,
                       {"role": "assistant", "content": "Earlier findings " * 3000},
                       *pair("old"), *pair("recent"), user("Invalid response: retry")]
            result = RunResult("error", 3, history, project_directory=str(root),
                               current_task="Original request\nDo not change the API")
            path = root / "session.jsonl"
            result.save(path)
            model = Model(fail_query=True)
            agent = make_agent(root, model, keep=1)
            with self.assertRaisesRegex(RuntimeError, "query unavailable"):
                agent.run("", resume=path, output=path)
            restored, task = RunResult.load_for_resume(path, root)
            self.assertIn(request, restored.messages)
            self.assertEqual(restored.messages.count(request), 1)
            self.assertEqual(task, result.current_task)
            assert_pairs(self, restored.messages)
            record = restored.compactions[0]
            self.assertLessEqual(record.estimated_tokens_after, record.target_tokens)
            resumed_model = Model()
            resumed = make_agent(root, resumed_model, keep=1).run("", resume=path, output=path)
            self.assertEqual(resumed.status, "submitted")
            self.assertFalse(resumed_model.sources)
            self.assertIn(request, resumed_model.requests[0])
            self.assertTrue(any(e["type"] == "message" and e["message"] == request for e in read_events(path)))

    def test_smaller_but_unsafe_summary_is_not_committed_or_repeated(self):
        for size in (12000, 18000):
            with self.subTest(size=size), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                model = Model("summary " + "S" * size)
                history = [{"role": "system", "content": "system"}, user(f"Project directory: {root}\nTask: First"),
                           {"role": "assistant", "content": "original facts " * 4000}]
                agent = make_agent(root, model)
                agent._session = RunResult("submitted", 1, deepcopy(history), project_directory=str(root), current_task="First")
                path = root / "session.jsonl"
                with self.assertRaisesRegex(ContextBudgetError, "safe compaction target"):
                    agent.run("Continue", output=path)
                self.assertEqual(len(model.sources), 1)
                self.assertFalse(model.requests)
                self.assertEqual(agent._session.messages[:-1], history)
                self.assertFalse(agent._session.compactions)
                failure = agent._session.compaction_failures[0]
                self.assertLess(failure["candidate_tokens"], failure["estimated_tokens_before"])
                self.assertGreater(failure["candidate_tokens"], failure["target_tokens"])
                self.assertEqual(agent._session.token_totals["total_tokens"], 27)
                self.assertEqual(read_session(path)["status"], "error")
                recovered = make_agent(root, Model()).run("", resume=path, output=path)
                self.assertEqual(recovered.status, "submitted")

    def test_protected_content_exceeding_budget_does_not_call_summary_model(self):
        for size in (12000, 21000):
            with self.subTest(size=size), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                model = Model()
                history = [{"role": "system", "content": "system"}, user(f"Project directory: {root}\nTask: First"),
                           {"role": "assistant", "content": "earlier facts " * 2000}, *pair("recent", "R" * size)]
                agent = make_agent(root, model, keep=1)
                agent._session = RunResult("submitted", 2, deepcopy(history), project_directory=str(root), current_task="First")
                path = root / "session.jsonl"
                with self.assertRaisesRegex(ContextBudgetError, "Recent interactions"):
                    agent.run("Continue", output=path)
                self.assertFalse(model.sources)
                self.assertFalse(model.requests)
                self.assertEqual(agent._session.messages[:-1], history)
                self.assertFalse(agent._session.compaction_failures[0]["model_called"])
                restored, _ = RunResult.load_for_resume(path, root)
                assert_pairs(self, restored.messages)

    def test_summary_provider_limit_is_not_retried_with_identical_input(self):
        class LimitedSummary(Model):
            def summarize(self, source, window):
                self.sources.append(source)
                raise litellm.ContextWindowExceededError("summary too large", "test", "openai")

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = LimitedSummary()
            agent = make_agent(root, model)
            history = [{"role": "system", "content": "system"}, user(f"Project directory: {root}\nTask: First"),
                       {"role": "assistant", "content": "old findings " * 3000}]
            agent._session = RunResult("submitted", 1, deepcopy(history), current_task="First")
            with self.assertRaisesRegex(ContextBudgetError, "provider context limit"):
                agent.run("Continue")
            self.assertEqual(len(model.sources), 1)
            self.assertEqual(agent._session.messages[:-1], history)
            self.assertEqual(len(agent._session.compaction_failures), 1)
            self.assertFalse(model.requests)

    def test_real_summary_request_uses_available_summary_output_budget(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = LitellmModel("openai/test", "http://localhost", "key")
            agent = make_agent(root, model, keep=1, window=10000)
            history = [{"role": "system", "content": "system"}, user(f"Project directory: {root}\nTask: First"),
                       {"role": "assistant", "content": "history " * 5000}, *pair("recent", "R" * 13000)]
            result = RunResult("running", 1, history, project_directory=str(root), current_task="First")
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Earlier work recorded."))], usage=None)
            with patch.object(litellm, "completion", return_value=response) as completion:
                record = agent._compact(result, "automatic", None)
            self.assertLessEqual(record.estimated_tokens_after, record.target_tokens)
            self.assertGreater(completion.call_args.kwargs["max_tokens"], 0)
            self.assertLess(completion.call_args.kwargs["max_tokens"], 1000)

    def test_deep_cleanup_is_optional_keeps_recent_and_reuses_complete_original_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            messages = [{"role": "system", "content": "system"}, user(f"Project directory: {root}\nTask: Inspect")]
            for index in range(5):
                messages.extend(pair(str(index), ("RuntimeError: missing CUDA\n" if index == 0 else "log\n") + "data " * 3000,
                                     1 if index == 0 else 0))
            archive = lambda text: save_tool_output(root, "test", text)
            first, _ = microcompact(messages, ContextSettings(keep_recent_turns=1), 0, estimate_tokens, archive)
            files = {m["tool_call_id"]: json.loads(m["content"])["output_file"] for m in first[:-2] if m.get("role") == "tool"}
            unchanged, changes = microcompact(first, ContextSettings(keep_recent_turns=1), 0, estimate_tokens, archive)
            self.assertEqual(unchanged, first)
            self.assertFalse(changes)
            enabled = ContextSettings(keep_recent_turns=1, micro_deep_after_turns=3)
            second, changes = microcompact(first, enabled, 0, estimate_tokens,
                                           lambda text: self.fail("Original path must be reused"))
            self.assertEqual({change["tool_call_id"] for change in changes}, {"0", "1"})
            self.assertTrue(all(change["level"] == "status" for change in changes))
            self.assertEqual(second[-2:], messages[-2:])
            for message in second:
                if message.get("role") != "tool" or message["tool_call_id"] not in {"0", "1"}:
                    continue
                payload = json.loads(message["content"])
                self.assertEqual(payload["output_file"], files[message["tool_call_id"]])
                self.assertEqual(payload["output_compacted"], "status")
                self.assertLessEqual(len(message["content"]), enabled.micro_status_max_chars)
                original = next(item for item in messages if item.get("tool_call_id") == message["tool_call_id"])
                self.assertEqual(Path(payload["output_file"]).read_text(), original["content"])
                if message["tool_call_id"] == "0":
                    self.assertEqual(payload["returncode"], 1)
                    self.assertIn("RuntimeError", payload["output"])
            assert_pairs(self, second)
            self.assertEqual(microcompact(second, enabled, 0, estimate_tokens, archive), (second, []))

    def test_deep_cleanup_events_and_resume_require_no_summary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            messages = [{"role": "system", "content": "system"}, user(f"Project directory: {root}\nTask: Inspect")]
            for index in range(5):
                messages.extend(pair(str(index), f"log {index}\n" + "output " * 3000))
            result = RunResult("running", 5, messages, project_directory=str(root), current_task="Inspect")
            model = Model()
            agent = make_agent(root, model, keep=1, window=100000)
            path = root / "session.jsonl"
            agent._prepare_context(result, path, 0, force=True)
            agent.context_settings = ContextSettings(keep_recent_turns=1, micro_deep_after_turns=3)
            agent._prepare_context(result, path, 0, force=True)
            self.assertFalse(model.sources)
            result.status = "error"
            result.save(path)
            events = read_events(path)
            micro = [event for event in events if event["type"] == "microcompaction"]
            self.assertEqual(len(micro), 2)
            self.assertTrue(all(item["level"] == "status" for item in micro[-1]["changes"]))
            restored, _ = RunResult.load_for_resume(path, root)
            assert_pairs(self, restored.messages)
            for item in micro[-1]["changes"]:
                self.assertTrue(Path(item["output_file"]).is_file())
            resumed = make_agent(root, model, keep=1, window=100000).run("", resume=path, output=path)
            self.assertEqual(resumed.status, "submitted")
            self.assertFalse(model.sources)
            calls = {e["tool_call_id"]: e["id"] for e in read_events(path) if e["type"] == "tool_call"}
            for event in read_events(path):
                if event["type"] == "message" and event["message"].get("role") == "tool":
                    self.assertEqual(event["tool_call_event_id"], calls[event["message"]["tool_call_id"]])

    def test_usage_correction_resists_outliers_recovers_and_survives_resume(self):
        self.assertEqual(usage_correction([(100, 10**100)]), 1)
        self.assertEqual(usage_correction([(100, 100)] * 8 + [(100, 10**100)]), 1)
        self.assertEqual(usage_correction([(100, 900)] * 3), 2)
        self.assertEqual(usage_correction([(100, 900)] * 3 + [(100, 100)] * 9), 1)
        self.assertEqual(usage_correction([(100, float('inf')), (100, float('nan')), (0, 100),
                                           (True, 100), (100, True), (100, None)]), 1)
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            agent = make_agent(root, Model())
            result = RunResult("error", 1, [{"role": "system", "content": "system"},
                                          user(f"Project directory: {root}\nTask: Inspect")],
                               project_directory=str(root), current_task="Inspect")
            raw = agent._request_size(result, calibrated=False)
            result.model_calls = [ModelCall(i, 0, TokenUsage(prompt_tokens=raw), raw) for i in range(5)]
            result.model_calls.append(ModelCall(6, 0, TokenUsage(prompt_tokens=raw * 1000000), raw))
            self.assertEqual(agent._request_size(result), raw)
            path = root / "session.jsonl"
            result.save(path)
            restored, _ = RunResult.load_for_resume(path, root)
            self.assertEqual(agent._request_size(restored), raw)
            self.assertEqual(restored.model_calls[-1].usage.prompt_tokens, raw * 1000000)

    def test_oversized_original_task_is_not_truncated_to_make_a_summary_fit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            task = "Keep these original requirements: " + "requirement " * 3000
            request = user(f"Project directory: {root}\nTask: {task}")
            history = [{"role": "system", "content": "system"}, request,
                       {"role": "assistant", "content": "earlier findings " * 2000},
                       *pair("recent"), user("Invalid response: retry")]
            result = RunResult("running", 2, deepcopy(history), current_task=task)
            model = Model()
            with self.assertRaisesRegex(ContextBudgetError, "original task exceed"):
                make_agent(root, model, keep=1)._compact(result, "automatic", None)
            self.assertFalse(model.sources)
            self.assertEqual(result.messages, history)

    def test_deep_cleanup_settings_validate_optional_age_and_size(self):
        self.assertIsNone(ContextSettings().micro_deep_after_turns)
        self.assertEqual(ContextSettings.from_dict({"micro_deep_after_turns": 12}).micro_deep_after_turns, 12)
        for invalid in ({"micro_deep_after_turns": True}, {"micro_deep_after_turns": -1},
                        {"micro_deep_after_turns": 1.5}, {"micro_status_max_chars": 255}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ContextSettings.from_dict(invalid)


if __name__ == '__main__':
    unittest.main()
