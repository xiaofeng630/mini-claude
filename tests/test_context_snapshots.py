"""Compaction snapshots preserve the Agent's existing journal and replay behavior."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from repopilot.agent import Agent, RunResult
from repopilot.context import ContextSettings
from repopilot.model import SummaryReply
from repopilot.session_log import read_events, read_session

SYSTEM = {"role": "system", "content": "Local coding agent\n    Preserve indentation"}
USER = {"role": "user", "content": "Inspect the project"}
CALL = {"role": "assistant", "content": None, "reasoning_content": "Read first",
        "tool_calls": [{"id": "call-1", "type": "function", "function": {
            "name": "bash", "arguments": '{"command":"cat agent.py"}',
        }}]}
TOOL = {"role": "tool", "tool_call_id": "call-1", "name": "bash",
        "content": '{"returncode": 0, "output": "first\\n    second"}'}
BASE = [SYSTEM, USER, CALL, TOOL]


class SnapshotLoggingTests(unittest.TestCase):
    def test_actual_limit_micro_and_summary_boundaries_and_resume_state(self):
        class Model:
            def __init__(self):
                self.calls = 0

            def summarize(self, source, window):
                self.calls += 1
                return SummaryReply("Read original output. Continue inspecting.")

        with TemporaryDirectory() as directory, patch.object(Path, "home", return_value=Path(directory)):
            root = Path(directory)
            model = Model()
            settings = ContextSettings(keep_recent_turns=0)
            agent = Agent(model, SimpleNamespace(cwd=root), max_context_tokens=100000,
                          context_settings=settings)
            history = deepcopy(BASE)
            history[-1]["content"] = json.dumps({"returncode": 0, "output": "report\n" * 10000})
            result = RunResult("running", 1, history, project_directory=str(root), current_task="Inspect")
            path = root / "run.jsonl"
            original = deepcopy(result.messages)
            agent._limit_tool_output(result, "bash", path)
            result.save(path)
            limited = deepcopy(result.messages)
            agent._prepare_context(result, path, 0, force=True)
            micro = deepcopy(result.messages)
            agent._compact(result, "provider_limit", path)
            summary = deepcopy(result.messages)

            events = read_events(path)
            updates = [e for e in events if e["type"] == "context_update"]
            markers = [e for e in events if e["type"] in {"compaction", "microcompaction", "tool_output_limit"}]
            self.assertEqual(len(updates), 3)
            self.assertEqual([e["change_event_id"] for e in updates], [e["id"] for e in markers])
            self.assertEqual([e["before_messages"] for e in updates], [original, limited, micro])
            self.assertEqual([e["messages"] for e in updates], [limited, micro, summary])
            self.assertEqual(model.calls, 1)  # Only the originally requested summary call.
            self.assertEqual(read_session(path)["messages"], summary)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
