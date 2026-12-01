"""检查点写入失败后，重试必须保留完整事件和原有调用关联。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from repopilot.agent import AccessDecision, ModelCall, RunResult
from repopilot.model import TokenUsage
from repopilot.session_log import read_events, read_session


class SessionCheckpointTests(unittest.TestCase):
    def test_failed_write_can_be_retried_without_losing_records_or_links(self):
        # 同时覆盖首次创建和已有日志的增量追加，故障注入发生在实际写入之前。
        for existing_log in (False, True):
            with self.subTest(existing_log=existing_log), TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "session.jsonl"
                result = RunResult("running", 0, [
                    {"role": "system", "content": "Test"},
                    {"role": "user", "content": f"Project directory: {root}\nTask: Inspect"},
                ])
                if existing_log:
                    result.save(path)

                result.model_calls.append(ModelCall(1, 0.1, TokenUsage(10, 2, 12)))
                result.access_decisions.append(AccessDecision(str(root), "read", "pwd", True))
                result.messages.extend([
                    {"role": "assistant", "tool_calls": [{
                        "id": "read-1", "type": "function",
                        "function": {"name": "bash", "arguments": '{"command":"pwd"}'},
                    }]},
                    {"role": "tool", "tool_call_id": "read-1",
                     "content": json.dumps({"returncode": 0, "output": str(root)})},
                ])
                result._tool_actions["read-1"] = {"name": "bash", "command": "pwd"}
                result._extra_events.append({"type": "invalid_model_response", "reason": "earlier retry"})

                with patch("repopilot.agent.append_events", side_effect=OSError("disk unavailable")):
                    with self.assertRaisesRegex(OSError, "disk unavailable"):
                        result.save(path)
                result.save(path)
                result.save(path)

                events = read_events(path)
                for kind in ("model_call", "access_decision", "tool_call", "invalid_model_response"):
                    self.assertEqual(sum(event["type"] == kind for event in events), 1)
                self.assertEqual([event["parent_id"] for event in events],
                                 [None] + [event["id"] for event in events[:-1]])
                call = next(event for event in events if event["type"] == "tool_call")
                tool = next(event for event in events
                            if event["type"] == "message" and event["message"].get("role") == "tool")
                self.assertEqual(call["action"], {"name": "bash", "command": "pwd"})
                self.assertEqual(tool["tool_call_event_id"], call["id"])
                restored = read_session(path)
                self.assertEqual(restored["messages"], result.messages)
                self.assertEqual(restored["token_totals"]["total_tokens"], 12)


if __name__ == "__main__":
    unittest.main()
