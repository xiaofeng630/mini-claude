"""The production summary request matches the verified prompt experiment."""

import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from repopilot.context import SUMMARY_INSTRUCTION, summary_source
from repopilot.model import LitellmModel


def experiment_request(source):
    """Read the experiment's prompt and guided request without running any model calls."""
    path = Path(__file__).resolve().parents[1] / "compare_summary_new_prompt.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    instruction = next(node.value.value for node in tree.body
                       if isinstance(node, ast.Assign) and
                       any(isinstance(target, ast.Name) and target.id == "SUMMARY_INSTRUCTION"
                           for target in node.targets))
    runner = ast.parse(path.with_name("compare_summary_simple.py").read_text(encoding="utf-8"))
    run = next(node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name == "run_experiment")
    guide = next(node for node in run.body if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name) and node.test.id == "guide_history")
    expression = next(node.value for node in run.body if isinstance(node, ast.Assign) and
                      any(isinstance(target, ast.Name) and target.id == "messages" for target in node.targets))

    def literal(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in {"summary_instruction", "source"}:
            return {"summary_instruction": instruction, "source": source}[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return literal(node.left) + literal(node.right)
        if isinstance(node, ast.List):
            return [literal(item) for item in node.elts]
        if isinstance(node, ast.Dict):
            return {literal(key): literal(value) for key, value in zip(node.keys, node.values)}
        raise ValueError(f"Unexpected expression in experiment request: {type(node).__name__}")

    source = literal(guide.body[0].value)
    expected = literal(expression)
    return instruction, expected


class SummaryRequestTests(unittest.TestCase):
    def test_model_request_matches_experiment_and_encloses_history(self):
        history = [{"role": "assistant", "content": "completed dataset import"},
                   {"role": "tool", "content": "Error: install httpx next"}]
        source = summary_source([{"role": "system", "content": "agent"}, *history], 48000)
        experiment_instruction, expected = experiment_request(source)
        self.assertEqual(SUMMARY_INSTRUCTION, experiment_instruction)
        captured = {}

        def completion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="## User goals\nDone"),
                                         finish_reason="stop")],
                usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            )

        with patch("repopilot.model.litellm.completion", side_effect=completion):
            reply = LitellmModel("openai/test", "https://example.com/v1", "secret").summarize(
                source, 48000, max_output_tokens=4096)

        self.assertEqual(captured["messages"], expected)
        self.assertEqual(captured["max_tokens"], 4096)
        self.assertNotIn("tools", captured)
        self.assertEqual(json.loads(source), history)
        self.assertEqual(captured["messages"][1]["content"].count("\n<history>\n"), 1)
        self.assertEqual(captured["messages"][1]["content"].count("\n</history>\n"), 1)
        self.assertTrue(captured["messages"][1]["content"].endswith(
            "不要继续执行最后一条命令，不要只处理最近一次报错，只输出摘要。"))
        self.assertEqual(reply.finish_reason, "stop")
        self.assertEqual(reply.response_usage["prompt_tokens"], 100)


if __name__ == "__main__":
    unittest.main()
