import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.agent import Agent
from repopilot.environment import LocalEnvironment
from repopilot.model import FinishReply, ModelReply


class ScriptedModel:
    def query(self, messages: list[dict]) -> ModelReply | FinishReply:
        if len(messages) == 2:
            return ModelReply(
                {"role": "assistant", "content": None}, "printf x > marker.txt", "write",
                progress="创建标记文件。",
            )
        assert json.loads(messages[-1]["content"]) == {"returncode": 0, "output": ""}
        return FinishReply({"role": "assistant", "content": None}, "标记文件已创建。")


if len(sys.argv) == 2:
    result = Agent(ScriptedModel(), LocalEnvironment(Path(sys.argv[1]))).run("创建文件")
    assert result.status == "submitted" and result.steps == 2
    print(f"Summary: {result.summary}")
else:
    with TemporaryDirectory() as directory:
        result = subprocess.run(
            [sys.executable, __file__, directory],
            input="",
            text=True,
            capture_output=True,
            check=True,
        )
        assert (Path(directory) / "marker.txt").read_text() == "x"
        assert "Step 1: 创建标记文件。" in result.stdout
        assert "Summary: 标记文件已创建。" in result.stdout
        assert "  Command: printf x > marker.txt" in result.stdout
        assert "Press Enter" not in result.stdout
        print("PASS: agent runs commands without asking for approval")
