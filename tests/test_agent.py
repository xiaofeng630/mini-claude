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
            return ModelReply({"role": "assistant", "content": None}, "printf x >> marker.txt", "call-1")
        if len(messages) == 5:
            assert messages[-1] == {"role": "user", "content": "Command not executed. User feedback: 先不要执行"}
            assert json.loads(messages[-2]["content"]) == {
                "returncode": -1,
                "output": "Command rejected by user: 先不要执行",
            }
            return ModelReply({"role": "assistant", "content": None}, "printf x >> marker.txt", "call-2")
        assert messages[-1]["role"] == "tool"
        assert messages[-1]["tool_call_id"] == "call-2"
        assert json.loads(messages[-1]["content"]) == {"returncode": 0, "output": ""}
        return FinishReply({"role": "assistant", "content": None}, "第二次确认后已创建文件。")


if len(sys.argv) == 2:
    result = Agent(ScriptedModel(), LocalEnvironment(Path(sys.argv[1])), 3).run("创建文件")
    assert result.status == "submitted"
    assert result.steps == 3
    print(f"Summary: {result.summary}")
else:
    with TemporaryDirectory() as directory:
        result = subprocess.run(
            [sys.executable, __file__, directory],
            input="先不要执行\n\n",
            text=True,
            capture_output=True,
            check=True,
        )
        assert (Path(directory) / "marker.txt").read_text() == "x"
        assert "Summary: 第二次确认后已创建文件。" in result.stdout
        print(result.stdout)
        print("拒绝后重新确认测试通过！")
