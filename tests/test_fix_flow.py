import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.session_log import read_session
from repopilot.agent import Agent
from repopilot.environment import LocalEnvironment
from repopilot.model import FinishReply, ModelReply


class ScriptedModel:
    def query(self, messages: list[dict]) -> ModelReply | FinishReply:
        if len(messages) == 2:
            return ModelReply({"role": "assistant", "content": None}, "cat calculator.py", "read")
        observation = json.loads(messages[-1]["content"])
        if len(messages) == 4:
            assert "return a - b" in observation["output"]
            return ModelReply(
                {"role": "assistant", "content": None},
                "printf 'def add(a, b):\\n    return a + b\\n' > calculator.py",
                "edit",
            )
        if len(messages) == 6:
            assert observation["returncode"] == 0
            return ModelReply({"role": "assistant", "content": None}, "python test_calculator.py", "test")
        assert observation == {"returncode": 0, "output": "PASS\n"}
        return FinishReply({"role": "assistant", "content": None}, "已修复加法，并运行测试通过。")


if len(sys.argv) == 2:
    environment = LocalEnvironment(Path(sys.argv[1]))
    result = Agent(ScriptedModel(), environment).run("修复 add 的计算错误")
    assert result.status == "submitted"
    assert result.steps == 4
    result.save(Path(sys.argv[1]) / "run.json")
    print(f"Summary: {result.summary}")
else:
    with TemporaryDirectory() as directory:
        repo = Path(directory)
        (repo / "calculator.py").write_text("def add(a, b):\n    return a - b\n")
        (repo / "test_calculator.py").write_text(
            "from calculator import add\nassert add(2, 3) == 5\nprint('PASS')\n"
        )
        result = subprocess.run(
            [sys.executable, __file__, directory],
            input="",
            text=True,
            capture_output=True,
            check=True,
        )
        assert "return a + b" in (repo / "calculator.py").read_text()
        saved = read_session(repo / "run.json")
        assert json.loads(saved["messages"][-3]["content"]) == {"returncode": 0, "output": "PASS\n"}
        assert "Summary: 已修复加法，并运行测试通过。" in result.stdout
        print(result.stdout)
        print("完整修复流程测试通过！")
