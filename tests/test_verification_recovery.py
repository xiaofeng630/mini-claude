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
            assert "Verification command (run when you call finish): " in messages[1]["content"]
            assert "test_value.py" in messages[1]["content"]
            return FinishReply(
                {"role": "assistant", "tool_calls": [{"id": "finish-1", "function": {"name": "finish"}}]},
                "已经完成",
            )
        if len(messages) == 5:
            assert messages[-1]["content"].startswith("Independent verification failed: ")
            assert "test_value.py" in messages[-1]["content"]
            assert json.loads(messages[-2]["content"])["returncode"] != 0
            return ModelReply({"role": "assistant", "content": None}, "printf fixed > value.txt", "fix")
        assert json.loads(messages[-1]["content"])["returncode"] == 0
        return FinishReply(
            {"role": "assistant", "tool_calls": [{"id": "finish-2", "function": {"name": "finish"}}]},
            "修复后验证通过",
        )


if len(sys.argv) == 2:
    repo = Path(sys.argv[1])
    (repo / "value.txt").write_text("broken")
    (repo / "test_value.py").write_text("from pathlib import Path\nassert Path('value.txt').read_text() == 'fixed'\nprint('PASS')\n")
    verify = f"{sys.executable} test_value.py"
    result = Agent(ScriptedModel(), LocalEnvironment(repo), 3).run("修复 value.txt", verify)
    assert result.status == "submitted" and result.steps == 3
    assert result.verification is not None and result.verification.observation.output == "PASS\n"
    assert (repo / "value.txt").read_text() == "fixed"
    result.save(repo / "run.json")

    (repo / "value.txt").write_text("broken")
    limited = Agent(ScriptedModel(), LocalEnvironment(repo), 1).run("修复 value.txt", verify)
    assert limited.status == "step_limit" and limited.steps == 1
    assert limited.verification is not None and limited.verification.observation.returncode != 0
    print("验证失败后继续修复，以及步数耗尽的测试通过！")
else:
    with TemporaryDirectory() as directory:
        run = subprocess.run([sys.executable, __file__, directory], input="\n", text=True, capture_output=True, check=True)
        saved = json.loads((Path(directory) / "run.json").read_text())
        assert saved["verification"]["observation"] == {"output": "PASS\n", "returncode": 0}
        assert saved["messages"][3]["tool_call_id"] == "finish-1"
        assert "验证失败后继续修复" in run.stdout
        print(run.stdout)
