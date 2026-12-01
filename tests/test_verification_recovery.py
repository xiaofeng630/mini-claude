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
            assert "Verification command" not in messages[1]["content"]
            return ModelReply({"role": "assistant", "content": None},
                              f"{sys.executable} test_value.py", "test")
        observation = json.loads(messages[-1]["content"])
        if len(messages) == 4:
            assert observation["returncode"] != 0
            return ModelReply({"role": "assistant", "content": None},
                              "printf fixed > value.txt", "fix")
        if len(messages) == 6:
            assert observation["returncode"] == 0
            return ModelReply({"role": "assistant", "content": None},
                              f"{sys.executable} test_value.py", "retest")
        assert observation == {"returncode": 0, "output": "PASS\n"}
        return FinishReply({"role": "assistant", "content": None}, "修复后测试通过")


if len(sys.argv) == 2:
    repo = Path(sys.argv[1])
    (repo / "value.txt").write_text("broken")
    (repo / "test_value.py").write_text(
        "from pathlib import Path\nassert Path('value.txt').read_text() == 'fixed'\nprint('PASS')\n"
    )
    result = Agent(ScriptedModel(), LocalEnvironment(repo)).run("修复 value.txt", output=repo / "run.json")
    assert result.status == "submitted" and result.steps == 4
    assert (repo / "value.txt").read_text() == "fixed"
    print("失败命令反馈给 Agent 后修复，并自行重跑测试：通过！")
else:
    with TemporaryDirectory() as directory:
        run = subprocess.run([sys.executable, __file__, directory], input="", text=True,
                             capture_output=True, check=True)
        saved = read_session(Path(directory) / "run.json")
        assert "verification" not in saved
        assert saved["status"] == "submitted" and saved["steps"] == 4
        assert "失败命令反馈给 Agent" in run.stdout
        print(run.stdout)
