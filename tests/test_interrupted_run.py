import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.agent import Agent
from repopilot.environment import LocalEnvironment
from repopilot.model import ModelReply


class FailingModel:
    def __init__(self, output: Path):
        self.output = output

    def query(self, messages: list[dict]) -> ModelReply:
        saved = json.loads(self.output.read_text())
        if len(messages) == 2:
            assert saved["status"] == "running" and saved["steps"] == 0
            return ModelReply({"role": "assistant", "content": None}, "printf done > marker.txt", "write")
        assert saved["status"] == "running" and saved["steps"] == 1
        assert json.loads(messages[-1]["content"])["returncode"] == 0
        raise RuntimeError("simulated model outage")


if len(sys.argv) == 3:
    Agent(FailingModel(Path(sys.argv[2])), LocalEnvironment(Path(sys.argv[1])), 3).run(
        "创建 marker.txt", output=Path(sys.argv[2])
    )
else:
    with TemporaryDirectory() as directory:
        repo = Path(directory) / "repo"
        repo.mkdir()
        output = Path(directory) / "run.json"
        run = subprocess.run(
            [sys.executable, __file__, str(repo), str(output)], input="\n", text=True, capture_output=True
        )
        saved = json.loads(output.read_text())
        assert run.returncode != 0 and "simulated model outage" in run.stderr
        assert saved["status"] == "error" and saved["steps"] == 1
        assert saved["error"] == "RuntimeError: simulated model outage"
        assert json.loads(saved["messages"][-1]["content"]) == {"returncode": 0, "output": ""}
        assert (repo / "marker.txt").read_text() == "done"
        print("中途异常后保留已完成步骤，且异常继续抛出：通过！")
