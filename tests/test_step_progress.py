import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.session_log import read_session
from repopilot.agent import Agent
from repopilot.environment import LocalEnvironment
from repopilot.model import FinishReply, ModelReply


class ScriptedModel:
    def __init__(self, expected_output: str):
        self.expected_output = expected_output

    def query(self, messages: list[dict]) -> ModelReply | FinishReply:
        if len(messages) == 2:
            return ModelReply(
                {"role": "assistant", "content": None}, "cat long.txt", "read",
                progress="读取文档，了解项目内容。",
            )
        if len(messages) == 4:
            assert json.loads(messages[-1]["content"])["output"] == self.expected_output
            return ModelReply(
                {"role": "assistant", "content": None}, "test -f long.txt", "check",
                progress="文档有 200 行；接下来确认文件仍存在。",
            )
        assert json.loads(messages[-1]["content"])["returncode"] == 0
        return FinishReply({"role": "assistant", "content": None}, "已读取并检查文档。")


with TemporaryDirectory() as directory:
    repo = Path(directory) / "repo"
    repo.mkdir()
    content = "README section\n" * 200
    (repo / "long.txt").write_text(content)
    record = Path(directory) / "run.json"
    display = StringIO()
    with redirect_stdout(display):
        result = Agent(ScriptedModel(content), LocalEnvironment(repo)).run(
            "Read long.txt", output=record
        )
    assert result.status == "submitted"
    terminal = display.getvalue()
    assert "Step 1: 读取文档，了解项目内容。" in terminal
    assert "Step 2: 文档有 200 行；接下来确认文件仍存在。" in terminal
    assert "  Command: cat long.txt" in terminal
    assert "  Command: test -f long.txt" in terminal
    assert "README section" not in terminal
    assert "..." not in terminal
    assert json.loads(read_session(record)["messages"][3]["content"])["output"] == content

    display = StringIO()
    with redirect_stdout(display):
        observation = LocalEnvironment(repo).execute("printf small-output")
    assert display.getvalue() == ""
    assert observation.output == "small-output"

print("PASS: CLI shows progress while model and run record keep full command output")
