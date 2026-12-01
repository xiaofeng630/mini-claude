import json
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.session_log import read_session
from repopilot.agent import Agent, RunResult
from repopilot.environment import LocalEnvironment
from repopilot.model import FinishReply, ModelReply


class InterruptedModel:
    def query(self, messages: list[dict]) -> ModelReply:
        if len(messages) == 2:
            return ModelReply({"role": "assistant", "content": None}, "printf x >> marker.txt", "write")
        raise RuntimeError("simulated model outage")


class ResumedModel:
    def query(self, messages: list[dict]) -> FinishReply:
        assert len(messages) == 4
        assert messages[-1]["role"] == "tool"
        assert json.loads(messages[-1]["content"]) == {"returncode": 0, "output": ""}
        return FinishReply({"role": "assistant", "tool_calls": [{"id": "finish"}]}, "marker.txt contains x")


with TemporaryDirectory() as directory:
    repo = Path(directory) / "repo"
    repo.mkdir()
    output = Path(directory) / "run.json"
    try:
        Agent(InterruptedModel(), LocalEnvironment(repo)).run(
            "Write marker.txt", output=output
        )
    except RuntimeError as error:
        assert str(error) == "simulated model outage"
    else:
        raise AssertionError("Expected a simulated interruption")

    assert read_session(output)["status"] == "error"
    assert (repo / "marker.txt").read_text() == "x"
    try:
        RunResult.load_for_resume(output, Path(directory))
    except ValueError as error:
        assert "project directory" in str(error)
    else:
        raise AssertionError("A different project must be rejected")

    result = Agent(ResumedModel(), LocalEnvironment(repo)).run("", output=output, resume=output)
    assert result.status == "submitted" and result.steps == 2
    assert (repo / "marker.txt").read_text() == "x"
    assert read_session(output)["status"] == "submitted"
    try:
        RunResult.load_for_resume(output, repo)
    except ValueError as error:
        assert "Only failed" in str(error)
    else:
        raise AssertionError("Completed runs must not be resumed")

print("PASS: failed runs resume without repeating commands; wrong projects are rejected")
