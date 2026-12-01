import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from typer.testing import CliRunner

from repopilot.session_log import read_session
from repopilot import cli
from repopilot.model import FinishReply, ModelReply, TextReply
from repopilot.storage import project_storage


def call(name: str, call_id: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }


class ConversationModel:
    def __init__(self, model: str, api_base: str, api_key: str):
        assert api_key == "test-key"

    def query(self, messages: list[dict]) -> ModelReply | FinishReply | TextReply:
        if len(messages) == 2:
            assert messages[1]["content"].endswith("Task: Create marker")
            return ModelReply(call("bash", "write-1", {"command": "printf ready > marker.txt"}),
                              "printf ready > marker.txt", "write-1", progress="Create the marker")
        if messages[-1].get("tool_call_id") == "write-1":
            assert json.loads(messages[-1]["content"])["returncode"] == 0
            return FinishReply(call("finish", "finish-1", {"summary": "Marker created"}),
                               "Marker created")
        if messages[-1] == {"role": "user", "content": "Task: Check marker"}:
            assert messages[1]["content"].endswith("Task: Create marker")
            assert messages[-2]["tool_call_id"] == "finish-1"
            assert json.loads(messages[-2]["content"]) == {
                "status": "finished", "summary": "Marker created",
            }
            return ModelReply(call("bash", "read-2", {"command": "cat marker.txt"}),
                              "cat marker.txt", "read-2", progress="Check the marker")
        if messages[-1] == {"role": "user", "content": "Task: Explain marker"}:
            return ModelReply(call("bash", "read-3", {"command": "cat marker.txt"}),
                              "cat marker.txt", "read-3", progress="Read the marker before answering")
        if messages[-1] == {"role": "user", "content": "Task: Confirm answer"}:
            assert messages[-2] == {"role": "assistant", "content": "The marker contains ready."}
            return TextReply({"role": "assistant", "content": "Yes, it does."}, "Yes, it does.")
        if messages[-1].get("tool_call_id") == "read-3":
            assert json.loads(messages[-1]["content"]) == {"returncode": 0, "output": "ready"}
            return TextReply({"role": "assistant", "content": "The marker contains ready."},
                             "The marker contains ready.")
        assert messages[-1]["tool_call_id"] == "read-2"
        assert json.loads(messages[-1]["content"]) == {"returncode": 0, "output": "ready"}
        return FinishReply(call("finish", "finish-2", {"summary": "Marker contains ready"}),
                           "Marker contains ready")


with TemporaryDirectory() as directory:
    root = Path(directory)
    project = root / "project"
    home = root / "home"
    project.mkdir()
    home.mkdir()
    settings = home / ".repopilot" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"model": "openai/kimi-k2.6",
                                                       "api_base": "https://api.moonshot.cn/v1",
                                                       "api_key": "test-key", "max_context_tokens": 256000}))
    previous_directory = Path.cwd()
    original_model = cli.LitellmModel
    try:
        os.chdir(project)
        cli.LitellmModel = ConversationModel
        result = CliRunner().invoke(
            cli.app, [], input="Create marker\nCheck marker\nExplain marker\nConfirm answer\n/exit\n",
            env={"HOME": str(home), "REPOPILOT_API_KEY": "test-key"},
        )
        assert result.exit_code == 0, result.output
        assert result.output.count("Status: submitted; steps: 2") == 3
        assert result.output.count("Status: submitted; steps: 1") == 1
        assert "Model response was invalid" not in result.output
        assert "Summary:\nMarker created" in result.output
        assert "Summary:\nMarker contains ready" in result.output
        assert "Summary:\nThe marker contains ready." in result.output
        assert "Summary:\nYes, it does." in result.output
        assert (project / "marker.txt").read_text() == "ready"
        records = list((project_storage(project, home) / "sessions").glob("*.jsonl"))
        assert len(records) == 1
        saved = read_session(records[0])
        assert saved["status"] == "submitted" and saved["steps"] == 7
        assert len(saved["model_calls"]) == 7
        assert {"role": "user", "content": "Task: Check marker"} in saved["messages"]
        assert saved["messages"][-1] == {"role": "assistant", "content": "Yes, it does."}
    finally:
        cli.LitellmModel = original_model
        os.chdir(previous_directory)

print("PASS: consecutive tasks share one record and plain answers finish without extra commands")
