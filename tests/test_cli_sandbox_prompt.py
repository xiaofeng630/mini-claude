import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from typer.testing import CliRunner

from repopilot.session_log import read_session
from repopilot import cli
from repopilot.model import AccessReply, FinishReply
from repopilot.storage import project_storage


class ScriptedModel:
    target = "approved.txt"

    def __init__(self, model: str, api_base: str, api_key: str):
        assert api_key == "test-key"

    def query(self, messages: list[dict]) -> AccessReply | FinishReply:
        if len(messages) == 2:
            command = f"printf example > ../outside/{self.target}"
            return AccessReply(
                {"role": "assistant", "tool_calls": [{"id": "access-1", "function": {"name": "bash_with_access"}}]},
                command, "../outside", "write", "access-1", progress="Create the requested outside file",
            )
        return FinishReply({"role": "assistant", "tool_calls": [{"id": "finish-1", "function": {"name": "finish"}}]}, "Done")


# The sibling must be outside the system /tmp write grant.
with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
    root = Path(directory)
    project = root / "project"
    outside = root / "outside"
    project.mkdir()
    outside.mkdir()
    original_model = cli.LitellmModel
    previous_directory = Path.cwd()
    cli.LitellmModel = ScriptedModel
    try:
        os.chdir(project)
        runner = CliRunner()
        home = root / "home"
        home.mkdir()
        settings = home / ".repopilot" / "settings.json"
        settings.parent.mkdir()
        settings.write_text(json.dumps({"model": "openai/kimi-k2.6",
                                        "api_base": "https://api.moonshot.cn/v1",
                                        "api_key": "test-key", "max_context_tokens": 256000}))
        run_directory = project_storage(project, home) / "sessions"
        allowed = runner.invoke(cli.app, [], input="Create an outside file\ny\n",
                                env={"REPOPILOT_API_KEY": "test-key", "HOME": str(home)})
        assert allowed.exit_code == 0, allowed.output
        assert f"Allow this command write access to {outside.resolve()}?" in allowed.output
        assert (outside / "approved.txt").read_text() == "example"
        records = list(run_directory.glob("*.jsonl"))
        assert len(records) == 1
        assert read_session(records[0])["access_decisions"][0]["approved"]

        ScriptedModel.target = "denied.txt"
        denied = runner.invoke(cli.app, [], input="Create an outside file\nn\n",
                               env={"REPOPILOT_API_KEY": "test-key", "HOME": str(home)})
        assert denied.exit_code == 0, denied.output
        assert not (outside / "denied.txt").exists()
        denied_record = next(path for path in run_directory.glob("*.jsonl") if path not in records)
        assert not read_session(denied_record)["access_decisions"][0]["approved"]
    finally:
        cli.LitellmModel = original_model
        os.chdir(previous_directory)

print("CLI sandbox approval prompt passed")
