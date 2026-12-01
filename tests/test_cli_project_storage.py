import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from typer.testing import CliRunner

from repopilot.session_log import read_session
from repopilot import cli
from repopilot.model import FinishReply
from repopilot.storage import project_storage


class FinishedModel:
    def __init__(self, model: str, api_base: str, api_key: str):
        assert api_key == "test-key"

    def query(self, messages: list[dict]) -> FinishReply:
        return FinishReply({"role": "assistant", "content": None}, "Done")


with TemporaryDirectory() as directory:
    root = Path(directory)
    home = root / "home"
    first = root / "one" / "project"
    second = root / "two" / "project"
    for folder in (home, first, second):
        folder.mkdir(parents=True)
    settings = home / ".repopilot" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"model": "openai/kimi-k2.6",
                                    "api_base": "https://api.moonshot.cn/v1",
                                    "api_key": "test-key", "max_context_tokens": 256000}))
    original_model = cli.LitellmModel
    original_directory = Path.cwd()
    cli.LitellmModel = FinishedModel
    try:
        for project in (first, second):
            os.chdir(project)
            result = CliRunner().invoke(cli.app, [], input="A task\n/exit\n",
                                        env={"HOME": str(home), "REPOPILOT_API_KEY": "test-key"})
            assert result.exit_code == 0, result.output
            records = list((project_storage(project, home) / "sessions").glob("*.jsonl"))
            assert len(records) == 1
            assert read_session(records[0])["summary"] == "Done"
            assert str(records[0]) in result.output
        assert len(list((home / ".repopilot" / "projects").iterdir())) == 2
    finally:
        cli.LitellmModel = original_model
        os.chdir(original_directory)

print("PASS: CLI stores sessions under their own project directories")
