import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from typer.testing import CliRunner

from repopilot.session_log import read_session
from repopilot import cli
from repopilot.environment import LocalEnvironment, Observation
from repopilot.model import DownloadReply, FinishReply
from repopilot.storage import project_storage


class DownloadModel:
    def __init__(self, model: str, api_base: str, api_key: str):
        assert api_key == "test-key"

    def query(self, messages: list[dict]) -> DownloadReply | FinishReply:
        if messages[-1]["role"] == "user" and "Task: " in messages[-1]["content"]:
            name = messages[-1]["content"].rsplit("Task: ", 1)[1]
            url = f"https://example.com/{name}.pt"
            return DownloadReply(
                {"role": "assistant", "tool_calls": [{"id": f"download-{name}", "function": {"name": "download_file"}}]},
                url, f"{name}.pt", f"download-{name}", progress=f"Download {name} weights",
            )
        return FinishReply(
            {"role": "assistant", "tool_calls": [{"id": "finish", "function": {"name": "finish"}}]},
            "Download step handled",
        )


with TemporaryDirectory() as directory:
    root = Path(directory).resolve()
    project = root / "project"
    home = root / "home"
    project.mkdir()
    home.mkdir()
    settings = home / ".repopilot" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"model": "openai/kimi-k2.6",
                                                       "api_base": "https://api.moonshot.cn/v1",
                                                       "api_key": "test-key", "max_context_tokens": 256000}))
    downloads = []

    def fake_download(self, url: str, destination: Path) -> Observation:
        downloads.append((url, destination))
        if destination.name == "third.pt":
            return Observation("Download failed: timeout; 123 bytes kept for retry.\n", 28)
        destination.write_bytes(b"weights")
        return Observation("Downloaded.\n", 0)

    original_model = cli.LitellmModel
    original_download = LocalEnvironment.download
    previous_directory = Path.cwd()
    try:
        cli.LitellmModel = DownloadModel
        LocalEnvironment.download = fake_download
        os.chdir(project)
        result = CliRunner().invoke(
            cli.app, [], input="first\nsecond\nthird\n/exit\n",
            env={"HOME": str(home), "REPOPILOT_API_KEY": "test-key"},
        )
        assert result.exit_code == 0, (result.output, repr(result.exception))
        assert "Download https://example.com/" not in result.output
        assert downloads == [("https://example.com/first.pt", project / "first.pt"),
                             ("https://example.com/second.pt", project / "second.pt"),
                             ("https://example.com/third.pt", project / "third.pt")]
        assert (project / "first.pt").read_bytes() == b"weights"
        assert (project / "second.pt").read_bytes() == b"weights"
        assert not (project / "third.pt").exists()
        assert "task stopped before changing the training strategy" in result.output
        assert "123 bytes kept for retry" in result.output
        record = next((project_storage(project, home) / "sessions").glob("*.jsonl"))
        saved = read_session(record)
        assert [item["approved"] for item in saved["download_decisions"]] == [True, True, True]
        assert saved["messages"][-1]["role"] == "tool"
    finally:
        cli.LitellmModel = original_model
        LocalEnvironment.download = original_download
        os.chdir(previous_directory)

print("PASS: downloads run without confirmation and failures stop the task")
