import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import litellm
from typer.testing import CliRunner

from repopilot.session_log import read_session
from repopilot import cli
from repopilot.model import FinishReply, ModelReply, TokenUsage
from repopilot.storage import project_storage


class ScriptedModel:
    def __init__(self, model: str, api_base: str, api_key: str):
        assert api_key == "test-key"

    def query(self, messages: list[dict]) -> ModelReply | FinishReply:
        assert messages[1]["content"].endswith("Task: Write ten markers")
        commands = sum(message["role"] == "tool" for message in messages)
        usage = TokenUsage(10, 2, 12, 0, None)
        if commands == 10:
            return FinishReply({"role": "assistant", "content": None}, "Wrote ten markers", usage)
        return ModelReply(
            {"role": "assistant", "content": None},
            "printf x >> marker.txt",
            f"command-{commands + 1}",
            usage,
            f"Completed {commands} commands; writing the next marker.",
        )


class RejectedModel:
    def __init__(self, model: str, api_base: str, api_key: str):
        pass

    def query(self, messages: list[dict]) -> None:
        response = httpx.Response(
            400,
            text='{"error":"bad test-key"}',
            request=httpx.Request("POST", "https://api.moonshot.cn/v1/chat/completions"),
        )
        raise litellm.BadRequestError("Bad Request", "kimi-k2.6", "openai", response=response)


class FinishedModel:
    def __init__(self, model: str, api_base: str, api_key: str):
        pass

    def query(self, messages: list[dict]) -> FinishReply:
        return FinishReply({"role": "assistant", "content": None}, "Done after resume")


with TemporaryDirectory() as directory:
    previous_directory = Path.cwd()
    original_model = cli.LitellmModel
    repo = Path(directory) / "repo"
    home = Path(directory) / "home"
    repo.mkdir()
    home.mkdir()
    settings = home / ".repopilot" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"model": "openai/kimi-k2.6",
                                                    "api_base": "https://api.moonshot.cn/v1",
                                                    "api_key": "test-key", "max_context_tokens": 256000}))
    run_directory = project_storage(repo, home) / "sessions"
    try:
        os.chdir(repo)
        cli.LitellmModel = ScriptedModel
        result = CliRunner().invoke(
            cli.app,
            [],
            input="Write ten markers\n",
            env={"REPOPILOT_API_KEY": "test-key", "HOME": str(home)},
        )
        assert result.exit_code == 0, result.output
        assert (repo / "marker.txt").read_text() == "x" * 10
        assert "Status: submitted; steps: 11" in result.output
        assert "Step 1: Completed 0 commands; writing the next marker." in result.output
        assert "  Command: printf x >> marker.txt" in result.output
        assert "Press Enter" not in result.output
        assert "Session tokens (11/11 model calls reported): input 110, output 22, total 132" in result.output
        first_record = next(run_directory.glob("*.jsonl"))
        saved = read_session(first_record)
        assert saved["status"] == "submitted" and saved["steps"] == 11
        assert saved["token_totals"]["prompt_tokens"] == 110
        assert len(saved["model_calls"]) == 11
        assert saved["messages"][1]["content"].startswith(f"Project directory: {repo.resolve()}\nTask:")
        assert str(first_record) in result.output
        assert first_record.stat().st_mode & 0o777 == 0o600

        cli.LitellmModel = RejectedModel
        rejected = CliRunner().invoke(
            cli.app, [], input="Describe this project\n",
            env={"REPOPILOT_API_KEY": "test-key", "HOME": str(home)},
        )
        assert rejected.exit_code == 1, rejected.output
        assert "Model request rejected (HTTP 400)" in rejected.output
        assert "[redacted]" in rejected.output and "test-key" not in rejected.output
        assert "Model: openai/kimi-k2.6; API base: https://api.moonshot.cn/v1" in rejected.output
        records = list(run_directory.glob("*.jsonl"))
        assert len(records) == 2
        failed_record = next(path for path in records if path != first_record)
        assert read_session(failed_record)["status"] == "error"
        assert "test-key" not in failed_record.read_text()
        assert str(failed_record) in rejected.output

        cli.LitellmModel = FinishedModel
        another = CliRunner().invoke(
            cli.app, [], input="Another task\n",
            env={"REPOPILOT_API_KEY": "test-key", "HOME": str(home)},
        )
        assert another.exit_code == 0, another.output
        assert len(list(run_directory.glob("*.jsonl"))) == 3
        assert read_session(failed_record)["status"] == "error"
        assert any(
            read_session(path)["status"] == "submitted"
            and read_session(path)["summary"] == "Done after resume"
            for path in run_directory.glob("*.jsonl")
        )
        for option in ("--repo", "--task", "--step-limit", "--verify", "--output", "--resume", "--commit", "--model", "--api-base"):
            unsupported = CliRunner().invoke(cli.app, [option, "x"])
            assert unsupported.exit_code != 0, option
    finally:
        cli.LitellmModel = original_model
        os.chdir(previous_directory)

print("PASS: no-argument CLI uses the current directory and has no default step limit")
