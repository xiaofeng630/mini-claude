import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from typer.testing import CliRunner

from repopilot import cli
from repopilot.environment import LocalEnvironment
from repopilot.model import FinishReply, ReasoningSettings
from repopilot.storage import settings_path


class FinishedModel:
    seen: list[tuple[str, str, str]] = []
    reasoning: ReasoningSettings | None = None

    def __init__(self, model: str, api_base: str, api_key: str, *, reasoning: ReasoningSettings | None = None):
        self.seen.append((model, api_base, api_key))
        type(self).reasoning = reasoning

    def query(self, messages: list[dict]) -> FinishReply:
        return FinishReply({"role": "assistant", "content": None}, "Done")


with TemporaryDirectory() as directory:
    repo = Path(directory) / "project"
    home = Path(directory) / "home"
    repo.mkdir()
    home.mkdir()
    previous_directory = Path.cwd()
    original_model = cli.LitellmModel
    try:
        os.chdir(repo)
        cli.LitellmModel = FinishedModel
        missing = CliRunner().invoke(cli.app, [], input="First task\n",
                                     env={"HOME": str(home)})
        assert missing.exit_code != 0
        assert "Create" in missing.output and "settings.json" in missing.output
        assert "Task:" not in missing.output
        assert not settings_path(home).exists()

        config = settings_path(home)
        config.parent.mkdir(mode=0o700)
        config.write_text(json.dumps({"model": "openai/test-model", "api_base": "https://example.com/v1",
                                      "api_key": "project-key", "max_context_tokens": 256000}))
        os.chmod(config, 0o600)
        (repo / "settings.json").write_text('{"api_key": "ignored-project-key"}')
        first = CliRunner().invoke(cli.app, [], input="First task\n",
                                   env={"HOME": str(home), "REPOPILOT_API_KEY": "ignored-env-key"})
        assert first.exit_code == 0, first.output
        assert FinishedModel.seen[-1] == ("openai/test-model", "https://example.com/v1", "project-key")
        assert "Model context limit: 256,000 tokens" in first.output
        assert json.loads(config.read_text())["api_key"] == "project-key"

        environment = LocalEnvironment(repo)
        with patch.dict(os.environ, {"HOME": str(home)}):
            assert json.loads(environment.execute(f"cat {config}").output)["api_key"] == "project-key"
            assert environment.execute(f"printf hacked > {config}").returncode != 0
            assert environment.execute(f"cat {config}", extra_path=config, access="read").returncode == 0
            assert environment.execute(f"printf hacked > {config}", extra_path=config, access="write").returncode == 126
        assert json.loads(config.read_text())["api_key"] == "project-key"

        data = json.loads(config.read_text())
        data["reasoning"] = {"reasoning_effort": "medium", "thinking_budget": 8192}
        config.write_text(json.dumps(data))
        with_reasoning = CliRunner().invoke(cli.app, [], input="Task with reasoning\n", env={"HOME": str(home)})
        assert with_reasoning.exit_code == 0, with_reasoning.output
        assert FinishedModel.reasoning == ReasoningSettings("medium", 8192)
        assert "project-key" not in with_reasoning.output

        config.write_text(json.dumps({"model": "", "api_base": "https://example.com/v1",
                                      "api_key": "project-key", "max_context_tokens": 256000}))
        invalid = CliRunner().invoke(cli.app, [], input="Invalid config\n", env={"HOME": str(home)})
        assert invalid.exit_code != 0
        assert "nonempty model" in invalid.output

        for bad_value in (None, 0, -1, True, "256000"):
            config.write_text(json.dumps({"model": "openai/test-model", "api_base": "https://example.com/v1",
                                          "api_key": "project-key", "max_context_tokens": bad_value}))
            invalid = CliRunner().invoke(cli.app, [], input="Invalid limit\n", env={"HOME": str(home)})
            assert invalid.exit_code != 0
            assert "max_context_tokens must be a positive integer" in invalid.output
    finally:
        cli.LitellmModel = original_model
        os.chdir(previous_directory)

print("PASS: manual settings are loaded, validated, readable, and write-protected")
