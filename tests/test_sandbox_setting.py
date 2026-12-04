"""Exercise the sandbox setting through the CLI and the shared Bash runner."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from repopilot import cli
from repopilot.environment import LocalEnvironment
from repopilot.model import FinishReply, ModelReply
from repopilot.storage import settings_path


@pytest.fixture
def cli_settings(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    config = settings_path(home)
    config.parent.mkdir(parents=True)

    def write(**settings):
        config.write_text(json.dumps({
            "model": "openai/test", "api_base": "https://example.test", "api_key": "test-key",
            "max_context_tokens": 64_000, **settings,
        }))

    return write


@pytest.mark.parametrize("settings", [{}, {"sandbox_enabled": True}])
def test_enabled_cli_fails_closed_without_launcher(cli_settings, monkeypatch, settings):
    cli_settings(**settings)
    # Project settings and environment variables cannot override the shared file.
    Path("settings.json").write_text('{"sandbox_enabled": false}')
    monkeypatch.setenv("REPOPILOT_SANDBOX_ENABLED", "false")

    def missing():
        raise RuntimeError("sandbox launcher missing")

    monkeypatch.setattr(cli, "sandbox_executable", missing)
    result = CliRunner().invoke(cli.app, input="Run a command\n")
    assert result.exit_code != 0
    assert "sandbox launcher missing" in result.output
    assert "Task:" not in result.output
    assert "WARNING" not in result.output


@pytest.mark.parametrize("value", ["false", 0, None, {}, []])
def test_cli_rejects_non_boolean_sandbox_settings(cli_settings, value):
    cli_settings(sandbox_enabled=value)
    result = CliRunner().invoke(cli.app, input="Run a command\n")
    assert result.exit_code != 0
    assert "sandbox_enabled must be a JSON boolean" in result.output
    assert "Task:" not in result.output


@pytest.fixture
def skip_sandbox(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Explicit opt-out must skip sandbox lookup and setup")

    monkeypatch.setattr(cli, "sandbox_executable", unexpected)
    monkeypatch.setattr("repopilot.environment.sandbox_executable", unexpected)
    monkeypatch.setattr("repopilot.environment.sandbox_command", unexpected)


def test_opted_out_cli_warns_and_runs_real_bash(cli_settings, skip_sandbox, monkeypatch):
    cli_settings(sandbox_enabled=False)

    class Model:
        def __init__(self, *args):
            pass

        def query(self, messages):
            if any(message["role"] == "tool" for message in messages):
                return FinishReply({"role": "assistant", "content": None}, "Done")
            return ModelReply({"role": "assistant", "content": None},
                              "printf done > ../outside.txt", "command-1")

    monkeypatch.setattr(cli, "LitellmModel", Model)
    result = CliRunner().invoke(cli.app, input="Create a file\n")
    assert result.exit_code == 0, result.output
    warning = "WARNING: RepoPilot's built-in filesystem sandbox is disabled."
    assert result.stderr.count(warning) == 1
    assert result.output.index(warning) < result.output.index("Task:")
    assert Path("../outside.txt").read_text() == "done"


def test_opted_out_runner_preserves_shell_environment_and_capture(tmp_path, skip_sandbox, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("REPOPILOT_API_KEY", "secret-marker")
    environment = LocalEnvironment(tmp_path, sandbox_enabled=False, output_memory_bytes=16)
    result = environment.execute(
        'test -z "${REPOPILOT_API_KEY+x}" && test "$TMPDIR" = "$TMP" && test "$TMP" = "$TEMP" '
        '&& touch "$TMPDIR/file" && printf "%s\\n" "$TMPDIR" && printf "%040d" 0 >&2; exit 7')
    assert result.returncode == 7
    scratch, stderr = result.output_file.read_bytes().splitlines()
    assert stderr == b"0" * 40
    assert Path(scratch.decode()).name == "scratch"
    assert not Path(scratch.decode()).exists()


def test_opted_out_runner_preserves_timeout_and_background_guard(tmp_path, skip_sandbox):
    environment = LocalEnvironment(tmp_path, sandbox_enabled=False, timeout=0.25)
    result = environment.execute("printf 'started\\n'; sleep 10")
    assert result.returncode == 124
    assert result.output.startswith("started\n")
    assert result.output_incomplete_reason == "timeout"
    assert environment.execute("sleep 10 &").returncode == 126
