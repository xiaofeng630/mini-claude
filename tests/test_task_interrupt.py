import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from typer.testing import CliRunner

from repopilot import cli
from repopilot.session_log import read_session
from repopilot.agent import Agent
from repopilot.environment import LocalEnvironment
from repopilot.model import FinishReply, ModelReply
from repopilot.storage import project_storage


class InterruptedEnvironment:
    def __init__(self, cwd: Path):
        self.cwd = cwd

    def execute(self, command: str, **kwargs):
        raise KeyboardInterrupt


class CommandModel:
    def query(self, messages: list[dict]) -> ModelReply | FinishReply:
        if len(messages) == 2:
            return ModelReply(
                {"role": "assistant", "tool_calls": [{"id": "slow-1", "function": {"name": "bash"}}]},
                "sleep 30", "slow-1", progress="Run a slow command",
            )
        assert messages[-1] == {"role": "user", "content": "Task: Next task"}
        assert json.loads(messages[-3]["content"])["returncode"] == 130
        assert "interrupted" in messages[-2]["content"]
        return FinishReply({"role": "assistant", "content": None}, "Next task completed")


class InterruptedModel:
    def __init__(self, model: str, api_base: str, api_key: str):
        assert api_key == "test-key"

    def query(self, messages: list[dict]) -> FinishReply:
        if len(messages) == 2:
            raise KeyboardInterrupt
        assert messages[-1] == {"role": "user", "content": "Task: Continue"}
        assert "interrupted" in messages[-2]["content"]
        return FinishReply({"role": "assistant", "content": None}, "Continued")


def check_worker_stopped(pid: int) -> bool:
    status = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                            capture_output=True, text=True)
    return status.returncode != 0 or status.stdout.strip().startswith("Z")


if len(sys.argv) == 3 and sys.argv[2] in {"worker", "worker_eperm"}:
    project = Path(sys.argv[1])
    mode = sys.argv[2]
    code = ("import os,time; from pathlib import Path; "
            f"Path('{mode}.pid').write_text(str(os.getpid())); time.sleep(20)")
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    try:
        if mode == "worker_eperm":
            with patch("repopilot.environment.os.killpg", side_effect=PermissionError(1, "Operation not permitted")):
                LocalEnvironment(project, timeout=30).execute(command)
        else:
            LocalEnvironment(project, timeout=30).execute(command)
    except KeyboardInterrupt:
        print("INTERRUPTED", flush=True)
    else:
        raise AssertionError("Expected the command to be interrupted")
else:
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

        agent = Agent(CommandModel(), InterruptedEnvironment(project))
        interrupted = agent.run("Slow task", output=root / "agent.json")
        assert interrupted.status == "interrupted" and interrupted.steps == 1
        assert read_session(root / "agent.json")["status"] == "interrupted"
        continued = agent.run("Next task", output=root / "agent.json")
        assert continued.status == "submitted" and continued.steps == 2

        previous_directory = Path.cwd()
        original_model = cli.LitellmModel
        try:
            os.chdir(project)
            cli.LitellmModel = InterruptedModel
            result = CliRunner().invoke(
                cli.app, [], input="First task\nContinue\n/exit\n",
                env={"HOME": str(home), "REPOPILOT_API_KEY": "test-key"},
            )
            assert result.exit_code == 0, result.output
            assert "Status: interrupted; steps: 1" in result.output
            assert "Status: submitted; steps: 1" in result.output
            record = next((project_storage(project, home) / "sessions").glob("*.jsonl"))
            saved = read_session(record)
            assert saved["status"] == "submitted" and saved["steps"] == 2
        finally:
            cli.LitellmModel = original_model
            os.chdir(previous_directory)

        for mode in ("worker", "worker_eperm"):
            worker = subprocess.Popen(
                [sys.executable, __file__, str(project), mode],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                pid_file = project / f"{mode}.pid"
                deadline = time.monotonic() + 10
                while not pid_file.exists() and time.monotonic() < deadline:
                    if worker.poll() is not None:
                        raise AssertionError(worker.communicate()[1])
                    time.sleep(0.05)
                assert pid_file.exists(), "Sandbox command did not start"
                worker_pid = int(pid_file.read_text())
                os.kill(worker.pid, signal.SIGINT)
                stdout, stderr = worker.communicate(timeout=10)
                assert worker.returncode == 0, stderr
                assert "INTERRUPTED" in stdout
                deadline = time.monotonic() + 3
                while not check_worker_stopped(worker_pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert check_worker_stopped(worker_pid), "Interrupted sandbox command is still running"
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.communicate()

    print("PASS: interrupt stops the command and preserves the conversation")
