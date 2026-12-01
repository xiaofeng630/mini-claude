import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from repopilot.environment import LocalEnvironment, Observation


class RecordedProcess:
    returncode = 0

    def communicate(self, timeout=None):
        return "ok\n", None


with TemporaryDirectory() as directory:
    root = Path(directory)
    home = root / "home"
    project = home / "project"
    conda = home / "miniconda3"
    (conda / "bin").mkdir(parents=True)
    (conda / "envs" / "yolo").mkdir(parents=True)
    project.mkdir(parents=True)
    (conda / "bin" / "conda").touch()
    captures = []

    def fake_popen(arguments, *, cwd, env, **kwargs):
        captures.append((Path(arguments[2]).read_text(), env.copy()))
        assert cwd == project.resolve()
        assert arguments[0] == "/usr/bin/sandbox-exec"
        return RecordedProcess()

    with patch("pathlib.Path.home", return_value=home), \
         patch.dict(os.environ, {"CONDA_EXE": str(conda / "bin" / "conda")}), \
         patch("repopilot.environment.subprocess.Popen", side_effect=fake_popen):
        environment = LocalEnvironment(project)
        assert environment.execute("conda run -n yolo python --version") == Observation("ok\n", 0)
        profile, child_env = captures[-1]
        key_file = project.resolve() / ".repopilot.json"
        records_dir = home.resolve() / ".repopilot"
        tmp_dir = Path("/tmp").resolve()
        assert "(allow file-read*)" in profile
        assert "(deny file-read" not in profile
        assert f'(deny file-write* (literal "{key_file}"))' in profile
        assert not records_dir.exists(), "A bash call must not create runtime storage"
        assert f'(allow file-write* (subpath "{project.resolve()}"))' in profile
        assert f'(allow file-write* (subpath "{tmp_dir}"))' in profile
        assert f'(allow file-write* (subpath "{conda.resolve()}"))' not in profile
        assert child_env["PATH"].split(os.pathsep)[-1] == str(conda.resolve() / "bin")
        assert Path(child_env["TMPDIR"]).name == "scratch"
        assert child_env["TMPDIR"] in profile
        assert "(allow network*)" in profile

        assert environment.execute("cat .repopilot.json", extra_path=project / ".repopilot.json",
                                   access="read").returncode == 0
        assert environment.execute("python3 backend/start.py &\nsleep 3\n").returncode == 126

    class LeakedPipeProcess:
        pid = 12345
        returncode = 0

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired("bash", timeout)

        def poll(self):
            return 0

    leaked = LeakedPipeProcess()
    with patch("repopilot.environment.subprocess.Popen", return_value=leaked), \
         patch.object(LocalEnvironment, "_stop_process") as stop, \
         patch.object(LocalEnvironment, "_collect_stopped_output", return_value="partial output\n"):
        result = LocalEnvironment(project).execute("echo ready")
        assert result.returncode == 126
        assert result.output.endswith("background process kept the command output open and was stopped.\n")
        stop.assert_called_once_with(leaked)

    class LongRunningProcess:
        args = ["/bin/bash", "-c", "run-server"]

    running = LongRunningProcess()
    assert LocalEnvironment(project).timeout == 300
    with patch("repopilot.environment.time.monotonic", side_effect=[0, 301]), \
         patch.object(LocalEnvironment, "_stop_process") as stop, \
         patch.object(LocalEnvironment, "_collect_stopped_output", return_value="started\n"):
        result = LocalEnvironment(project, timeout=600)._wait_for_command(running)
        assert result == Observation("started\nCommand timed out after 300 seconds.\n", 124)
        stop.assert_called_once_with(running)

print("PASS: sandbox preserves filesystem boundaries while allowing network access")
