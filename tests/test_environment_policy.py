import os
import signal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from repopilot.environment import LocalEnvironment, Observation


class RecordedProcess:
    returncode = 0

    def __init__(self, output=b"ok\n", *, keep_pipe_open=False):
        reader, self.writer = os.pipe()
        self.stdout = os.fdopen(reader, "rb")
        os.write(self.writer, output)
        if not keep_pipe_open:
            self.close_writer()

    def close_writer(self):
        if self.writer is not None:
            os.close(self.writer)
            self.writer = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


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

    with patch("repopilot.sandbox.sys.platform", "darwin"), \
         patch("repopilot.environment.sandbox_executable", return_value=Path("/usr/bin/sandbox-exec")), \
         patch("pathlib.Path.home", return_value=home), \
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

    leaked = RecordedProcess(b"partial output\n", keep_pipe_open=True)
    def stop_leaked_process(process, signum):
        assert process is leaked
        if signum == signal.SIGTERM:
            leaked.close_writer()

    with patch("repopilot.sandbox.sys.platform", "darwin"), \
         patch("repopilot.environment.sandbox_executable", return_value=Path("/usr/bin/sandbox-exec")), \
         patch("repopilot.environment.subprocess.Popen", return_value=leaked), \
         patch.object(LocalEnvironment, "_signal_process", side_effect=stop_leaked_process) as stop:
        result = LocalEnvironment(project).execute("echo ready")
        assert result.returncode == 126
        assert result.output.startswith("partial output\n")
        assert result.output.endswith("background process kept the command output open and was stopped.\n")
        assert result.output_incomplete_reason == "detached"
        stop.assert_any_call(leaked, signal.SIGTERM)

    running = RecordedProcess()
    assert LocalEnvironment(project).timeout == 300
    def timeout_after_partial_output(process, selector, capture, seconds, *, running=False):
        assert running and seconds == 300
        capture.append(b"started\n")
        return "timeout"

    with patch.object(LocalEnvironment, "_drain_output", side_effect=timeout_after_partial_output), \
         patch.object(LocalEnvironment, "_stop_process") as stop:
        result = LocalEnvironment(project, timeout=600)._wait_for_command(running)
        assert result == Observation("started\nCommand timed out after 300 seconds.\n", 124,
                                     output_bytes=8, output_incomplete_reason="timeout")
        stop.assert_called_once()
        assert stop.call_args.args[0] is running

print("PASS: macOS sandbox profile and process handling (mock)")
