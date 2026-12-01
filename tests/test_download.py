import os
import subprocess
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from repopilot.environment import LocalEnvironment


with TemporaryDirectory() as directory:
    project = Path(directory).resolve() / "project"
    project.mkdir()
    environment = LocalEnvironment(project)
    storage = Path(directory).resolve() / "storage"
    storage.mkdir()
    calls = []
    mode = ["progress"]

    class FakeProcess:
        def __init__(self, arguments):
            self.arguments = arguments
            self.output = Path(arguments[arguments.index("--output") + 1])
            self.stderr = StringIO("timeout" if mode[0] == "fail" else "")
            self.waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if mode[0] == "progress" and self.waits == 1:
                self.output.write_bytes(b"w" * 1048576)
                raise subprocess.TimeoutExpired(self.arguments, timeout)
            if mode[0] == "fail":
                self.output.write_bytes(b"partial")
                return 28
            if mode[0] == "resume":
                with self.output.open("ab") as handle:
                    handle.write(b"weights")
            return 0

    def fake_popen(arguments, **kwargs):
        calls.append((arguments, kwargs))
        return FakeProcess(arguments)

    with patch("repopilot.environment.project_storage", return_value=storage), \
         patch("repopilot.environment.subprocess.Popen", side_effect=fake_popen), \
         patch.dict(os.environ, {"REPOPILOT_API_KEY": "secret"}):
        destination = project / "models" / "yolov8n.pt"
        display = StringIO()
        with redirect_stdout(display):
            result = environment.download("https://example.com/yolov8n.pt", destination)
        assert result.returncode == 0
        assert destination.stat().st_size == 1048576
        assert "Downloaded 1.00 MiB so far" in display.getvalue()
        arguments, options = calls[0]
        assert arguments[0] in ("/usr/bin/curl", "/bin/curl")
        assert arguments[1] == "-q" and arguments[-1] == "https://example.com/yolov8n.pt"
        assert arguments[arguments.index("--proto") + 1] == "=https"
        assert arguments[arguments.index("--proto-redir") + 1] == "=https"
        assert arguments[arguments.index("--continue-at") + 1] == "-"
        assert "REPOPILOT_API_KEY" not in options["env"]

        mode[0] = "fail"
        retry_destination = project / "retry.pt"
        failed = environment.download("https://example.com/retry.pt", retry_destination)
        assert failed.returncode == 28 and "7 bytes kept for retry" in failed.output
        assert not retry_destination.exists()
        assert len(list((storage / "downloads").glob("*.part"))) == 1
        mode[0] = "resume"
        assert environment.download("https://example.com/retry.pt", retry_destination).returncode == 0
        assert retry_destination.read_bytes() == b"partialweights"
        assert not list((storage / "downloads").glob("*.part"))

        assert environment.download("http://example.com/model.pt", project / "insecure.pt").returncode == 126
        assert environment.download("https://example.com/model.pt", project.parent / "outside.pt").returncode == 126
        assert environment.download("https://example.com/model.pt", destination).returncode == 126
        assert environment.download("https://example.com/key", project / ".repopilot.json").returncode == 126
        assert len(calls) == 3

print("PASS: downloads show progress, keep partial data for retries, and stay in the project")
