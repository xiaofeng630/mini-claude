"""Download and access handlers preserve the old path, approval and failure rules."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.environment import Observation
from repopilot.tools.builtins import execute_access, execute_download
from repopilot.tools.types import AccessAudit, DownloadAudit, ToolContext


class Environment:
    def __init__(self, cwd: Path, result: Observation = Observation("ok", 0)):
        self.cwd = cwd
        self.result = result
        self.executions = []
        self.downloads = []
        self.interrupt = False

    def execute(self, command, *, extra_path=None, access=None):
        self.executions.append((command, extra_path, access))
        if self.interrupt:
            raise KeyboardInterrupt
        return self.result

    def download(self, url, path):
        self.downloads.append((url, path))
        if self.interrupt:
            raise KeyboardInterrupt
        return self.result


class ToolHandlerTests(unittest.TestCase):
    def test_read_access_runs_without_approval_callback_or_write_grant(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory).resolve()
            def unexpected_approval(*args):
                self.fail("Read access must not ask for approval")

            for approve in (None, unexpected_approval):
                with self.subTest(callback=approve):
                    environment = Environment(cwd)
                    result = execute_access(
                        {"command": "cat ../reference.md", "path": "../reference.md", "access": "read"},
                        ToolContext(environment, approve),
                    )
                    path = cwd.parent / "reference.md"
                    self.assertEqual(environment.executions, [("cat ../reference.md", path, "read")])
                    self.assertEqual(result.content, {"returncode": 0, "output": "ok"})
                    self.assertEqual(result.events, [AccessAudit(str(path), "read", "cat ../reference.md", True)])

    def test_access_approval_and_denial(self):
        for approved in (True, False):
            with self.subTest(approved=approved), TemporaryDirectory() as directory:
                cwd = Path(directory).resolve()
                environment = Environment(cwd)
                requests = []

                def approve(path, access, command):
                    requests.append((path, access, command))
                    return approved

                result = execute_access(
                    {"command": "mkdir ../test", "path": "..", "access": "write"},
                    ToolContext(environment, approve),
                )
                path = cwd.parent.resolve()
                self.assertEqual(requests, [(path, "write", "mkdir ../test")])
                self.assertEqual(result.events, [AccessAudit(str(path), "write", "mkdir ../test", approved)])
                self.assertEqual(environment.executions,
                                 [("mkdir ../test", path, "write")] if approved else [])
                self.assertEqual(result.content["returncode"], 0 if approved else 126)
                if not approved:
                    self.assertEqual(result.content["output"], f"User denied write access to {path}.\n")

    def test_download_failure_is_terminal_and_keeps_normalized_path(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory).resolve()
            environment = Environment(cwd, Observation("  timeout  ", 28))
            result = execute_download(
                {"url": "https://example.com/a.pt", "path": "models/../a.pt"},
                ToolContext(environment),
            )
            path = cwd / "a.pt"
            self.assertEqual(environment.downloads, [("https://example.com/a.pt", path)])
            self.assertEqual(result.events, [DownloadAudit("https://example.com/a.pt", str(path), True)])
            self.assertEqual(result.content, {"returncode": 28, "output": "  timeout  "})
            self.assertTrue(result.is_terminal)
            self.assertEqual(result.summary,
                             "Download did not complete; task stopped before changing the training strategy. timeout")

    def test_interrupted_execution_records_prior_decision(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory).resolve()
            environment = Environment(cwd)
            environment.interrupt = True
            audits = []
            context = ToolContext(environment, lambda path, access, command: True, audits.append)
            with self.assertRaises(KeyboardInterrupt):
                execute_access({"command": "mkdir ../test", "path": "..", "access": "write"}, context)
            self.assertEqual(audits, [AccessAudit(str(cwd.parent.resolve()), "write", "mkdir ../test", True)])

            audits.clear()
            with self.assertRaises(KeyboardInterrupt):
                execute_download({"url": "https://example.com/a.pt", "path": "a.pt"}, context)
            self.assertEqual(audits, [DownloadAudit("https://example.com/a.pt", str(cwd / "a.pt"), True)])

    def test_approved_command_exception_keeps_audit_and_runs_only_after_approval(self):
        with TemporaryDirectory() as directory:
            cwd = Path(directory).resolve()
            order = []

            class FailingEnvironment(Environment):
                def execute(self, command, *, extra_path=None, access=None):
                    order.append("execute")
                    raise RuntimeError("command failed")

            def approve(path, access, command):
                order.append("approve")
                return True

            audits = []
            with self.assertRaisesRegex(RuntimeError, "command failed"):
                execute_access(
                    {"command": "mkdir ../test", "path": "..", "access": "write"},
                    ToolContext(FailingEnvironment(cwd), approve, audits.append),
                )
            self.assertEqual(order, ["approve", "execute"])
            self.assertEqual(audits, [AccessAudit(str(cwd.parent.resolve()), "write",
                                                  "mkdir ../test", True)])


if __name__ == "__main__":
    unittest.main()
