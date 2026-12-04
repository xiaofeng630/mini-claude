"""Real filesystem sandbox checks, with mocked model replies and isolated files."""

import json
import shlex
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from typer.testing import CliRunner

from repopilot import cli
from repopilot.context import ContextSettings
from repopilot.environment import LocalEnvironment
from repopilot.model import ReasoningSettings, TextReply, parse_reply
from repopilot.session_log import read_session
from repopilot.tools import create_default_registry
from repopilot.tools.builtins import execute_access
from repopilot.tools.types import ToolContext


def tool(tool_name, identifier, **arguments):
    return parse_reply({"role": "assistant", "tool_calls": [{
        "id": identifier, "type": "function",
        "function": {"name": tool_name, "arguments": json.dumps(arguments)},
    }]})


class Model:
    def __init__(self, replies):
        self.registry = create_default_registry()
        self.replies = list(replies)
        self.requests = []

    def query(self, messages):
        self.requests.append(list(messages))
        return self.replies.pop(0) if self.replies else TextReply(
            {"role": "assistant", "content": "Done"}, "Done")


@unittest.skipUnless(sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file(),
                     "Requires macOS sandbox-exec")
class ReadAccessPolicyTests(unittest.TestCase):
    def setUp(self):
        # Outside-project fixtures must also be outside globally writable /tmp.
        temporary = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = self.root / "project"
        self.home = self.root / "home"
        self.project.mkdir()
        self.home.mkdir()
        home_patch = patch.object(Path, "home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)
        self.environment = LocalEnvironment(self.project)
        self.reference = self.home / ".repopilot/skills/skill-creator/references/schemas.md"
        self.reference.parent.mkdir(parents=True)
        self.reference.write_text("# Schemas\nREFERENCE_CONTENT\n")
        (self.reference.parent.parent / "SKILL.md").write_text(
            "---\nname: skill-creator\ndescription: Explain skill evaluation schemas\n---\n"
            "Read references/schemas.md only when needed.\n")

    def unexpected_approval(self, *args):
        self.fail("Reading must not ask for approval")

    def test_external_files_and_previously_blocked_directories_are_readable(self):
        files = (self.reference, self.home / ".ssh/test-key", self.home / ".aws/config",
                 self.home / ".claude/skills/example.txt", self.home / ".codex/example.txt",
                 self.home / ".netrc", self.home / ".repopilot/settings.json")
        for path in files:
            with self.subTest(path=path.relative_to(self.home)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("TEST_FIXTURE_ONLY")
                result = self.environment.execute(f"cat {shlex.quote(str(path))}")
                self.assertEqual((result.returncode, result.output), (0, "TEST_FIXTURE_ONLY"))
        listing = self.environment.execute(f"ls {shlex.quote(str(self.reference.parent))}")
        self.assertEqual(listing.returncode, 0, listing.output)
        self.assertIn("schemas.md", listing.output)

    def test_read_grant_cannot_write_delete_rename_or_change_metadata(self):
        original = self.reference.read_text()
        mode = self.reference.stat().st_mode
        quoted = shlex.quote(str(self.reference))
        moved = self.reference.with_name("moved.md")
        created = self.reference.parent / "created"
        commands = (
            f"printf overwritten > {quoted}", f"printf appended >> {quoted}",
            f"rm {quoted}", f"mv {quoted} {shlex.quote(str(moved))}",
            f"chmod 777 {quoted}", f"mkdir {shlex.quote(str(created))}",
        )
        for command in commands:
            with self.subTest(command=command):
                result = execute_access(
                    {"command": command, "path": str(self.reference.parent), "access": "read"},
                    ToolContext(self.environment, self.unexpected_approval),
                )
                self.assertNotEqual(result.content["returncode"], 0)
                self.assertEqual(self.reference.read_text(), original)
                self.assertEqual(self.reference.stat().st_mode, mode)
                self.assertFalse(moved.exists())
                self.assertFalse(created.exists())

    def test_symlink_read_does_not_allow_external_write_or_delete(self):
        link = self.project / "reference.md"
        link.symlink_to(self.reference)
        self.assertEqual(self.environment.execute("cat reference.md").output, self.reference.read_text())
        self.assertNotEqual(self.environment.execute("printf changed > reference.md").returncode, 0)
        self.assertNotEqual(self.environment.execute(f"rm {shlex.quote(str(self.reference))}").returncode, 0)
        self.assertIn("REFERENCE_CONTENT", self.reference.read_text())

    def test_external_write_approval_stays_scoped_to_one_command(self):
        command = f"printf approved >> {shlex.quote(str(self.reference))}"
        requests = []

        def approve(path, access, requested_command):
            requests.append((path, access, requested_command))
            return True

        result = execute_access(
            {"command": command, "path": str(self.reference), "access": "write"},
            ToolContext(self.environment, approve),
        )
        self.assertEqual(requests, [(self.reference, "write", command)])
        self.assertEqual(result.content["returncode"], 0, result.content)
        self.assertTrue(self.reference.read_text().endswith("approved"))
        self.assertNotEqual(self.environment.execute(command).returncode, 0)
        denied = execute_access(
            {"command": f"rm {shlex.quote(str(self.reference))}",
             "path": str(self.reference), "access": "write"},
            ToolContext(self.environment, lambda *args: False),
        )
        self.assertEqual(denied.content["returncode"], 126)
        self.assertTrue(self.reference.exists())

    def test_cli_loads_skill_then_reads_reference_without_confirmation(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                command = f"cat {shlex.quote(str(self.reference))}"
                arguments = {"command": command, "progress": "Read the schema reference"}
                if legacy:
                    arguments.update(path=str(self.reference), access="read")
                model = Model([
                    tool("load_skill", "skill-1", name="skill-creator"),
                    tool("bash_with_access" if legacy else "bash", "read-1", **arguments),
                ])
                log = self.project / f"session-{legacy}.jsonl"
                with (patch.object(cli, "load_settings", return_value=(
                          "openai/test", "https://example.test", "fake", 12000, ContextSettings(), ReasoningSettings(), True)),
                      patch.object(cli, "LitellmModel", return_value=model),
                      patch.object(cli, "new_session_path", return_value=log),
                      patch.object(cli, "migrate_legacy_runs", return_value=0),
                      patch.object(Path, "cwd", return_value=self.project),
                      patch.object(cli.typer, "confirm", side_effect=self.unexpected_approval)):
                    result = CliRunner().invoke(cli.app, [], input="Explain the schemas\n/exit\n")
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertNotIn("Allow this command", result.output)
                self.assertIn("Status: loaded", result.output)
                saved = read_session(log)
                reference_result = next(message for message in saved["messages"]
                                        if message.get("tool_call_id") == "read-1")
                self.assertEqual(json.loads(reference_result["content"]),
                                 {"returncode": 0, "output": self.reference.read_text()})
                self.assertEqual(saved["loaded_skill_calls"], {"skill-creator": "skill-1"})
                decisions = saved["access_decisions"]
                self.assertEqual(len(decisions), int(legacy))
                if legacy:
                    self.assertEqual(decisions[0], {
                        "path": str(self.reference), "access": "read", "command": command, "approved": True})
                self.assertIn("REFERENCE_CONTENT", json.dumps(model.requests[-1]))


if __name__ == "__main__":
    unittest.main()
