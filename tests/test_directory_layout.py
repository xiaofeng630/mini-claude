"""Runtime storage and target-project skill isolation; all user data is temporary."""

import hashlib
import json
import os
import shlex
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from typer.testing import CliRunner

from repopilot import cli
from repopilot.environment import LocalEnvironment
from repopilot.model import TextReply, parse_reply
from repopilot.session_log import read_session
from repopilot.skills import SkillError, SkillManager
from repopilot.storage import new_session_path, project_storage, project_storage_path, save_tool_output
from repopilot.tools import create_default_registry


MACOS = sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file()


def write_skill(root, name, description, body):
    path = root / "skills" / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}")
    return path


class Model:
    def __init__(self):
        self.registry = create_default_registry()
        self.inputs = []

    def query(self, messages):
        self.inputs.append(deepcopy(messages))
        if len(self.inputs) == 1:
            return parse_reply({"role": "assistant", "tool_calls": [{
                "id": "review", "type": "function",
                "function": {"name": "load_skill", "arguments": '{"name":"code-review"}'},
            }]})
        return TextReply({"role": "assistant", "content": "Done"}, "Done")


class DirectoryLayoutTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.home = self.root / "home"
        self.target = self.root / "visionflow-ai"
        self.source = self.root / "mini-claude"
        for directory in (self.home, self.target, self.source):
            directory.mkdir()
        home_patch = patch.object(Path, "home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def configure_model(self):
        settings = self.home / ".repopilot/settings.json"
        settings.parent.mkdir(exist_ok=True)
        settings.write_text(json.dumps({"model": "openai/test", "api_base": "https://example.test",
                                        "api_key": "fake", "max_context_tokens": 12000}))

    def run_cli(self, target, model, task="Review\n/exit\n"):
        previous = Path.cwd()
        try:
            os.chdir(target)
            with patch.object(cli, "LitellmModel", return_value=model):
                result = CliRunner().invoke(cli.app, [], input=task)
        finally:
            os.chdir(previous)
        self.assertEqual(result.exit_code, 0, result.output)
        return result

    def test_project_path_computation_is_stable_and_has_no_side_effects(self):
        expected_id = "visionflow-ai-" + hashlib.sha256(str(self.target).encode()).hexdigest()[:12]
        path = project_storage_path(self.target)
        self.assertEqual(path, self.home / ".repopilot/projects" / expected_id)
        self.assertFalse((self.home / ".repopilot").exists())
        self.assertFalse((self.target / ".repopilot").exists())
        self.assertEqual(project_storage(self.target), path)
        self.assertEqual(json.loads((path / "project.json").read_text()), {"path": str(self.target)})

    @unittest.skipUnless(MACOS, "CLI requires macOS")
    def test_visionflow_cli_uses_user_sessions_and_target_skill_override(self):
        self.configure_model()
        write_skill(self.home / ".repopilot", "code-review", "USER_SCOPE_ONLY", "USER_BODY")
        selected = write_skill(self.target / ".repopilot", "code-review", "TARGET_SCOPE_ONLY", "TARGET_BODY")
        write_skill(self.source / ".repopilot", "source-only", "SOURCE_SCOPE_ONLY", "SOURCE_BODY")
        model = Model()
        result = self.run_cli(self.target, model)
        records = list((project_storage_path(self.target) / "sessions").glob("*.jsonl"))
        self.assertEqual(len(records), 1)
        self.assertIn(str(records[0]), result.output)
        saved = read_session(records[0])
        self.assertEqual(saved["project_directory"], str(self.target))
        self.assertEqual(saved["loaded_skill_calls"], {"code-review": "review"})
        payload = json.loads(saved["messages"][3]["content"])
        self.assertEqual(payload["body"], "TARGET_BODY")
        self.assertEqual(Path(payload["directory"]), selected.parent)
        prompt = model.inputs[0][0]["content"]
        self.assertIn("TARGET_SCOPE_ONLY", prompt)
        self.assertNotIn("USER_SCOPE_ONLY", prompt)
        self.assertNotIn("SOURCE_SCOPE_ONLY", prompt)
        self.assertEqual(sorted(path.name for path in (self.target / ".repopilot").iterdir()), ["skills"])

    @unittest.skipUnless(MACOS, "CLI requires macOS")
    def test_other_projects_share_user_skills_but_have_separate_sessions(self):
        self.configure_model()
        write_skill(self.home / ".repopilot", "code-review", "USER_SCOPE_ONLY", "USER_BODY")
        other = self.root / "other-project"
        other.mkdir()
        for target in (self.target, other):
            model = Model()
            self.run_cli(target, model)
            records = list((project_storage_path(target) / "sessions").glob("*.jsonl"))
            self.assertEqual(len(records), 1)
            self.assertEqual(json.loads(read_session(records[0])["messages"][3]["content"])["body"], "USER_BODY")
            self.assertFalse((target / ".repopilot").exists())
        self.assertNotEqual(project_storage_path(self.target), project_storage_path(other))

    @unittest.skipUnless(MACOS, "CLI requires macOS")
    def test_cli_exit_without_task_does_not_create_runtime_or_skill_directories(self):
        self.configure_model()
        self.run_cli(self.target, Model(), task="/exit\n")
        self.assertFalse((self.home / ".repopilot/projects").exists())
        self.assertFalse((self.home / ".repopilot/skills").exists())
        self.assertFalse((self.target / ".repopilot").exists())

    def test_runtime_skills_and_source_or_claude_skills_are_not_discovered(self):
        write_skill(self.home / ".repopilot", "user-review", "User review", "USER_BODY")
        write_skill(self.target / ".repopilot", "project-review", "Project review", "PROJECT_BODY")
        for root, name in ((project_storage_path(self.target), "runtime-only"),
                           (self.source / ".repopilot", "source-only"),
                           (self.home / ".claude", "claude-user"),
                           (self.target / ".claude", "claude-project")):
            write_skill(root, name, "Excluded skill", "EXCLUDED_BODY")
        manager = SkillManager(self.target)
        self.assertEqual({item.name for item in manager.discover_skills()}, {"user-review", "project-review"})
        for name in ("runtime-only", "source-only", "claude-user", "claude-project"):
            with self.assertRaises(SkillError):
                manager.load_skill(name)

    def test_new_archives_are_under_user_runtime_and_legacy_files_are_unchanged(self):
        legacy = self.target / ".repopilot-tool-results/old-run/original.json"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("legacy output retained")
        path = save_tool_output(self.target, "new-run", '{"output":"complete result"}')
        self.assertEqual(path.parent, project_storage_path(self.target) / "tool-results/new-run")
        self.assertEqual(path.read_text(), '{"output":"complete result"}')
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(legacy.read_text(), "legacy output retained")
        self.assertEqual(list(legacy.parent.parent.rglob("*.json")), [legacy])
        self.assertFalse((self.target / ".repopilot").exists())

    def test_archive_paths_reject_traversal_and_symlinks(self):
        with self.assertRaises(ValueError):
            save_tool_output(self.target, "../outside", "bad")
        self.assertFalse((self.home / ".repopilot").exists())
        runtime = project_storage(self.target)
        outside = self.root / "outside"
        outside.mkdir()
        (runtime / "tool-results").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            save_tool_output(self.target, "run", "bad")
        self.assertEqual(list(outside.iterdir()), [])

    @unittest.skipUnless(MACOS, "macOS sandbox-exec required")
    def test_sandbox_reads_archives_settings_sessions_and_other_projects_without_write_access(self):
        self.configure_model()
        current = save_tool_output(self.target, "run", "CURRENT_ARCHIVE")
        other = self.root / "other-project"
        other.mkdir()
        other_archive = save_tool_output(other, "run", "OTHER_ARCHIVE_SECRET")
        session = new_session_path(self.target)
        session.write_text("SESSION_SECRET")
        environment = LocalEnvironment(self.target)
        self.assertEqual(environment.execute(f"cat {shlex.quote(str(current))}").output, "CURRENT_ARCHIVE")
        for path, secret in ((self.home / ".repopilot/settings.json", "fake"),
                             (session, "SESSION_SECRET"), (other_archive, "OTHER_ARCHIVE_SECRET")):
            result = environment.execute(f"cat {shlex.quote(str(path))}")
            self.assertEqual(result.returncode, 0, result.output)
            self.assertIn(secret, result.output)
        self.assertNotEqual(environment.execute(f"printf changed > {shlex.quote(str(current))}").returncode, 0)
        self.assertEqual(current.read_text(), "CURRENT_ARCHIVE")

    @unittest.skipUnless(MACOS, "macOS sandbox-exec required")
    def test_sandbox_reads_archive_symlink_without_granting_session_writes(self):
        session = new_session_path(self.target)
        session.write_text("SESSION_SECRET")
        runtime = project_storage_path(self.target)
        (runtime / "tool-results").symlink_to(session.parent, target_is_directory=True)
        alias = runtime / "tool-results" / session.name
        result = LocalEnvironment(self.target).execute(f"cat {shlex.quote(str(alias))}")
        self.assertEqual(result.returncode, 0, result.output)
        self.assertEqual(result.output, "SESSION_SECRET")
        result = LocalEnvironment(self.target).execute(f"printf changed > {shlex.quote(str(alias))}")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(session.read_text(), "SESSION_SECRET")


if __name__ == "__main__":
    unittest.main()
