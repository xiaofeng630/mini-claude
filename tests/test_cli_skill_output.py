"""Skill visibility through the existing Agent/CLI output, without API calls."""

import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from typer.testing import CliRunner

import repopilot.cli as cli
from repopilot.agent import Agent
from repopilot.context import ContextSettings
from repopilot.environment import Observation
from repopilot.model import ReasoningSettings, TextReply, parse_reply
from repopilot.session_log import read_events, read_session
from repopilot.skills import SkillError
from repopilot.tools import create_default_registry


BODY = "# Private instructions\nSKILL_BODY_MUST_NOT_APPEAR_IN_TERMINAL\n"


def tool(tool_name="load_skill", identifier="skill-1", **arguments):
    return parse_reply({"role": "assistant", "tool_calls": [{
        "id": identifier, "type": "function",
        "function": {"name": tool_name, "arguments": json.dumps(arguments or {"name": "code-review"})},
    }]})


class Model:
    def __init__(self, *replies):
        self.registry = create_default_registry()
        self.replies = list(replies)

    def query(self, messages):
        return self.replies.pop(0) if self.replies else TextReply({"role": "assistant", "content": "Done"}, "Done")


class SkillOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.home, self.project = root / "home", root / "project"
        self.home.mkdir()
        self.project.mkdir()
        self.log = self.project / "session.jsonl"
        home_patch = patch.object(Path, "home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def write_skill(self, root):
        path = root / ".repopilot/skills/code-review/SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text("---\nname: code-review\ndescription: Review code\n---\n" + BODY)
        return path

    def run_agent(self, *replies, environment=None):
        model = Model(*replies)
        agent = Agent(model, environment or SimpleNamespace(cwd=self.project))
        display = StringIO()
        with redirect_stdout(display):
            result = agent.run("Review", output=self.log)
        return display.getvalue(), result

    def test_project_skill_shows_name_relative_source_and_loaded_status(self):
        source = self.write_skill(self.project)
        terminal, result = self.run_agent(tool())
        self.assertEqual(terminal, "\nStep 1: Loading skill: code-review\n"
                         "  Source: .repopilot/skills/code-review/SKILL.md\n  Status: loaded\n")
        self.assertNotIn("Private instructions", terminal)
        self.assertNotIn("SKILL_BODY_MUST_NOT_APPEAR_IN_TERMINAL", terminal)
        saved = read_session(self.log)
        payload = json.loads(saved["messages"][3]["content"])
        self.assertEqual(payload, {"status": "loaded", "name": "code-review", "directory": str(source.parent), "body": BODY})
        self.assertEqual(saved["loaded_skill_calls"], {"code-review": "skill-1"})
        self.assertEqual(saved["messages"], result.messages)
        events = read_events(self.log)
        self.assertEqual({event["type"] for event in events},
                         {"task_start", "message", "tool_call", "model_call", "state"})
        call_event = next(event for event in events if event["type"] == "tool_call")
        result_event = next(event for event in events if event["type"] == "message" and event["message"].get("role") == "tool")
        self.assertEqual(result_event["tool_call_event_id"], call_event["id"])

    def test_user_skill_shows_its_absolute_source(self):
        source = self.write_skill(self.home)
        terminal, _ = self.run_agent(tool())
        self.assertIn(f"  Source: {source}\n", terminal)
        self.assertIn("  Status: loaded\n", terminal)
        self.assertNotIn("SKILL_BODY_MUST_NOT_APPEAR_IN_TERMINAL", terminal)

    def test_missing_skill_shows_short_error_and_task_can_continue(self):
        terminal, result = self.run_agent(tool(name="missing"))
        self.assertEqual(terminal, "\nStep 1: Loading skill: missing\n  Status: error\n"
                         "  Error: Unknown skill: missing\n")
        self.assertEqual(result.status, "submitted")
        self.assertEqual(result.loaded_skills, {})

    def test_load_failure_error_is_one_line_and_bounded(self):
        self.write_skill(self.project)
        agent = Agent(Model(tool()), SimpleNamespace(cwd=self.project))
        error = "Cannot read skill.\n" + "detail " * 100
        display = StringIO()
        with patch.object(agent.skill_manager, "load_skill", side_effect=SkillError(error)), redirect_stdout(display):
            result = agent.run("Review", output=self.log)
        terminal = display.getvalue()
        lines = terminal.splitlines()
        error_line = next(line for line in lines if line.startswith("  Error: "))
        self.assertLessEqual(len(error_line.removeprefix("  Error: ")), 200)
        self.assertTrue(error_line.endswith("..."))
        self.assertEqual(len(lines), 4)
        self.assertIn("  Status: error\n", terminal)
        self.assertEqual(json.loads(result.messages[3]["content"])["output"], error)

    def test_repeated_load_shows_status_and_cached_source_without_reloading(self):
        self.write_skill(self.project)
        agent = Agent(Model(tool(), tool(identifier="skill-2")), SimpleNamespace(cwd=self.project))
        display = StringIO()
        with patch.object(agent.skill_manager, "load_skill", wraps=agent.skill_manager.load_skill) as load, redirect_stdout(display):
            result = agent.run("Review", output=self.log)
        terminal = display.getvalue()
        self.assertEqual(load.call_count, 1)
        self.assertEqual(terminal.count("Source: .repopilot/skills/code-review/SKILL.md"), 2)
        self.assertIn("Step 2: Loading skill: code-review\n", terminal)
        self.assertIn("  Status: already_loaded\n", terminal)
        self.assertNotIn("SKILL_BODY_MUST_NOT_APPEAR_IN_TERMINAL", terminal)
        repeated = json.loads(result.messages[5]["content"])
        self.assertEqual(repeated["status"], "already_loaded")
        self.assertNotIn("directory", repeated)
        self.assertNotIn("body", repeated)
        self.assertEqual(read_session(self.log)["loaded_skill_calls"], {"code-review": "skill-1"})

    def test_following_bash_keeps_its_progress_command_and_step_number(self):
        self.write_skill(self.project)
        commands = []

        def execute(command):
            commands.append(command)
            return Observation("FULL_BASH_OUTPUT", 0)

        environment = SimpleNamespace(cwd=self.project, execute=execute)
        terminal, result = self.run_agent(
            tool(), tool("bash", "bash-1", command="ls -la", progress="Inspect the project"), environment=environment)
        self.assertIn("Step 1: Loading skill: code-review\n", terminal)
        self.assertIn("Step 2: Inspect the project\n  Command: ls -la\n", terminal)
        self.assertNotIn("FULL_BASH_OUTPUT", terminal)
        self.assertEqual(commands, ["ls -la"])
        self.assertEqual(json.loads(result.messages[5]["content"])["output"], "FULL_BASH_OUTPUT")

    @unittest.skipUnless(sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file(), "CLI requires macOS")
    def test_cli_displays_skill_result_without_body(self):
        self.write_skill(self.project)
        with (patch.object(cli, "load_settings", return_value=("openai/test", "https://example.test", "fake", 12000, ContextSettings(), ReasoningSettings(), True)),
              patch.object(cli, "LitellmModel", return_value=Model(tool())),
              patch.object(cli, "LocalEnvironment", return_value=SimpleNamespace(cwd=self.project)),
              patch.object(cli, "new_session_path", return_value=self.log),
              patch.object(cli, "migrate_legacy_runs", return_value=0),
              patch.object(Path, "cwd", return_value=self.project)):
            result = CliRunner().invoke(cli.app, [], input="Review\n/exit\n")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("Step 1: Loading skill: code-review\n", result.output)
        self.assertIn("  Source: .repopilot/skills/code-review/SKILL.md\n  Status: loaded\n", result.output)
        self.assertNotIn("SKILL_BODY_MUST_NOT_APPEAR_IN_TERMINAL", result.output)
        self.assertEqual(read_session(self.log)["loaded_skill_calls"], {"code-review": "skill-1"})


if __name__ == "__main__":
    unittest.main()
