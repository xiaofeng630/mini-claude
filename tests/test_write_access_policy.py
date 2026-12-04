"""模型误用 bash_with_access 时，项目固有写权限不应再次审批。"""

import json
import shlex
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from typer.testing import CliRunner

from repopilot import cli
from repopilot.agent import Agent
from repopilot.context import ContextSettings
from repopilot.environment import LocalEnvironment, Observation, default_writable_roots
from repopilot.model import ReasoningSettings, TextReply, parse_reply
from repopilot.tools import create_default_registry
from repopilot.tools.builtins import execute_access
from repopilot.tools.types import ToolContext


@pytest.fixture
def project(monkeypatch):
    # 外部路径必须不在默认可写 /tmp 中，避免把正常临时写入误判成越界。
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
        root = Path(temporary).resolve()
        home = root / "home"
        home.mkdir()
        target = root / "project"
        target.mkdir()
        monkeypatch.setattr(Path, "home", lambda: home)
        yield target


class Environment:
    def __init__(self, cwd):
        self.cwd = cwd
        self.executions = []

    def execute(self, command, **kwargs):
        self.executions.append((command, kwargs))
        return Observation("ok", 0)


def unexpected_approval(*args):
    pytest.fail("Default project write must not request approval")


@pytest.mark.parametrize("relative", ["CODING_STANDARDS.md", "new/nested/file.md", "sub/../file.md", "."])
@pytest.mark.parametrize("absolute", [False, True])
def test_project_paths_do_not_prompt_or_add_grants(project, relative, absolute, capsys):
    environment = Environment(project)
    path = str(project / relative) if absolute else relative
    result = execute_access({"command": "original command", "path": path, "access": "write"},
                            ToolContext(environment, unexpected_approval))
    assert result.content["returncode"] == 0
    assert environment.executions == [("original command", {})]
    assert result.events[0].approved
    assert result.events[0].path == str((project / relative).resolve())
    terminal = capsys.readouterr().out
    assert "Write access already allowed" in terminal
    assert "Requested write access" not in terminal


def test_default_project_access_works_without_approval_callback(project):
    environment = Environment(project)
    result = execute_access({"command": "rm file.md", "path": "file.md", "access": "write"},
                            ToolContext(environment))
    assert result.content["returncode"] == 0
    assert environment.executions == [("rm file.md", {})]


def test_system_tmp_uses_same_default_policy(project):
    environment = Environment(project)
    temporary = Path("/tmp") / "repopilot-test-policy-file"
    execute_access({"command": "test command", "path": str(temporary), "access": "write"},
                   ToolContext(environment, unexpected_approval))
    assert environment.executions == [("test command", {})]
    assert default_writable_roots(project) == (project, Path("/tmp").resolve())


@pytest.mark.parametrize("relative", ["../outside/file.md", "../project-backup/file.md", "../file.md"])
def test_siblings_and_traversal_still_request_external_write(project, relative):
    environment = Environment(project)
    requests = []

    def deny(path, access, command):
        requests.append((path, access, command))
        return False

    result = execute_access({"command": "test command", "path": relative, "access": "write"},
                            ToolContext(environment, deny))
    assert requests == [((project / relative).resolve(), "write", "test command")]
    assert not environment.executions
    assert result.content["returncode"] == 126


def test_symlink_uses_real_target_instead_of_project_prefix(project):
    outside = project.parent / "outside"
    outside.mkdir()
    (project / "link").symlink_to(outside, target_is_directory=True)
    requests = []
    environment = Environment(project)

    def deny(path, access, command):
        requests.append(path)
        return False

    result = execute_access({"command": "test command", "path": "link/file.md", "access": "write"},
                            ToolContext(environment, deny))
    assert requests == [outside / "file.md"]
    assert result.content["returncode"] == 126
    assert not environment.executions
    alias = project.parent / "project-alias"
    alias.symlink_to(project, target_is_directory=True)
    execute_access({"command": "test command", "path": str(alias / "file.md"), "access": "write"},
                   ToolContext(environment, unexpected_approval))
    assert environment.executions == [("test command", {})]


MACOS = sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file()


@pytest.mark.skipif(not MACOS, reason="requires macOS sandbox-exec")
def test_real_project_create_rename_delete_need_no_approval_even_on_repetition(project):
    environment = LocalEnvironment(project)
    commands = ("mkdir -p sub", "printf ready > sub/file.md", "mv sub/file.md sub/moved.md",
                "rm sub/moved.md", "rmdir sub")
    for _ in range(2):
        for command in commands:
            result = execute_access({"command": command, "path": str(project), "access": "write"},
                                    ToolContext(environment, unexpected_approval))
            assert result.content["returncode"] == 0, result.content
    assert not (project / "sub").exists()


@pytest.mark.skipif(not MACOS, reason="requires macOS sandbox-exec")
def test_default_path_cannot_smuggle_external_writes_or_modify_protected_config(project):
    environment = LocalEnvironment(project)
    outside = project.parent / "external.md"
    outside.write_text("original")
    settings = project / "settings.json"
    settings.write_text("original configuration")
    for target in (outside, settings):
        result = execute_access({"command": "printf changed > " + shlex.quote(str(target)),
                                 "path": str(project), "access": "write"},
                                ToolContext(environment, unexpected_approval))
        assert result.content["returncode"] != 0
    assert outside.read_text() == "original"
    assert settings.read_text() == "original configuration"


class Model:
    def __init__(self, project):
        self.registry = create_default_registry()
        self.project = project
        self.count = 0

    def query(self, messages):
        self.count += 1
        if self.count == 1:
            return parse_reply({"role": "assistant", "tool_calls": [{
                "id": "mistaken-access-tool", "type": "function", "function": {
                    "name": "bash_with_access", "arguments": json.dumps({
                        "command": "printf ready > CODING_STANDARDS.md",
                        "path": str(self.project / "CODING_STANDARDS.md"),
                        "access": "write", "progress": "Create the requested project document",
                    }),
                },
            }]})
        return TextReply({"role": "assistant", "content": "Done"}, "Done")


@pytest.mark.skipif(not MACOS, reason="requires macOS sandbox-exec")
def test_cli_model_misclassification_never_reaches_confirmation(project, monkeypatch):
    monkeypatch.setattr(Path, "cwd", lambda: project)
    monkeypatch.setattr(cli, "load_settings", lambda **kwargs: (
        "openai/test", "https://example.test", "fake", 64000, ContextSettings(), ReasoningSettings(), True))
    monkeypatch.setattr(cli, "LitellmModel", lambda *args: Model(project))
    monkeypatch.setattr(cli, "new_session_path", lambda *args: project / "session.jsonl")
    monkeypatch.setattr(cli, "migrate_legacy_runs", lambda: 0)
    monkeypatch.setattr(cli.typer, "confirm", unexpected_approval)
    monkeypatch.setattr(cli, "MCPManager", lambda *args, **kwargs: NoMCP())
    result = CliRunner().invoke(cli.app, [], input="Create a project document\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Allow this command" not in result.output
    assert (project / "CODING_STANDARDS.md").read_text() == "ready"


class NoMCP:
    connections = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass
