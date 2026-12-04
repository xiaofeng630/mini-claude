"""Mock Bubblewrap startup separately from kernel-backed integration tests."""

import os
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from repopilot import cli
from repopilot.environment import LocalEnvironment, Observation
from repopilot.sandbox import sandbox_executable
from repopilot.storage import bash_output_directory


@pytest.fixture
def linux(tmp_path, monkeypatch):
    project = tmp_path / "project"
    home = tmp_path / "home"
    project.mkdir()
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr("repopilot.sandbox.sys.platform", "linux")
    monkeypatch.setattr("repopilot.environment.sandbox_executable", lambda: Path("/usr/bin/bwrap"))
    # Model a checkout and home outside the real system /tmp, even if tmp_path
    # lives there. The mocked launcher never mounts these paths.
    system_tmp = tmp_path / "system-tmp"
    system_tmp.mkdir()
    monkeypatch.setattr("repopilot.environment.default_writable_roots", lambda cwd: (cwd, system_tmp))
    return LocalEnvironment(project), home


def test_bwrap_uses_filtered_environment_and_scopes_write_mounts(linux, monkeypatch):
    environment, home = linux
    external = home / "external"
    external.mkdir()
    credential = environment.cwd / ".repopilot.json"
    credential.write_text("fixture")
    absent_settings = environment.cwd / "settings.json"
    monkeypatch.setenv("REPOPILOT_API_KEY", "test-only")
    recordings = []
    failure = object()

    def record(args, *, cwd, env, **kwargs):
        assert cwd == environment.cwd
        assert args[:1] == ["/usr/bin/bwrap"]
        assert args[-4:] == ["--", "/bin/bash", "-c", "echo ready"]
        assert args[args.index("--ro-bind") + 1:][:2] == ["/", "/"]
        assert args[args.index("--proc") + 1] == "/proc"
        assert "--unshare-net" not in args
        assert "REPOPILOT_API_KEY" not in env
        assert env["TMPDIR"] == env["TMP"] == env["TEMP"]
        assert Path(env["TMPDIR"]).is_dir()
        assert absent_settings.is_dir()
        assert ["--ro-bind", str(credential), str(credential)] in [
            args[i:i + 3] for i in range(len(args))
        ]
        recordings.append(args)
        return failure

    def wait(self, process):
        assert process is failure
        return Observation("bwrap: namespace creation failed\n", 1)

    monkeypatch.setattr(subprocess, "Popen", record)
    monkeypatch.setattr(LocalEnvironment, "_wait_for_command", wait)
    for access in ("write", "read", None):
        path = external if access else None
        result = environment.execute("echo ready", extra_path=path, access=access)
        assert result == Observation("bwrap: namespace creation failed\n", 1)
        assert not absent_settings.exists()
    assert [str(external) in args for args in recordings] == [True, False, False]
    assert credential.read_text() == "fixture"
    assert not (home / ".repopilot").exists()


def test_missing_write_target_and_spawn_failure_do_not_run_plain_bash(linux, monkeypatch):
    environment, home = linux
    launches = []

    def fail(args, **kwargs):
        launches.append(args[0])
        raise OSError("launcher failed")

    monkeypatch.setattr(subprocess, "Popen", fail)
    result = environment.execute("echo ready", extra_path=home / "new", access="write")
    assert result.returncode == 126 and "existing parent directory" in result.output
    assert not launches
    with pytest.raises(OSError, match="launcher failed"):
        environment.execute("echo ready")
    assert launches == ["/usr/bin/bwrap"]
    assert not (environment.cwd / "settings.json").exists()


def test_broad_grant_mounts_existing_protections_after_writes(linux, monkeypatch):
    environment, home = linux
    settings = home / ".repopilot" / "settings.json"
    settings.parent.mkdir()
    settings.write_text("fixture")
    archive = bash_output_directory(environment.cwd)
    archive.mkdir(parents=True)
    mcp = settings.with_name("mcp.json")
    launches = []

    def record(args, **kwargs):
        launches.append(args)
        assert mcp.is_dir()

    monkeypatch.setattr(subprocess, "Popen", record)
    monkeypatch.setattr(LocalEnvironment, "_wait_for_command", lambda *_: Observation("", 0))
    assert environment.execute("true", extra_path=home, access="write").returncode == 0
    args, = launches
    for path in (settings, mcp, archive):
        index = args.index(str(path))
        assert args[index - 1:index + 2] == ["--ro-bind", str(path), str(path)]
        assert index > args.index(str(path.parent))
    assert not mcp.exists()
    assert environment.execute("true", extra_path=archive, access="write").returncode == 126
    assert len(launches) == 1


def test_mount_cleanup_preserves_output_created_by_the_host(linux, monkeypatch):
    environment, home = linux
    archive = bash_output_directory(environment.cwd)
    runtime = home / ".repopilot"

    def wait(*_):
        assert runtime.is_dir()
        archive.mkdir(parents=True)
        (archive / "capture.raw").write_text("host output")
        return Observation("", 0)

    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(LocalEnvironment, "_wait_for_command", wait)
    assert environment.execute("true", extra_path=home, access="write").returncode == 0
    assert (archive / "capture.raw").read_text() == "host output"
    assert not (environment.cwd / "settings.json").exists()


@pytest.mark.parametrize("alias", ["symlink", "hardlink", "external-hardlink"])
def test_ambiguous_protected_alias_fails_closed(linux, monkeypatch, alias):
    environment, home = linux
    target = environment.cwd / "other"
    target.write_text("fixture")
    config = environment.cwd / "settings.json"
    if alias == "external-hardlink":
        config = home / ".repopilot" / "settings.json"
        config.parent.mkdir()
    if alias == "symlink":
        config.symlink_to(target)
    else:
        os.link(target, config)
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("launched"))
    assert environment.execute("true").returncode == 126


@pytest.mark.parametrize("available", [True, False])
def test_cli_checks_linux_backend_before_prompt(monkeypatch, available):
    monkeypatch.setattr("repopilot.sandbox.sys.platform", "linux")
    monkeypatch.setattr(Path, "is_file", lambda path: path == Path("/usr/bin/bwrap"))
    monkeypatch.setattr("repopilot.sandbox.os.access", lambda *_: available)
    monkeypatch.setattr(cli, "load_settings", lambda **_: (None,) * 6 + (True,))
    prompted = []
    monkeypatch.setattr(cli, "prompt_task", lambda: prompted.append(True))
    result = CliRunner().invoke(cli.app)
    if available:
        assert sandbox_executable() == Path("/usr/bin/bwrap")
        assert result.exit_code == 0 and prompted
    else:
        assert result.exit_code != 0 and not prompted
        assert "sudo apt install bubblewrap" in result.output
