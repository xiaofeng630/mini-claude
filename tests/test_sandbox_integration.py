"""Run against the host kernel and its real launcher. No mocked subprocesses."""

import shlex
import socket
import sys
import tempfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from repopilot.environment import LocalEnvironment, default_writable_roots
from repopilot.sandbox import sandbox_executable
from repopilot.storage import bash_output_directory


@pytest.fixture
def sandbox(monkeypatch):
    try:
        sandbox_executable()
    except RuntimeError as error:
        pytest.skip(str(error))
    # A repository checked out in /tmp cannot supply a read-only sibling fixture.
    root = Path(__file__).resolve().parent
    if root.is_relative_to(default_writable_roots(root)[1]):
        root = Path.home().resolve()
    assert not root.is_relative_to(default_writable_roots(root)[1])
    with TemporaryDirectory(dir=root) as temporary:
        project = Path(temporary) / "project"
        outside = project.with_name("outside")
        home = project.with_name("home")
        for directory in (project, outside, home):
            directory.mkdir()
        monkeypatch.setenv("HOME", str(home))
        # Use a canonical scratch base outside /tmp so the explicit scratch
        # grant is exercised even on macOS (where /var is a symlink).
        monkeypatch.setattr(tempfile, "tempdir", str(Path(temporary).resolve()))
        yield LocalEnvironment(project), outside, home


def test_real_write_grants_and_temporary_directories(sandbox):
    environment, outside, _ = sandbox
    external = outside / "existing"
    external.write_text("original")
    (environment.cwd / "external-link").symlink_to(external)
    assert environment.execute("cat external-link").output == "original"
    for access in (None, "read"):
        target = external if access else None
        result = environment.execute("printf changed > external-link", extra_path=target, access=access)
        assert result.returncode != 0
        assert external.read_text() == "original"

    result = environment.execute("printf approved > external-link", extra_path=external, access="write")
    assert result.returncode == 0, result.output
    assert external.read_text() == "approved"
    sibling = shlex.quote(str(outside / "sibling"))
    assert environment.execute(f"touch {sibling}", extra_path=external, access="write").returncode != 0
    assert environment.execute("printf changed > external-link").returncode != 0

    result = environment.execute(f"touch {sibling}", extra_path=outside, access="write")
    assert result.returncode == 0, result.output
    assert (outside / "sibling").is_file()
    result = environment.execute(
        'touch project-file && file=$(mktemp /tmp/repopilot-test.XXXXXXXX) && rm "$file" '
        '&& touch "$TMPDIR/scratch-file" && printf "%s" "$TMPDIR"')
    assert result.returncode == 0, result.output
    assert not Path(result.output).exists()
    assert (environment.cwd / "project-file").is_file()


def test_real_protected_paths_survive_ancestor_grants(sandbox):
    environment, _, home = sandbox
    settings = home / ".repopilot" / "settings.json"
    settings.parent.mkdir()
    settings.write_text("original")
    mcp = settings.with_name("mcp.json")
    archive = bash_output_directory(environment.cwd)
    archive.mkdir(parents=True)
    output = archive / "capture.raw"
    output.write_text("archive")
    credential = environment.cwd / ".repopilot.json"
    credential.write_text("credential")
    for path, contents in ((settings, "original"), (output, "archive"), (credential, "credential")):
        quoted = shlex.quote(str(path))
        result = environment.execute(f"cat {quoted}", extra_path=home, access="write")
        assert result.returncode == 0 and result.output == contents, result.output
        result = environment.execute(f"printf changed > {quoted}", extra_path=home, access="write")
        assert result.returncode != 0
        assert path.read_text() == contents

    for path in (settings.parent, archive.parent):
        source = shlex.quote(str(path))
        destination = shlex.quote(str(path.with_name("renamed")))
        assert environment.execute(f"mv {source} {destination}", extra_path=home, access="write").returncode != 0
        assert path.is_dir()
    assert environment.execute("touch settings.json").returncode != 0
    assert not (environment.cwd / "settings.json").exists()
    assert environment.execute(f"touch {shlex.quote(str(mcp))}", extra_path=home, access="write").returncode != 0
    assert not mcp.exists()


def test_real_output_archive_can_be_created_during_a_writable_home_grant(sandbox):
    environment, _, home = sandbox
    environment.output_memory_bytes = 8
    command = "printf '%02000d' 0"
    result = environment.execute(command, extra_path=home, access="write")
    assert result.returncode == 0 and result.output_complete, result.output
    assert result.output_file.read_bytes() == b"0" * 2000
    path = shlex.quote(str(result.output_file))
    assert environment.execute(f"printf changed > {path}", extra_path=home, access="write").returncode != 0
    assert result.output_file.read_bytes() == b"0" * 2000


def test_real_network_retains_loopback(sandbox):
    environment, _, _ = sandbox
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(2)
        address = listener.getsockname()
        code = f"import socket; socket.create_connection({address!r}, 2).sendall(b'hello')"
        result = environment.execute(f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}")
        assert result.returncode == 0, result.output
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(2)
            assert connection.recv(5) == b"hello"
