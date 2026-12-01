import json
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.storage import migrate_legacy_runs, new_session_path, project_storage


with TemporaryDirectory() as directory:
    root = Path(directory)
    home = root / "home"
    first = root / "team-a" / "project"
    second = root / "team-b" / "project"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    home.mkdir()

    first_session = new_session_path(first, home)
    second_session = new_session_path(second, home)
    assert first_session.parent != second_session.parent
    assert first_session.parent.parent.name.startswith("project-")
    assert json.loads((first_session.parent.parent / "project.json").read_text()) == {"path": str(first.resolve())}
    assert (home / ".repopilot").stat().st_mode & 0o777 == 0o700
    assert (home / ".repopilot" / "projects").stat().st_mode & 0o777 == 0o700
    assert first_session.parent.parent.stat().st_mode & 0o777 == 0o700
    assert first_session.parent.stat().st_mode & 0o777 == 0o700
    assert (first_session.parent.parent / "project.json").stat().st_mode & 0o777 == 0o600

    legacy = home / ".repopilot" / "runs"
    legacy.mkdir()
    for repo, name in ((first, "first"), (second, "second")):
        (legacy / f"{name}.json").write_text(json.dumps({
            "status": "submitted",
            "steps": 1,
            "messages": [
                {"role": "system", "content": "Test"},
                {"role": "user", "content": f"Project directory: {repo.resolve()}\nTask: Example"},
            ],
            "summary": name,
        }))
    (legacy / "unknown.json").write_text('{"messages": []}')

    assert migrate_legacy_runs(home) == 2
    assert migrate_legacy_runs(home) == 0
    assert not (legacy / "first.json").exists()
    assert not (legacy / "second.json").exists()
    assert (legacy / "unknown.json").exists()
    for repo, name in ((first, "first"), (second, "second")):
        saved = project_storage(repo, home) / "sessions" / f"{name}.json"
        assert json.loads(saved.read_text())["summary"] == name
        assert saved.stat().st_mode & 0o777 == 0o600

    collision = legacy / "first.json"
    collision.write_text(json.dumps({"messages": [
        {"role": "system", "content": "Test"},
        {"role": "user", "content": f"Project directory: {first.resolve()}\nTask: Other"},
    ]}))
    assert migrate_legacy_runs(home) == 0
    assert collision.exists()
    assert json.loads((project_storage(first, home) / "sessions" / "first.json").read_text())["summary"] == "first"

print("PASS: sessions are separated by project and recognizable legacy records are preserved")
