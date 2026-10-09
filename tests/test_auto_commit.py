import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.agent import RunResult
from repopilot.git import capture_git, commit_git


with TemporaryDirectory() as directory:
    repo = Path(directory) / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / "tracked.py").write_text("value = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "baseline"], cwd=repo, check=True)

    before = capture_git(repo)
    assert before is not None and before.status == ""
    (repo / "tracked.py").write_text("value = 2\n")
    (repo / "new.py").write_text("print('new')\n")
    (repo / "ignored.txt").write_text("do not commit\n")
    commit_hash = commit_git(repo, before, "fix: update sample")
    assert commit_hash is not None and commit_hash != before.head
    assert capture_git(repo).status == ""
    RunResult("submitted", 2, [], commit_hash=commit_hash).save(Path(directory) / "run.json")
    assert json.loads((Path(directory) / "run.json").read_text())["commit_hash"] == commit_hash
    assert subprocess.run(["git", "log", "-1", "--format=%s"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip() == "fix: update sample"
    assert subprocess.run(["git", "show", "--format=", "--name-only", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.splitlines() == ["new.py", "tracked.py"]
    assert commit_git(repo, capture_git(repo), "fix: nothing") is None

    try:
        commit_git(repo, before, "fix: stale baseline")
    except ValueError as error:
        assert "HEAD changed" in str(error)
    else:
        raise AssertionError("Expected changed HEAD to block auto commit")

    (repo / "tracked.py").write_text("value = 3\n")
    try:
        commit_git(repo, capture_git(repo), "fix: dirty baseline")
    except ValueError as error:
        assert "clean Git repository" in str(error)
    else:
        raise AssertionError("Expected dirty baseline to block auto commit")

    print("自动提交、空改动跳过、脏仓库与 HEAD 变化检查通过！")
