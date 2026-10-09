import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.agent import RunResult
from repopilot.git import GitChanges, capture_git


with TemporaryDirectory() as directory:
    repo = Path(directory)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    assert capture_git(repo) is None
    git("init", "-q")
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / "tracked.py").write_text("value = 1\n")
    (repo / "staged.py").write_text("ready = False\n")
    git("add", ".")
    assert "value = 1" in capture_git(repo).patch
    git("-c", "user.name=Tester", "-c", "user.email=test@example.com", "commit", "-qm", "baseline")
    before = capture_git(repo)
    assert before is not None and before.status == "" and before.patch == "" and before.head is not None

    (repo / "tracked.py").write_text("value = 2\n")
    (repo / "staged.py").write_text("ready = True\n")
    git("add", "staged.py")
    (repo / "new file.py").write_text("print('new')\n")
    (repo / "ignored.txt").write_text("secret\n")
    after = capture_git(repo)
    assert after is not None
    assert " M tracked.py" in after.status
    assert "M  staged.py" in after.status
    assert "new file.py" in after.status
    assert "value = 2" in after.patch
    assert "ready = True" in after.patch
    assert "print('new')" in after.patch
    assert "ignored.txt" not in after.status + after.patch
    subprocess.run(["git", "apply", "--reverse", "--check"], cwd=repo, input=after.patch, text=True, check=True)

    result = RunResult("submitted", 1, [], git_changes=GitChanges(before, after))
    result.save(repo / "run.json")
    saved = json.loads((repo / "run.json").read_text())["git_changes"]
    assert saved["before"] == {"status": "", "patch": "", "head": before.head}
    assert saved["after"]["status"] == after.status
    assert saved["after"]["patch"] == after.patch
    print(after.status, end="")
    print("Git 改动记录测试通过！")
