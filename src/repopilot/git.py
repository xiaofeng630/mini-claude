import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GitSnapshot:
    status: str
    patch: str


@dataclass(frozen=True)
class GitChanges:
    before: GitSnapshot | None
    after: GitSnapshot


def capture_git(repo: Path) -> GitSnapshot | None:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)

    if git("rev-parse", "--is-inside-work-tree").returncode != 0:
        return None

    status = git("status", "--short", "--untracked-files=all")
    has_head = git("rev-parse", "--verify", "HEAD").returncode == 0
    tracked = git("diff", "HEAD", "--binary", "--") if has_head else git("ls-files", "-z")
    untracked = git("ls-files", "--others", "--exclude-standard", "-z")
    for result in (status, tracked, untracked):
        result.check_returncode()

    patches = [tracked.stdout] if has_head else []
    files = untracked.stdout if has_head else tracked.stdout + untracked.stdout
    for file in filter(None, files.split("\0")):
        patch = git("diff", "--no-index", "--binary", "--", "/dev/null", file)
        if patch.returncode not in (0, 1):
            patch.check_returncode()
        patches.append(patch.stdout)
    return GitSnapshot(status.stdout, "".join(patches))
