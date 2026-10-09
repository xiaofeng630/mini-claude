import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GitSnapshot:
    status: str
    patch: str
    head: str | None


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
    head = git("rev-parse", "--verify", "HEAD")
    has_head = head.returncode == 0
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
    return GitSnapshot(status.stdout, "".join(patches), head.stdout.strip() if has_head else None)


def git_root(repo: Path) -> Path | None:
    result = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=repo, capture_output=True, text=True)
    return Path(result.stdout.strip()).resolve() if result.returncode == 0 else None


def commit_git(repo: Path, before: GitSnapshot, message: str) -> str | None:
    if not message.strip():
        raise ValueError("Commit message cannot be empty")
    if before.head is None or before.status:
        raise ValueError("Auto commit requires a clean Git repository with an existing commit")
    if git_root(repo) != repo.resolve():
        raise ValueError("Auto commit requires the Git repository root")
    current = capture_git(repo)
    if current is None or current.head != before.head:
        raise ValueError("Git HEAD changed during the run; refusing to auto commit")
    if not current.status:
        return None
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", message], cwd=repo, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
