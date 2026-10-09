from getpass import getpass
from pathlib import Path
from uuid import uuid4

import typer

from repopilot.agent import Agent, RunResult
from repopilot.environment import LocalEnvironment
from repopilot.git import GitChanges, capture_git, commit_git, git_root
from repopilot.model import LitellmModel


app = typer.Typer(add_completion=False)


@app.command()
def main(
    task: str | None = typer.Option(None, "--task", "-t", help="Issue or change request"),
    repo: Path = typer.Option(..., "--repo", exists=True, file_okay=False, resolve_path=True),
    model: str = typer.Option("openai/kimi-k2.6", "--model"),
    api_base: str = typer.Option("https://api.moonshot.cn/v1", "--api-base"),
    step_limit: int = typer.Option(8, "--step-limit", min=1, help="Steps allowed in this invocation"),
    output: Path | None = typer.Option(None, "--output", help="Save run checkpoints outside the project directory"),
    resume: Path | None = typer.Option(None, "--resume", exists=True, dir_okay=False,
                                       help="Continue a failed or step-limited run record"),
    verify: str | None = typer.Option(None, "--verify", help="Check completion and return failures to the agent"),
    commit: str | None = typer.Option(None, "--commit", help="Commit successful changes with this message"),
) -> None:
    if resume is not None:
        try:
            _, saved_task, saved_verify = RunResult.load_for_resume(resume, repo)
        except (ValueError, KeyError, TypeError) as error:
            raise typer.BadParameter(str(error), param_hint="--resume") from error
        if task is not None and task != saved_task:
            raise typer.BadParameter("Task differs from the saved run", param_hint="--task")
        if verify is not None and verify != saved_verify:
            raise typer.BadParameter("Verification command differs from the saved run", param_hint="--verify")
        task, verify = saved_task, saved_verify
        output = output or resume.with_name(f"{resume.stem}-resumed-{uuid4().hex[:8]}.json")
    elif not task:
        raise typer.BadParameter("Provide --task or --resume", param_hint="--task")
    if output is not None and output.resolve().is_relative_to(repo):
        raise typer.BadParameter("Save --output outside --repo to keep run records separate from project changes")
    git_before = capture_git(repo)
    if commit is not None:
        if not commit.strip():
            raise typer.BadParameter("Commit message cannot be empty")
        if git_before is None or git_before.head is None or git_before.status:
            raise typer.BadParameter("--commit requires a clean Git repository with an existing commit")
        if git_root(repo) != repo:
            raise typer.BadParameter("--commit requires --repo to be the Git repository root")
    api_key = getpass("Model API key: ")
    if not api_key:
        raise typer.BadParameter("API key cannot be empty")
    typer.echo(f"Project directory: {repo}")
    environment = LocalEnvironment(repo)
    result = Agent(LitellmModel(model, api_base, api_key), environment, step_limit).run(task, verify, output, resume)
    typer.echo(f"Status: {result.status}; steps: {result.steps}")
    if result.summary:
        typer.echo(f"Summary:\n{result.summary}")
    if result.verification is not None:
        returncode = result.verification.observation.returncode
        typer.echo(f"Verification: {'passed' if returncode == 0 else 'failed'} (returncode: {returncode})")
    git_after = capture_git(repo)
    if git_after is not None:
        result.git_changes = GitChanges(git_before, git_after)
        label = "before commit" if commit is not None else "after run"
        typer.echo(f"Git status {label}:\n{git_after.status.rstrip() or '(clean)'}")
    success = result.status == "submitted" and (
        result.verification is None or result.verification.observation.returncode == 0
    )
    try:
        if commit is not None and success:
            result.commit_hash = commit_git(repo, git_before, commit)
            typer.echo(f"Commit: {result.commit_hash or '(no changes to commit)'}")
            if result.commit_hash is not None:
                typer.echo(f"Git status after commit:\n{capture_git(repo).status.rstrip() or '(clean)'}")
        elif commit is not None:
            typer.echo("Commit skipped: task did not finish successfully")
    finally:
        if output is not None:
            result.save(output)
            typer.echo(f"Saved run: {output}")
    if not success:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
