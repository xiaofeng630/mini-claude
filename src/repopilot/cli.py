from getpass import getpass
from pathlib import Path

import typer

from repopilot.agent import Agent, Verification
from repopilot.environment import LocalEnvironment
from repopilot.model import LitellmModel


app = typer.Typer(add_completion=False)


@app.command()
def main(
    task: str = typer.Option(..., "--task", "-t", help="Issue or change request"),
    repo: Path = typer.Option(..., "--repo", exists=True, file_okay=False, resolve_path=True),
    model: str = typer.Option("openai/kimi-k2.6", "--model"),
    api_base: str = typer.Option("https://api.moonshot.cn/v1", "--api-base"),
    step_limit: int = typer.Option(8, "--step-limit", min=1),
    output: Path | None = typer.Option(None, "--output", help="Save the run as JSON"),
    verify: str | None = typer.Option(None, "--verify", help="Run this command after the agent finishes"),
) -> None:
    api_key = getpass("Model API key: ")
    if not api_key:
        raise typer.BadParameter("API key cannot be empty")
    typer.echo(f"Project directory: {repo}")
    environment = LocalEnvironment(repo)
    result = Agent(LitellmModel(model, api_base, api_key), environment, step_limit).run(task)
    typer.echo(f"Status: {result.status}; steps: {result.steps}")
    if result.summary:
        typer.echo(f"Summary:\n{result.summary}")
    if verify is not None:
        typer.echo(f"Verification command: {verify}")
        result.verification = Verification(verify, environment.execute(verify))
        returncode = result.verification.observation.returncode
        typer.echo(f"Verification: {'passed' if returncode == 0 else 'failed'} (returncode: {returncode})")
    if output is not None:
        result.save(output)
        typer.echo(f"Saved run: {output}")
    if result.verification is not None and result.verification.observation.returncode != 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
