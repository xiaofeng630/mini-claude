from getpass import getpass
from pathlib import Path

import typer

from repopilot.agent import Agent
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
) -> None:
    api_key = getpass("Model API key: ")
    if not api_key:
        raise typer.BadParameter("API key cannot be empty")
    typer.echo(f"Project directory: {repo}")
    result = Agent(LitellmModel(model, api_base, api_key), LocalEnvironment(repo), step_limit).run(task)
    typer.echo(f"Status: {result.status}; steps: {result.steps}")
    if result.summary:
        typer.echo(f"Summary:\n{result.summary}")
    if output is not None:
        result.save(output)
        typer.echo(f"Saved run: {output}")


if __name__ == "__main__":
    app()
