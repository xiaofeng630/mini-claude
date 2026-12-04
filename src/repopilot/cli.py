import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import litellm
import typer
from prompt_toolkit import PromptSession

from repopilot.agent import Agent, RunResult
from repopilot.context import ContextSettings
from repopilot.environment import LocalEnvironment
from repopilot.mcp import MCPManager
from repopilot.model import LitellmModel, ReasoningSettings
from repopilot.sandbox import sandbox_executable
from repopilot.storage import migrate_legacy_runs, new_session_path, settings_path
from repopilot.tools import create_default_executor


app = typer.Typer(add_completion=False)


def load_settings(home: Path | None = None, *, include_context: bool = False,
                  include_reasoning: bool = False, include_sandbox: bool = False) -> tuple:
    """只读加载共享模型配置，校验 API 地址、上下文窗口和压缩设置。

    Args:
        home: 可选用户目录，省略时使用当前用户目录。
        include_context: 为 True 时在返回值末尾附加 ContextSettings。
        include_reasoning: 为 True 时附加 ReasoningSettings，位于可选的 ContextSettings 之后。
        include_sandbox: 为 True 时在返回值末尾附加内置沙箱开关。

    Returns:
        (model, api_base, api_key, max_context_tokens)，按需附加其他配置。

    Raises:
        typer.BadParameter: 文件缺失、不安全、不可读，或配置字段不合法。
    """
    path = settings_path(home)
    if path.parent.is_symlink():
        raise typer.BadParameter(f"{path.parent} must not be a symbolic link")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise typer.BadParameter(f"{path} must be a regular file")
    if not path.exists():
        raise typer.BadParameter(f"Create {path} with model, api_base, api_key, and max_context_tokens")
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise typer.BadParameter(f"Cannot read {path}: {error}") from error
    if not isinstance(data, dict):
        raise typer.BadParameter(f"{path} must contain a JSON object")
    values = [data.get(name) for name in ("model", "api_base", "api_key")]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise typer.BadParameter(f"{path} must contain nonempty model, api_base, and api_key strings")
    model, api_base, api_key = (value.strip() for value in values)
    parsed = urlparse(api_base)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc or parsed.username or parsed.password:
        raise typer.BadParameter("api_base must be an HTTP(S) URL without embedded credentials")
    max_context_tokens = data.get("max_context_tokens")
    if type(max_context_tokens) is not int or max_context_tokens <= 0:
        raise typer.BadParameter("max_context_tokens must be a positive integer in settings.json")
    sandbox_enabled = data.get("sandbox_enabled", True)
    if type(sandbox_enabled) is not bool:
        raise typer.BadParameter("sandbox_enabled must be a JSON boolean in settings.json")
    try:
        context = ContextSettings.from_dict(data.get("context", {}))
        reasoning = ReasoningSettings.from_dict(data.get("reasoning", {}))
        reasoning.validate_model(model)
        context.input_limit(max_context_tokens, thinking_budget=reasoning.reserved_tokens)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    values = (model, api_base, api_key, max_context_tokens)
    if include_context:
        values += (context,)
    if include_reasoning:
        values += (reasoning,)
    if include_sandbox:
        values += (sandbox_enabled,)
    return values


def prompt_task() -> str | None:
    """等待非空任务；退出命令、EOF 和提示阶段中断均结束会话。"""
    # 交互终端使用应用层编辑和括号粘贴，避免规范行输入截断长任务。
    # 重定向输入仍逐行读取，保留管道和 CliRunner 的会话行为。
    session = PromptSession() if sys.stdin.isatty() and sys.stdout.isatty() else None
    while True:
        try:
            task = (session.prompt("Task: ") if session is not None else typer.prompt("Task")).strip()
        except (typer.Abort, EOFError, KeyboardInterrupt):
            return None
        if task.lower() in {"/exit", "/quit", "exit", "quit"}:
            return None
        if task:
            return task
        typer.echo("Task cannot be empty")


def _print_token_usage(result: RunResult) -> None:
    """展示会话累计 Usage，区分未计费的预算失败和已调用但未报告 Usage 的请求。"""
    total_calls = (len(result.model_calls) + len(result.compactions)
                   + sum(item.get("model_called", True) for item in result.compaction_failures))
    reported = (sum(call.usage is not None for call in result.model_calls)
                + sum(item.usage is not None for item in result.compactions)
                + sum(item.get("usage") is not None for item in result.compaction_failures))
    if reported:
        totals = result.token_totals
        def display(name: str) -> str:
            value = totals[name]
            return f"{value:,}" if value is not None else "unavailable"
        typer.echo(
            f"Session tokens ({reported}/{total_calls} model calls reported): "
            f"input {display('prompt_tokens')}, output {display('completion_tokens')}, "
            f"total {display('total_tokens')}, cache read {display('cache_read_tokens')}, "
            f"cache write {display('cache_write_tokens')}"
        )
    elif result.model_calls:
        typer.echo("Token usage: unavailable (model API did not report it)")


@app.command()
def main() -> None:
    # Typer 会把函数 Docstring 展示在 --help 中，此处用注释保持现有帮助文本。
    repo = Path.cwd().resolve()
    model, api_base, api_key, max_context_tokens, context, reasoning, sandbox_enabled = load_settings(
        include_context=True, include_reasoning=True, include_sandbox=True)
    if sandbox_enabled:
        try:
            sandbox_executable()
        except RuntimeError as error:
            raise typer.BadParameter(str(error)) from error
    else:
        typer.echo("WARNING: RepoPilot's built-in filesystem sandbox is disabled. "
                   "Shell commands run with RepoPilot's filesystem permissions. "
                   "Use this mode only in an isolated environment.", err=True)
    task = prompt_task()
    if task is None:
        return
    moved = migrate_legacy_runs()
    output = new_session_path(repo)
    typer.echo(f"Project directory: {repo}")
    typer.echo(f"Model context limit: {max_context_tokens:,} tokens")
    if moved:
        typer.echo(f"Organized {moved} older run record(s) by project")
    typer.echo(f"Run record: {output}")
    environment = LocalEnvironment(repo, sandbox_enabled=sandbox_enabled)

    def approve_access(path: Path, access: str, command: str) -> bool:
        try:
            return typer.confirm(f"Allow this command {access} access to {path}?", default=False)
        except typer.Abort as error:
            raise KeyboardInterrupt from error

    with MCPManager(repo, secrets=(api_key,)) as mcp:
        reasoning_options = {"reasoning": reasoning} if reasoning != ReasoningSettings() else {}
        llm = LitellmModel(model, api_base, api_key, **reasoning_options)
        executor = create_default_executor()
        if mcp.connections:
            mcp.register_tools(llm.registry, executor)
        agent = Agent(llm, environment, executor=executor,
                      approve_access=approve_access, max_context_tokens=max_context_tokens,
                      context_settings=context)
        completed_steps = 0
        while task is not None:
            try:
                result = agent.run(task, output=output)
            except litellm.BadRequestError as error:
                response = getattr(error, "response", None)
                detail = response.text.strip() if response is not None else ""
                detail = (detail or str(error)).replace(api_key, "[redacted]")
                typer.echo(f"Model request rejected (HTTP 400): {detail[:1000]}", err=True)
                typer.echo(f"Model: {model}; API base: {api_base}", err=True)
                typer.echo("Check that this model is available for your API key and that the API base matches its platform.", err=True)
                raise typer.Exit(code=1) from None
            typer.echo(f"Status: {result.status}; steps: {result.steps - completed_steps}")
            completed_steps = result.steps
            _print_token_usage(result)
            if result.summary:
                typer.echo(f"Summary:\n{result.summary}")
            result.save(output)
            if result.status not in {"submitted", "interrupted"}:
                raise typer.Exit(code=1)
            task = prompt_task()


if __name__ == "__main__":
    app()
