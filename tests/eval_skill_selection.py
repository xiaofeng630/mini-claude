"""Opt-in live first-decision probe; never collected by pytest or executes tools.

Uses the configured LiteLLM model and an isolated fixture containing only the
repository's example skill. It measures selection, not completion of the tasks.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from repopilot.agent import Agent
from repopilot.cli import load_settings
from repopilot.model import LitellmModel


CASES = (
    ("A", "帮我审查代码中的 Bug 和安全问题。", "code-review"),
    ("B", "帮我列出当前目录的文件。", None),
    ("C", "帮我分析一下项目的代码质量。", "code-review"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the observed decisions as JSON")
    arguments = parser.parse_args()
    model_name, api_base, api_key, _window = load_settings()
    report = {"model": model_name, "mock": False, "trials_per_task": 1,
              "measurement": "first model reply only; no tools executed", "results": []}
    source = Path(__file__).resolve().parents[1] / ".repopilot/skills/code-review/SKILL.md"
    with TemporaryDirectory(prefix="repopilot-skill-probe-") as directory:
        root = Path(directory).resolve()
        home, project = root / "home", root / "project"
        home.mkdir()
        target = project / ".repopilot/skills/code-review/SKILL.md"
        target.parent.mkdir(parents=True)
        target.write_bytes(source.read_bytes())
        (project / "README.md").write_text("# Review fixture\nA small Python project.\n")
        (project / "app.py").write_text("def divide(a, b):\n    return a / b\n")
        model = LitellmModel(model_name, api_base, api_key, max_output_tokens=512)
        # Scope the home override to discovery, without modifying user files or
        # changing the provider's environment during its real network request.
        with patch.object(Path, "home", return_value=home):
            agent = Agent(model, SimpleNamespace(cwd=project))
        for identifier, task, expected_skill in CASES:
            row = {"case": identifier, "task": task, "expected_skill": expected_skill}
            # Same initial system/user messages as Agent.run; query once directly
            # so a proposed bash command can never reach ToolExecutor.
            messages = [{"role": "system", "content": agent._system_prompt()},
                        {"role": "user", "content": f"Project directory: {project}\nTask: {task}"}]
            print(f"Requesting live first decision for case {identifier}...", flush=True)
            try:
                reply = model.query(messages)
            except Exception as error:
                # Do not include provider messages, URLs, or credentials in the
                # saved report. An error is unknown, not a selection failure.
                row.update(error_type=type(error).__name__, load_skill_requested=None)
            else:
                name = getattr(reply, "name", None)
                skill = reply.arguments.get("name") if name == "load_skill" else None
                row.update(first_tool=name, requested_skill=skill, load_skill_requested=name == "load_skill",
                           matches_expectation=(skill == expected_skill if expected_skill is not None else name != "load_skill"))
            report["results"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(serialized, encoding="utf-8")
    print(serialized)
    return int(any("error_type" in row for row in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
