# RepoPilot

RepoPilot is a local coding agent for working on a repository issue. It asks a model for one shell command at a time, lets you approve or reject each command, feeds the output back to the model, and can independently verify the result. It records the run trajectory and Git diff; an optional automatic commit runs only after successful completion.

## Install

Python 3.10 or newer is required. In your Python environment:

```bash
python -m pip install -e .
```

## Local Web interface

```bash
repopilot-web
```

Open <http://127.0.0.1:8765>. Enter a local repository path, a task, model settings, and an API key. The web server listens on `127.0.0.1`; each proposed command waits for your approval in the browser. A run record is saved under `~/.repopilot/runs/`. The web interface does not intentionally add the API key to that record or browser storage. The first version handles one active run at a time and keeps the visible run history in memory while the server is running.

The optional verification command runs automatically when the agent tries to finish. Review it before starting the task. An optional commit message requires a clean Git repository with an existing commit. The Stop button stops the agent at the next interaction; a shell command already running may continue until it exits or reaches the environment timeout.

## CLI

```bash
repopilot --repo /path/to/project --step-limit 12 -t "Describe the issue"
```

Use `repopilot --help` for `--verify`, `--output`, `--commit`, and model options. The CLI still asks for approval in the terminal.

## Direct-run checks

```bash
python tests/test_agent.py
python tests/test_verification_recovery.py
python tests/test_web.py
```
