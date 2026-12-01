#!/usr/bin/env python3
"""Standalone read-only Memory Agent investigation and offline smoke test."""

import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Keep dependency import-time notices out of a redirected JSON report too.
with redirect_stdout(sys.stderr):
    from repopilot.memory.extraction_agent.investigation_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
