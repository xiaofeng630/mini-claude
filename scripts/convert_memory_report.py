#!/usr/bin/env python3
"""Offline Raw Memory preview from a scoped investigation report; never writes memory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repopilot.memory.extraction_agent.report_conversion_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
