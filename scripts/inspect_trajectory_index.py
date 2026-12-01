#!/usr/bin/env python3
"""Standalone wrapper for the offline extraction-agent trajectory inspector."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repopilot.memory.extraction_agent.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
