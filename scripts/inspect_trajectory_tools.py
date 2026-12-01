#!/usr/bin/env python3
"""Exercise read-only trajectory tools without calling a model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repopilot.memory.extraction_agent.retrieval_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
