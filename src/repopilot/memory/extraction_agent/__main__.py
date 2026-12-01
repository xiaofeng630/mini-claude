"""Inspect one task's lightweight trajectory index without calling a model."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import TaskBoundary, TrajectoryIndexer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_jsonl", type=Path)
    parser.add_argument("--list-tasks", action="store_true", help="List structured task IDs and physical line ranges")
    parser.add_argument("--task", help="Exact structured task ID (never task text or Step)")
    parser.add_argument("--session-id", help="Required with caller-attested legacy line boundaries")
    parser.add_argument("--start-line", type=int, help="Inclusive physical line, one-based")
    parser.add_argument("--end-line", type=int, help="Inclusive physical line; caller must supply the reliable end")
    parser.add_argument("--examples", type=int, default=3, help="Number of small example tool events (0..20)")
    args = parser.parse_args(argv)
    indexer = TrajectoryIndexer()
    try:
        if not 0 <= args.examples <= 20:
            parser.error("--examples must be between 0 and 20")
        explicit = any(value is not None for value in (args.session_id, args.start_line, args.end_line))
        if args.list_tasks:
            if args.task or explicit:
                parser.error("--list-tasks cannot be combined with task selection")
            report = {"tasks": [asdict(item) for item in indexer.list_tasks(args.session_jsonl)]}
        else:
            if not args.task:
                parser.error("--task is required (use --list-tasks to discover structured IDs)")
            task = args.task
            if explicit:
                if any(value is None for value in (args.session_id, args.start_line, args.end_line)):
                    parser.error("Legacy boundaries require --session-id, --start-line and --end-line together")
                task = TaskBoundary(args.session_id, args.task, args.start_line, args.end_line)
            index = indexer.build(args.session_jsonl, task)
            report = {"source_path": index.source_path, "boundary": asdict(index.boundary),
                      "statistics": index.statistics(),
                      "examples": [asdict(event) for event in index.events[:args.examples]]}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as error:
        print(f"Cannot index trajectory: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
