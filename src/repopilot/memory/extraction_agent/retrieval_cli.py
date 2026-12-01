"""Offline test entry point for task-bound trajectory retrieval, without an LLM."""

import argparse
import sys
from pathlib import Path

from .models import TaskBoundary
from .retrieval import SEARCH_FIELDS, TrajectoryTools, encode_response


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_jsonl", type=Path)
    parser.add_argument("--task", required=True, help="Exact structured task ID, or caller-attested legacy ID")
    parser.add_argument("--session-id")
    parser.add_argument("--start-line", type=int)
    parser.add_argument("--end-line", type=int)
    actions = parser.add_subparsers(dest="action", required=True)
    browse = actions.add_parser("list", help="Browse lightweight tool events")
    users = actions.add_parser("users", help="Page original role=user message previews")
    for command in (browse, users):
        command.add_argument("--offset", type=int, default=0)
        command.add_argument("--limit", type=int, default=10)
    search = actions.add_parser("search", help="Search bounded literal snippets")
    search.add_argument("query")
    search.add_argument("--field", action="append", choices=SEARCH_FIELDS)
    search.add_argument("--cursor")
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--ignore-case", action="store_true")
    read = actions.add_parser("read", help="Read a bounded character range with a UTF-8 byte cap")
    read.add_argument("event_id")
    read.add_argument("--part", choices=("input", "output", "user", "error"), default="input")
    read.add_argument("--output-index", type=int, default=0)
    read.add_argument("--start", type=int, default=0)
    read.add_argument("--length", type=int, default=2048)
    read.add_argument("--value-pointer", default="", help="JSON pointer into decoded arguments/content, e.g. /command")
    args = parser.parse_args(argv)
    try:
        task = args.task
        values = (args.session_id, args.start_line, args.end_line)
        if any(value is not None for value in values):
            if any(value is None for value in values):
                parser.error("Legacy boundaries require --session-id, --start-line and --end-line together")
            task = TaskBoundary(args.session_id, args.task, args.start_line, args.end_line)
        tools = TrajectoryTools(args.session_jsonl, task)
        if args.action == "list":
            result = tools.list_events(offset=args.offset, limit=args.limit)
        elif args.action == "users":
            result = tools.get_user_messages(offset=args.offset, limit=args.limit)
        elif args.action == "search":
            result = tools.search_events(args.query, fields=args.field, cursor=args.cursor,
                                         limit=args.limit, case_sensitive=not args.ignore_case)
        else:
            result = tools.read_event(args.event_id, part=args.part, output_index=args.output_index,
                                      start=args.start, length=args.length, value_pointer=args.value_pointer)
        print(encode_response(result))
        return 0
    except (OSError, ValueError):
        # Bad evidence/provider-independent input must never echo a long log body.
        print("Cannot retrieve trajectory; check task boundary, event ID, evidence, cursor and limits.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
