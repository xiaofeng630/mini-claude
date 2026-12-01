"""Preview investigation-report conversion without model calls or memory writes."""

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_jsonl", type=Path)
    parser.add_argument("--report", required=True, type=Path, help="Full JSON result from inspect_memory_agent.py")
    parser.add_argument("--task", required=True)
    parser.add_argument("--session-id")
    parser.add_argument("--start-line", type=int)
    parser.add_argument("--end-line", type=int)
    parser.add_argument("--trusted-user-event-id", action="append", default=[])
    parser.add_argument("--max-evidence-nodes", type=int, default=100000)
    args = parser.parse_args(argv)
    try:
        from repopilot.memory.extractor import _strict_json

        from .models import TaskBoundary
        from .report_conversion import InvestigationReportConverter, ReportConversionError

        # Bound external report input, reject duplicate JSON keys/NaN, and never
        # echo parse errors or arbitrary provider diagnostics from that file.
        with args.report.open("rb") as stream:
            raw = stream.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ReportConversionError("report_file_too_large")
        investigation = _strict_json(raw.decode("utf-8"))
        task = args.task
        legacy = (args.session_id, args.start_line, args.end_line)
        if any(value is not None for value in legacy):
            if any(value is None for value in legacy):
                parser.error("Legacy logs require --session-id, --start-line and --end-line together")
            task = TaskBoundary(args.session_id, task, args.start_line, args.end_line)
        result = InvestigationReportConverter(max_evidence_nodes=args.max_evidence_nodes).convert(
            investigation, args.session_jsonl, task, trusted_user_event_ids=args.trusted_user_event_id)
        print(json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False, indent=2))
        return 0 if result.status in ("converted", "empty", "partial") else 2
    except KeyboardInterrupt:
        print(json.dumps({"status": "incomplete", "reason": "interrupted"}))
        return 2
    except Exception as error:
        from .report_conversion import ReportConversionError

        code = str(error) if isinstance(error, ReportConversionError) else "report_conversion_failed"
        print(json.dumps({"status": "error", "reason": code}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
