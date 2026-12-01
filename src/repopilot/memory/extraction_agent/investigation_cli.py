"""Run the standalone read-only Memory Investigation Agent."""

import argparse
import json
import logging
import sys
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace


class DemoModel:
    """Deterministic CLI smoke test; never calls a provider or claims memories."""

    def __init__(self):
        self.round = 0
        self.event = None

    def query_json(self, messages, schema, **kwargs):
        self.round += 1
        if self.round == 1:
            decision = {"action": "list_events", "arguments": {"offset": 0, "limit": 2}}
        elif self.round == 2:
            items = json.loads(messages[-1]["content"])["result"].get("items", [])
            self.event = items[0] if items else None
            decision = {"action": "get_user_messages", "arguments": {"offset": 0, "limit": 3}}
        elif self.round == 3 and self.event:
            decision = {"action": "read_event", "arguments": {
                "event_id": self.event["event_id"], "part": "output" if self.event["output_count"] else "input",
                "output_index": 0, "start": 0, "length": 512, "value_pointer": ""}}
        else:
            decision = {"action": "report", "report": {"summary": "Deterministic read-only loop smoke test; no LLM investigation was performed.",
                         "potential_memories": [], "open_questions": ["Run with a configured LLM to investigate potential memories."]}}
        return SimpleNamespace(content=json.dumps({"decision": decision}), usage=None, finish_reason="stop")


@contextmanager
def _diagnostics_to_stderr():
    """Route dependency prints/logs without suppressing exceptions or log records.

    Some handlers bind stdout before main(), so redirect_stdout alone is not
    enough. Restore those streams on exit; keep this policy local to the CLI.
    """
    stdout, changed = sys.stdout, []
    loggers = [logging.getLogger(), *list(logging.Logger.manager.loggerDict.values())]
    try:
        for logger in loggers:
            if isinstance(logger, logging.Logger):
                for handler in logger.handlers:
                    if isinstance(handler, logging.StreamHandler) and handler.stream is stdout:
                        changed.append((handler, stdout))
                        handler.setStream(sys.stderr)
        with redirect_stdout(sys.stderr):
            yield
    finally:
        for handler, stream in reversed(changed):
            handler.setStream(stream)


def _investigate(args, parser):
    # Keep even --help independent of model imports, settings and credentials.
    from .investigator import InvestigationConfig, MemoryInvestigationAgent
    from .models import TaskBoundary
    from repopilot.memory.pipeline_config import load_memory_config, load_memory_context_window
    values = (args.session_id, args.start_line, args.end_line)
    task = args.task
    if any(value is not None for value in values):
        if any(value is None for value in values):
            parser.error("Legacy logs require --session-id, --start-line and --end-line together")
        task = TaskBoundary(args.session_id, task, args.start_line, args.end_line)
    overrides = {name: getattr(args, name) for name in InvestigationConfig.__dataclass_fields__
                 if name != "timeout_seconds" and getattr(args, name) is not None}
    if args.timeout is not None:
        overrides["timeout_seconds"] = args.timeout
    config = replace(load_memory_config().agent, **overrides)
    config = config.for_context_window(load_memory_context_window())
    model = DemoModel() if args.demo else None
    if not args.dry_run and not args.demo:
        from repopilot.cli import load_settings
        from repopilot.model import LitellmModel
        name, base, key, window, reasoning = load_settings(include_reasoning=True)
        config = config.for_context_window(window)
        model = LitellmModel(name, base, key, reasoning=reasoning)
    agent = MemoryInvestigationAgent(model, config)
    if args.dry_run:
        return {"status": "dry_run", "initial_view": agent.preview(args.session_jsonl, task,
                    trusted_user_event_ids=args.trusted_user_event_id)}
    result = agent.run(args.session_jsonl, task, trusted_user_event_ids=args.trusted_user_event_id)
    if args.demo:
        result["mode"] = "deterministic_demo"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_jsonl", type=Path)
    parser.add_argument("--task", required=True, help="Exact structured Task ID")
    parser.add_argument("--session-id")
    parser.add_argument("--start-line", type=int)
    parser.add_argument("--end-line", type=int)
    parser.add_argument("--trusted-user-event-id", action="append", default=[],
                        help="Explicit human attestation of an in-task original user message; history cannot be attested")
    # None means settings.memory.agent, then InvestigationConfig defaults.
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--max-tool-calls", type=int)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--max-context-tokens", type=int)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--max-tool-response-bytes", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--response-mode", choices=("json_schema", "json_object"))
    parser.add_argument("--max-request-retries", type=int, choices=(0, 1),
                        help="Transient HTTP 5xx retries in total; consume the existing round/token budgets")
    parser.add_argument("--max-decision-repairs", type=int, choices=(0, 1),
                        help="Fresh decisions after JSON/schema errors in total; consume existing budgets")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Prepare scope and user provenance; no model call")
    mode.add_argument("--demo", action="store_true", help="Run a deterministic tool loop with no LLM or credentials")
    args = parser.parse_args(argv)
    with _diagnostics_to_stderr():
        try:
            result = _investigate(args, parser)
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        except KeyboardInterrupt:
            result = {"status": "incomplete", "stop_reason": "interrupted"}
            payload = json.dumps(result)
        except Exception as error:
            # Preserve the existing safe setup failure, with its type on stderr;
            # never echo log bodies, credentials or raw provider exceptions.
            print(f"Memory investigation setup failed ({type(error).__name__}).", file=sys.stderr)
            result = {"status": "error", "stop_reason": "investigation_setup_failed"}
            payload = json.dumps(result)
    # Exactly one report write, after imports, provider calls and diagnostics.
    print(payload)
    return 0 if result["status"] in ("complete", "dry_run") else 2


if __name__ == "__main__":
    raise SystemExit(main())
