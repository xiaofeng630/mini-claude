"""Independent CLI for offline preparation, simulation, or an explicit live run."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from repopilot.context import ContextSettings

from .extract import Budget, original_tokens, run
from .final import finalize, revalidate
from .trajectory import prepare


class MockModel:
    """Emit empty rolling updates and replay supported final candidates offline."""

    def query_json(self, messages, schema, **options):
        from types import SimpleNamespace

        if "potential_memories" in schema["properties"]:
            state = json.loads(messages[1]["content"])
            candidates = [{**{key: value for key, value in item.items() if key != "evidence_status"}, "id": identifier}
                          for identifier, item in state["candidates"].items()
                          if item["evidence_status"] in {"verified", "user_stated"}]
            return SimpleNamespace(content=json.dumps({
                "summary": "Offline simulation of final report validation.",
                "potential_memories": candidates,
            }), finish_reason="stop")
        return SimpleNamespace(content=json.dumps({
            "summary": "Simulated sequential read.",
            "candidate_updates": [], "candidate_retractions": [], "thread_updates": [],
        }), finish_reason="stop")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="Session JSONL path")
    parser.add_argument("--task-id", required=True, help="Structured task ID")
    parser.add_argument("--mode", choices=("prepare", "revalidate", "mock", "live"), default="prepare")
    parser.add_argument("--from-result", type=Path, help="Reuse a completed rolling JSON result for the final stage")
    parser.add_argument("--context-tokens", type=int, help="Override the context window")
    parser.add_argument("--segment-tokens", type=int, help="Maximum estimated tokens of one segment message")
    parser.add_argument("--output-tokens", type=int, help="Override the response body reserve")
    parser.add_argument("--thinking-tokens", type=int, help="Context reserve for reasoning")
    parser.add_argument("--safety-margin", type=int, help="Override the context safety reserve")
    parser.add_argument("--response-mode", choices=("json_schema", "json_object"))
    parser.add_argument("--retries", type=int, help="Extra attempts per rolling segment")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--trusted-user-event-id", action="append", default=[], help="Attest a user event ID")
    args = parser.parse_args(argv)
    if args.mode == "revalidate" and args.from_result is None:
        parser.error("--mode revalidate requires --from-result")
    if args.mode == "prepare" and args.from_result is not None:
        parser.error("Use --mode revalidate, mock or live with --from-result")
    try:
        started = perf_counter()
        trajectory = prepare(args.session, args.task_id, trusted_user_event_ids=args.trusted_user_event_id)
        preparation_seconds = perf_counter() - started
        saved = None
        if args.from_result is not None:
            saved = json.loads(args.from_result.expanduser().read_text())
            if not isinstance(saved, dict):
                raise ValueError("Saved rolling result must be a JSON object")
        if args.mode == "prepare":
            result = {"mode": args.mode, "trajectory": trajectory.describe(),
                      "original_estimated_tokens": original_tokens(trajectory.events),
                      "preparation_seconds": preparation_seconds, "model_calls": 0}
            success = result["trajectory"]["source_complete"]
        elif args.mode == "revalidate":
            result = {**revalidate(trajectory, saved), "mode": args.mode}
            success = True
        else:
            context = ContextSettings()
            window, thinking = 32768, 0
            saved_budget = Budget(**saved["budget"]) if saved is not None else None
            if args.mode == "live":
                from typer import BadParameter

                from repopilot.cli import load_settings
                from repopilot.model import LitellmModel

                try:
                    name, base, key, window, context, reasoning = load_settings(
                        include_context=True, include_reasoning=True)
                except BadParameter as error:
                    parser.exit(2, f"rolling-memory: {error}\n")
                thinking = reasoning.reserved_tokens
                selected_thinking = (args.thinking_tokens if args.thinking_tokens is not None else
                                     saved_budget.thinking if saved_budget is not None else None)
                if reasoning.reasoning_effort not in (None, "none") and not thinking and selected_thinking is None:
                    parser.error("--thinking-tokens is required for reasoning_effort without a fixed thinking budget")
                if selected_thinking is not None and selected_thinking < thinking:
                    parser.error("--thinking-tokens must cover the configured thinking_budget")
                model = LitellmModel(name, base, key, reasoning=reasoning)
            else:
                model = MockModel()
            if saved_budget is None:
                window = window if args.context_tokens is None else args.context_tokens
                saved_budget = Budget(window, None, context.output_reserve(window), thinking, context.margin(window))
            overrides = {"context": args.context_tokens, "segment": args.segment_tokens, "output": args.output_tokens,
                         "thinking": args.thinking_tokens, "margin": args.safety_margin, "retries": args.retries,
                         "timeout": args.timeout, "response_mode": args.response_mode}
            budget = replace(saved_budget, **{key: value for key, value in overrides.items() if value is not None})
            if saved is None:
                result = run(trajectory, model, budget)
                result["statistics"]["end_to_end_seconds"] = perf_counter() - started
                success = result["status"] == "complete"
                if success:
                    final = finalize(trajectory, result, model, budget)
                    result["final"] = final
                    success = final["status"] == "complete"
                result["experiment_status"] = "complete" if success else "incomplete"
            else:
                final = finalize(trajectory, saved, model, budget)
                result = {"status": final["status"], "stop_reason": final["stop_reason"],
                          "task_id": args.task_id, "final": final}
                success = final["status"] == "complete"
            result.update(mode=args.mode, preparation_seconds=preparation_seconds)
    except (ValueError, OSError) as error:
        parser.exit(2, f"rolling-memory: {error}\n")
    except (AttributeError, KeyError, TypeError):
        parser.exit(2, "rolling-memory: invalid saved result or budget\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
