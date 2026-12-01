"""Manually probe reasoning controls through the configured OpenAI-compatible API."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import httpx
import litellm
from openai import OpenAI

from repopilot.cli import load_settings
from repopilot.model_debug import _redacted


MAX_TOKENS = 8192
TIMEOUT = 300
UNAVAILABLE = "unavailable"
GROUPS = {
    "baseline": {},
    "effort_low": {"reasoning_effort": "low"},
    "effort_medium": {"reasoning_effort": "medium"},
    "effort_high": {"reasoning_effort": "high"},
    "budget_1024": {"thinking_budget": 1024},
    "budget_2048": {"thinking_budget": 2048},
    "budget_4096": {"thinking_budget": 4096},
    "combined_low": {"reasoning_effort": "low", "thinking_budget": 2048},
    "combined_medium": {"reasoning_effort": "medium", "thinking_budget": 4096},
}
PROMPT = """Analyze this binary search for the smallest feasible per-day capacity.
An item cannot be split. Items must be assigned in order to at most d days.
Inputs are a nonempty list of positive integers and an integer d >= 1.

def capacity(items, d):
    lo, hi = min(items), sum(items)
    while lo < hi:
        mid = (lo + hi) // 2
        days, used = 1, 0
        for item in items:
            if used + item >= mid:
                days += 1
                used = 0
            used += item
        if days < d:
            hi = mid
        else:
            lo = mid + 1
    return lo

Identify every independent correctness defect. Give a minimal counterexample
for each after fixing the other defects, and trace the relevant iterations.
Then give corrected code, prove the greedy check minimizes the number of days,
prove binary search terminates at the first feasible capacity, and analyze time
and space complexity. Cover d=1, d>=len(items), and repeated weights."""


def reported_count(*values):
    return next((value for value in values if type(value) is int and value >= 0), UNAVAILABLE)


def as_object(value):
    return value if isinstance(value, dict) else {}


def response_metrics(body):
    body = as_object(body)
    usage = as_object(body.get("usage"))
    details = as_object(usage.get("completion_tokens_details"))
    choices = body.get("choices")
    choice = as_object(choices[0]) if isinstance(choices, list) and choices else {}
    message = as_object(choice.get("message"))
    reasoning = message.get("reasoning_content", message.get("reasoning"))
    content = message.get("content")
    return {
        "finish_reason": choice.get("finish_reason") or UNAVAILABLE,
        "input_tokens": reported_count(usage.get("prompt_tokens")),
        "output_tokens": reported_count(usage.get("completion_tokens")),
        "reasoning_tokens": reported_count(details.get("reasoning_tokens"), usage.get("reasoning_tokens")),
        # The gateway's completion total does not establish how it accounts for
        # reasoning. Only use an explicit text count.
        "text_tokens": reported_count(details.get("text_tokens"), usage.get("text_tokens")),
        "reasoning_content_chars": len(reasoning) if isinstance(reasoning, str) else 0,
        "content_chars": len(content) if isinstance(content, str) else 0,
    }


def check_passthrough(requests, controls):
    if not requests:
        return {"status": "not_observed", "differences": []}
    expected = {"max_tokens": MAX_TOKENS, **controls}
    differences = []
    for name in ("max_tokens", "reasoning_effort", "thinking_budget"):
        for body in requests:
            if name not in expected:
                matches = name not in body
            else:
                actual = body.get(name)
                matches = type(actual) is type(expected[name]) and actual == expected[name]
            if not matches:
                differences.append(name)
                break
    return {"status": "mismatch" if differences else "verified", "differences": differences}


def run_experiments(model, api_base, api_key, groups, repeat, *, transport=None):
    if not model.startswith("openai/"):
        raise ValueError("The HTTP capture requires the configured model to use the openai/ route.")
    wire_requests = []
    wire_responses = []

    def capture_request(request):
        # Do not collect headers. The body is the payload after LiteLLM and SDK mapping.
        wire_requests.append(json.loads(request.content))

    def capture_response(response):
        response.read()
        try:
            body = response.json()
        except ValueError:
            body = response.text
        wire_responses.append({"status_code": response.status_code, "body": body})

    results = []
    with httpx.Client(
        transport=transport,
        timeout=TIMEOUT,
        event_hooks={"request": [capture_request], "response": [capture_response]},
    ) as http_client:
        client = OpenAI(base_url=api_base, api_key=api_key, max_retries=0, http_client=http_client)
        for group in groups:
            controls = GROUPS[group]
            request = {
                "model": model,
                "api_base": api_base,
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": MAX_TOKENS,
                "timeout": TIMEOUT,
                "num_retries": 0,
                "drop_params": False,
                "stream": False,
            }
            if "reasoning_effort" in controls:
                request["reasoning_effort"] = controls["reasoning_effort"]
            if "thinking_budget" in controls:
                request["extra_body"] = {"thinking_budget": controls["thinking_budget"]}
            for attempt in range(1, repeat + 1):
                wire_requests.clear()
                wire_responses.clear()
                error = None
                progress = f"[{group} {attempt}/{repeat}]"
                print(f"{progress} Sending request (HTTP timeout {TIMEOUT}s)",
                      file=sys.stderr, flush=True)
                started = perf_counter()
                try:
                    litellm.completion(**request, api_key=api_key, client=client)
                except Exception as exc:
                    error = {"type": type(exc).__name__, "message": str(exc)}
                elapsed = perf_counter() - started
                response = wire_responses[-1] if wire_responses else None
                result = _redacted({
                    "group": group,
                    "attempt": attempt,
                    "request": request,
                    "wire_requests": wire_requests,
                    "responses": wire_responses,
                    "passthrough": check_passthrough(wire_requests, controls),
                    "success": error is None and response is not None and 200 <= response["status_code"] < 300,
                    **response_metrics(response["body"] if response else None),
                    "elapsed_seconds": elapsed,
                    "error": error,
                }, [api_key])
                results.append(result)
                status = f'HTTP {response["status_code"]}' if response else "no HTTP response"
                if error:
                    status += f', {result["error"]["type"]}'
                print(f'{progress} {status} in {elapsed:.2f}s, HTTP params {result["passthrough"]["status"]}',
                      file=sys.stderr, flush=True)
    return results


def print_comparison(results):
    columns = {
        "group": "Group", "attempt": "Run", "effort": "Effort", "budget": "Budget",
        "success": "OK", "passthrough": "HTTP params", "finish_reason": "Finish",
        "input_tokens": "Input tok", "output_tokens": "Output tok", "reasoning_tokens": "Reason tok",
        "text_tokens": "Text tok", "reasoning_content_chars": "Reason chars", "content_chars": "Text chars",
        "elapsed_seconds": "Seconds", "error": "API error",
    }
    rows = [list(columns.values())]
    for result in results:
        row = {
            **result,
            "effort": result["request"].get("reasoning_effort", "-"),
            "budget": result["request"].get("extra_body", {}).get("thinking_budget", "-"),
            "passthrough": result["passthrough"]["status"],
            "elapsed_seconds": f'{result["elapsed_seconds"]:.2f}',
            "error": result["error"]["type"] if result["error"] else "-",
        }
        rows.append([str(row[key]) for key in columns])
    widths = [max(map(len, column)) for column in zip(*rows)]
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("all", *GROUPS), default="all",
                        help="experiment group (default: all)")
    parser.add_argument("--repeat", type=int, default=1, help="requests per group (default: 1)")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")

    model, api_base, api_key, _ = load_settings()
    groups = GROUPS if args.group == "all" else (args.group,)
    # Keep SDK diagnostics out of terminal output. Errors are recorded after redaction.
    litellm.suppress_debug_info = True
    results = run_experiments(model, api_base, api_key, groups, args.repeat)
    logs = Path(__file__).resolve().parents[1] / "logs"
    logs.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=logs, prefix="reasoning-budget-", suffix=".json", delete=False,
    ) as output:
        json.dump({"results": results}, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print_comparison(results)
    print(f"Full results saved to {output.name}")
    return int(any(not row["success"] or row["passthrough"]["status"] != "verified" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
