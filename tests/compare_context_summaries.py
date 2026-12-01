"""Compare OpenAI-compatible models on one recorded RepoPilot compaction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from repopilot.context import SUMMARY_INSTRUCTION, ContextSettings, estimate_tokens, summary_source

HEADINGS = ("User goals", "Completed work", "Modified files", "Key errors",
            "Design decisions", "Unfinished tasks", "Next actions")
CSV_FIELDS = ("model", "run", "status", "sections_present", "missing_sections",
              "summary_chars", "summary_utf8_bytes", "input_tokens", "output_tokens",
              "total_tokens", "compression_ratio", "elapsed_seconds", "finish_reason",
              "error", "json_file", "markdown_file")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def prepare(log: Path, step: int, window: int, settings: ContextSettings,
            output_tokens: int) -> tuple[dict, list[dict]]:
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    matches = [(index, event) for index, event in enumerate(events)
               if event.get("type") == "compaction" and event.get("record", {}).get("step") == step]
    if len(matches) != 1:
        raise ValueError(f"Expected one compaction at step {step}; found {len(matches)}")
    index, event = matches[0]
    record = event["record"]
    older = record.get("archived_messages")
    if not isinstance(older, list) or not older:
        raise ValueError("Compaction record has no archived_messages")
    updates = [item for item in events[index + 1:] if item.get("type") == "context_update"]
    before = updates[0].get("before_messages") if updates else None
    verified = isinstance(before, list) and before[1:1 + len(older)] == older
    system = before[0] if verified else None
    if system is None:
        # The first system message is needed only to preserve the source function's input shape.
        system = {"role": "system", "content": ""}
    source = summary_source([system, *older], window, safety_margin=settings.margin(window))
    request = [{"role": "system", "content": SUMMARY_INSTRUCTION},
               {"role": "user", "content": source}]
    manifest = {
        "log": str(log.resolve()), "step": step, "compaction_event_id": event.get("id"),
        "archived_messages": len(older), "before_messages_verified": verified,
        "source_reconstruction": "source-code reconstruction; original summary request was not logged",
        "differences": [
            "The original serialized summary request was not stored; current context.py and supplied window/settings recreate it.",
            "The original max_tokens is not logged. This experiment uses the explicit shared output_tokens value.",
            "Provider-side defaults and tokenizer behavior can differ across models even with the same request fields.",
        ],
        "original_prompt_tokens": (record.get("response_usage") or {}).get("prompt_tokens"),
        "original_completion_tokens": (record.get("response_usage") or {}).get("completion_tokens"),
        "original_finish_reason": record.get("finish_reason"),
        "window": window, "safety_margin": settings.margin(window),
        "output_tokens": output_tokens, "estimated_request_tokens": estimate_tokens(request),
        "request_sha256": hashlib.sha256(json.dumps(request, ensure_ascii=False).encode()).hexdigest(),
        "request": request,
    }
    return manifest, request


def sections(content: str) -> list[str]:
    return [heading for heading in HEADINGS if re.search(
        rf"(?im)^[ \t]*(?:#{{1,6}}[ \t]*)?(?:\d+[.)][ \t]*)?{re.escape(heading)}[ \t]*[:：]?[ \t]*$",
        content.replace("**", ""))]


def plain(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if hasattr(value, "model_dump"):
        return plain(value.model_dump(mode="json", exclude_none=False))
    return str(value)


def save_private(path: Path, content: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content)


def call_model(model: dict, request: list[dict], output_tokens: int,
               temperature: float | None) -> dict:
    import litellm

    key = os.environ.get(model["api_key_env"])
    if not key:
        raise ValueError(f"Missing API key environment variable: {model['api_key_env']}")
    args = {"model": model["model"], "api_base": model["api_base"], "api_key": key,
            "messages": request, "max_tokens": output_tokens, "num_retries": 0}
    if temperature is not None:
        args["temperature"] = temperature
    response = litellm.completion(**args)
    return plain(response)


def safe_error(exc: Exception, models: list[dict]) -> str:
    message = f"{type(exc).__name__}: {exc}"
    for model in models:
        key = os.environ.get(model["api_key_env"])
        if key:
            message = message.replace(key, "[REDACTED_API_KEY]")
    return message


def result_row(model_name: str, run: int, response: dict | None, elapsed: float,
               error: str | None, json_file: Path, md_file: Path) -> tuple[dict, str]:
    choice = ((response or {}).get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    usage = (response or {}).get("usage") or {}
    present = sections(content)
    input_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
    row = {
        "model": model_name, "run": run, "status": "error" if error else "ok",
        "sections_present": len(present),
        "missing_sections": "; ".join(heading for heading in HEADINGS if heading not in present),
        "summary_chars": len(content), "summary_utf8_bytes": len(content.encode()),
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens"),
        "compression_ratio": round(output_tokens / input_tokens, 6)
        if isinstance(input_tokens, int) and input_tokens > 0 and isinstance(output_tokens, int) else None,
        "elapsed_seconds": round(elapsed, 3), "finish_reason": choice.get("finish_reason"),
        "error": error, "json_file": str(json_file), "markdown_file": str(md_file),
    }
    return row, content


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--step", type=int, default=24)
    parser.add_argument("--config", type=Path, help="JSON model configuration; required with --run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=48000)
    parser.add_argument("--output-tokens", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--temperature", type=float, help="Shared value; omit to mirror RepoPilot's provider default")
    parser.add_argument("--run", action="store_true", help="Make paid model calls; otherwise only reconstruct input")
    args = parser.parse_args()
    if args.window <= 0 or args.output_tokens <= 0 or args.repeats <= 0:
        parser.error("window, output-tokens, and repeats must be positive")
    config = read_json(args.config) if args.config else {}
    models = config.get("models", [])
    if args.run and not models:
        parser.error("--run requires --config with nonempty models")
    names = [item.get("name") for item in models]
    if len(names) != len(set(names)) or any(not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name) for name in names):
        parser.error("model names must be unique, nonempty, and filename-safe")
    if args.run:
        for item in models:
            if not all(isinstance(item.get(key), str) and item[key] for key in ("model", "api_base", "api_key_env")):
                parser.error("each model needs model, api_base, and api_key_env strings")
    settings = ContextSettings.from_dict(config.get("context", {}))
    manifest, request = prepare(args.log, args.step, args.window, settings, args.output_tokens)
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    save_private(args.output_dir / "input.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Reconstructed {manifest['archived_messages']} messages; estimated request tokens: {manifest['estimated_request_tokens']}; verified archive: {manifest['before_messages_verified']}")
    if not args.run:
        return 0
    rows = []
    for item in models:
        for run in range(1, args.repeats + 1):
            stem = f"{item['name']}-{run:02d}"
            json_file, md_file = args.output_dir / f"{stem}.json", args.output_dir / f"{stem}.md"
            started = time.perf_counter()
            response = None
            error = None
            try:
                response = call_model(item, request, args.output_tokens, args.temperature)
            except Exception as exc:
                error = safe_error(exc, models)
            elapsed = time.perf_counter() - started
            row, content = result_row(item["name"], run, response, elapsed, error, json_file, md_file)
            save_private(json_file, json.dumps({"metrics": row, "response": response, "error": error}, ensure_ascii=False, indent=2))
            save_private(md_file, f"# {item['name']} run {run}\n\n" +
                         (content if content else f"_No summary content. {error or 'Empty response'}_") + "\n")
            rows.append(row)
            print(f"{stem}: {row['status']}, {row['sections_present']}/7 sections, {elapsed:.2f}s")
    csv_fd = os.open(args.output_dir / "summary.csv", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(csv_fd, 0o600)
    with os.fdopen(csv_fd, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return 1 if any(row["status"] == "error" for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
