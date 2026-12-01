#!/usr/bin/env python3
"""Inspect five simulated cases with a real LLM (one request per case, unless --dry-run)."""

import argparse
import contextlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repopilot.cli import load_settings
from repopilot.context import estimate_tokens
from repopilot.memory.consolidation_prompt import CONSOLIDATION_API_SCHEMA
from repopilot.memory.consolidator import (
    ConsolidationConfig, ConsolidationError, LongTermMemory, MemoryConsolidator, MemorySource,
)
from repopilot.memory.extractor import ExtractionResult, MemoryCandidate
from repopilot.memory.raw_store import RawMemoryRecord, _identity
from repopilot.model import LitellmModel


AS_OF = datetime(2026, 10, 27, 12, tzinfo=timezone.utc)
SCENARIO_NAMES = ("ADD", "MERGE", "UPDATE", "INVALIDATE", "SKIP")


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    records: list[RawMemoryRecord]
    memories: list[LongTermMemory]
    evidence_events: list[dict]


def build_scenarios() -> dict[str, Scenario]:
    """Fresh, entirely fictional inputs; no logs/stores are read or written.

    All evidence is simulated direct user instruction, honestly labeled
    user_stated, not a fabricated successful tool verification.
    """
    cases = (
        ("ADD", "新增与已有 CLI 语言约定无关的长期测试约定。",
         "该项目所有 CLI 错误提示均使用中文。",
         "该项目的自动化测试一律使用本地假服务模拟第三方支付网关，任何测试均不得连接真实支付接口。"),
        ("MERGE", "给同一数据库迁移约定补充兼容的备份要求，保留人工审批要求。",
         "该项目数据库迁移必须在人工审批通过后手动执行。",
         "该项目每次数据库迁移执行前还必须完成数据库备份。这是长期约定，原来的人工审批和手动执行要求继续适用。"),
        ("UPDATE", "新的长期 CLI 语言决策明确取代旧规则。",
         "该项目所有 CLI 错误提示均使用英文。",
         "维护者决定：从当前版本起，该项目所有后续任务的 CLI 错误提示统一使用中文，明确替代原先使用英文的规定。"),
        ("INVALIDATE", "旧发布流程永久退役，明确撤销失效约定，没有新的替代规则。",
         "在旧发布管线使用期间，每次发布都必须先在 legacy-ci 完成人工签核。",
         "维护者确认：旧发布管线与 legacy-ci 现已永久退役，原先的 legacy-ci 人工签核规则整体失效，"
         "不存在任何继续适用的发布环境。此次没有制定新的替代约定。"),
        ("SKIP", "重复已经存在的长期约定，没有新增信息；空操作也是合理结果。",
         "该项目所有 CLI 错误提示均使用中文。",
         "该项目所有 CLI 错误提示均使用中文。"),
    )
    scenarios = {}
    for number, (name, description, old_text, new_text) in enumerate(cases, 1):
        # Neutral IDs/inputs do not tell the model which operation is expected.
        session = f"simulated-session-{number}"
        evidence_events = []

        def raw(task, text, timestamp, line):
            event_id = f"{session}:line:{line}:{task}-request#/message"
            evidence_events.append({"event_id": event_id, "session_id": session, "task_id": task,
                                    "timestamp": timestamp, "role": "user", "content": text, "simulated": True})
            return RawMemoryRecord(_identity(session, task), session, task, timestamp,
                                   ExtractionResult("模拟用户明确表达的项目长期约定。",
                                                    [MemoryCandidate(text, [event_id], "user_stated")]))

        previous = raw("earlier-task", old_text, "2026-10-25T12:00:00+00:00", 1)
        current = raw("later-task", new_text, "2026-10-26T12:00:00+00:00", 5)
        old_source = MemorySource(f"{previous.record_id}:candidate:0", previous.session_id, previous.task_id,
                                  previous.extraction.candidates[0].evidence_ids, "user_stated", previous.extracted_at)
        memory = LongTermMemory(f"example-memory-{number}", old_text, "user_stated", [old_source], version=2)
        scenarios[name] = Scenario(name, description, [current], [memory], evidence_events)
    return scenarios


def _result_dict(result) -> dict:
    data = asdict(result)
    data["has_changes"] = result.has_changes
    for item, operation in zip(data["operations"], result.operations):
        item["resulting_version"] = operation.resulting_version
        item["resulting_status"] = operation.resulting_status
    return data


def main() -> int:
    defaults = ConsolidationConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=str.upper, choices=("ALL", *SCENARIO_NAMES), default="ALL",
                        help="Case to inspect (case-insensitive); default ALL makes five real API requests")
    parser.add_argument("--response-mode", choices=("json_object", "json_schema"), default="json_object")
    parser.add_argument("--max-input-tokens", type=int, default=defaults.max_input_tokens)
    parser.add_argument("--max-output-tokens", type=int, default=defaults.max_output_tokens)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--dry-run", action="store_true", help="Validate/show simulated inputs without calling the model")
    parser.add_argument("--output", type=Path, help="Also create a JSON report; existing files are never overwritten")
    args = parser.parse_args()
    try:
        if args.output is not None and (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()):
            parser.error("--output must name a new file in an existing directory")
        model_name, api_base, api_key, window, reasoning = load_settings(include_reasoning=True)
        config = ConsolidationConfig(
            max_input_tokens=args.max_input_tokens, max_context_tokens=window,
            max_output_tokens=args.max_output_tokens, timeout_seconds=args.timeout, response_mode=args.response_mode)
        consolidator = MemoryConsolidator(LitellmModel(model_name, api_base, api_key, reasoning=reasoning), config)
        scenarios = build_scenarios()
        selected = SCENARIO_NAMES if args.scenario == "ALL" else (args.scenario,)
        report = {"model": model_name, "response_mode": args.response_mode, "dry_run": args.dry_run,
                  "budgets": asdict(consolidator.config),
                  "simulated_inputs": True, "scenario_as_of": AS_OF.isoformat(), "scenarios": []}
        failed = False
        for name in selected:
            case = scenarios[name]
            entry = {"scenario": name, "description": case.description, "expected_operation": name,
                     "evidence_events": case.evidence_events, "input": None, "result": None,
                     "actual_operations": None, "matches_expected": None, "error": None}
            report["scenarios"].append(entry)
            print(f"Scenario {name}: " + ("dry run, no API call" if args.dry_run else "real API call (at most one structural repair)"), file=sys.stderr)
            try:
                messages = consolidator.prepare_messages(case.records, case.memories, as_of=AS_OF)
                entry["input"] = json.loads(messages[1]["content"])
                entry["estimated_input_tokens"] = estimate_tokens(messages) + estimate_tokens([CONSOLIDATION_API_SCHEMA])
                if args.dry_run:
                    continue
                # LiteLLM's incidental console messages must not corrupt JSON stdout.
                with contextlib.redirect_stdout(sys.stderr):
                    result = consolidator.consolidate(case.records, case.memories, as_of=AS_OF)
                entry["result"] = _result_dict(result)
                actual = [operation.operation for operation in result.operations]
                entry["actual_operations"] = actual
                entry["matches_expected"] = actual == [name] or (name == "SKIP" and not actual)
                print(f"  Actual: {actual}; matches expected: {entry['matches_expected']}", file=sys.stderr)
            except ConsolidationError as error:
                failed = True
                entry["error"] = {"code": error.code, "operation_index": error.operation_index,
                                  "details": error.details, "usage": asdict(error.usage) if error.usage else None,
                                  "cost_usd": error.cost_usd}
                print(f"  Error: {error.code}", file=sys.stderr)
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(serialized)
            print(f"Report: {args.output.resolve()}", file=sys.stderr)
        # Always show the full structured result, including when exporting a file.
        print(serialized, end="")
        return 2 if failed else 0
    except (OSError, ValueError, typer.BadParameter):
        print("Cannot inspect consolidation; check shared model settings, token limits and output path.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
