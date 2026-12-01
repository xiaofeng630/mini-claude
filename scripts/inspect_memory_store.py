#!/usr/bin/env python3
"""Preview a ConsolidationResult against project storage or a report's fictional input. Never apply it."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repopilot.memory.consolidator import LongTermMemory, MemorySource
from repopilot.memory.extractor import ExtractionResult, MemoryCandidate
from repopilot.memory.long_term_store import (
    LongTermMemoryError, LongTermMemoryStore, consolidation_result_from_dict, simulate_consolidation,
)
from repopilot.memory.raw_store import RawMemoryRecord, _finite_float, _identity, _invalid_constant, _strict_pairs


def _report_records(payload: dict) -> list[RawMemoryRecord]:
    groups = {}
    for candidate in payload["candidates"]:
        source = candidate["source"]
        if candidate["candidate_id"] != source["candidate_id"]:
            raise ValueError
        prefix, separator, index = source["candidate_id"].partition(":candidate:")
        if (not separator or not index.isdecimal() or str(int(index)) != index
                or prefix != _identity(source["session_id"], source["task_id"])):
            raise ValueError
        group = groups.setdefault((source["session_id"], source["task_id"]), {})
        if int(index) in group:
            raise ValueError
        group[int(index)] = candidate
    records = []
    for (session, task), indexed in groups.items():
        if set(indexed) != set(range(len(indexed))):
            raise ValueError
        timestamp = indexed[0]["source"]["extracted_at"]
        if any(item["source"]["extracted_at"] != timestamp for item in indexed.values()):
            raise ValueError
        candidates = [MemoryCandidate(indexed[index]["content"], indexed[index]["source"]["evidence_ids"],
                                      indexed[index]["source"]["evidence_status"]) for index in range(len(indexed))]
        records.append(RawMemoryRecord(_identity(session, task), session, task, timestamp,
                                       ExtractionResult("Simulated input from a Consolidator report.", candidates)))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path, help="A result JSON or inspect_consolidation JSON report")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Project to preview; default current directory")
    parser.add_argument("--scenario", type=str.upper, help="Select one case from a multi-scenario report")
    parser.add_argument("--use-report-input", action="store_true",
                        help="Simulate from the selected report's input, without accessing project memory storage")
    parser.add_argument("--output", type=Path, help="Also create a new JSON preview report; never overwrite")
    args = parser.parse_args()
    try:
        if args.output is not None and (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()):
            parser.error("--output must name a new file in an existing directory")
        with args.proposal.open(encoding="utf-8") as stream:
            data = json.load(stream, object_pairs_hook=_strict_pairs, parse_constant=_invalid_constant, parse_float=_finite_float)
        payload = None
        if isinstance(data, dict) and "scenarios" in data:
            cases = data["scenarios"]
            if args.scenario:
                cases = [case for case in cases if case["scenario"].upper() == args.scenario]
            if len(cases) != 1:
                parser.error("Select exactly one report case with --scenario")
            payload, data = cases[0].get("input"), cases[0].get("result")
        elif args.scenario:
            parser.error("--scenario requires an inspect_consolidation report")
        result = consolidation_result_from_dict(data)
        if args.use_report_input:
            if payload is None:
                parser.error("--use-report-input requires a report case containing input")
            memories = [LongTermMemory(**{**memory, "sources": [MemorySource(**source) for source in memory["sources"]]})
                        for memory in payload["memories"]]
            preview = simulate_consolidation(result, memories, _report_records(payload))
            memory_file = None
        else:
            store = LongTermMemoryStore(args.repo)
            preview = store.preview(result)
            memory_file = str(store.path)
        before = {item["memory_id"]: item for item in preview.before["memories"]}
        after = {item["memory_id"]: item for item in preview.after["memories"]}
        changes = [{"memory_id": identifier, "before": before.get(identifier), "after": after.get(identifier)}
                   for identifier in sorted(before.keys() | after.keys()) if before.get(identifier) != after.get(identifier)]
        report = {"proposal_source": str(args.proposal.resolve()), "applied": False,
                  "mode": "report-input-simulation" if args.use_report_input else "project-preview",
                  "memory_file": memory_file, "changes": changes, "preview": asdict(preview)}
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(serialized)
        print(serialized, end="")
        return 0
    except LongTermMemoryError as error:
        print(json.dumps({"error": error.code, "operation_index": error.operation_index}), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        print("Cannot preview memory store; check proposal, scenario, project and Raw Records.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
