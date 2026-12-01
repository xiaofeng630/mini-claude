"""Read-only store previews for real result JSON and manual Consolidator reports."""

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import pytest

from repopilot.memory.consolidator import ConsolidationOperation, ConsolidationResult, MemoryConsolidator, MemorySource
from repopilot.memory.extractor import ExtractionResult, MemoryCandidate
from repopilot.memory.long_term_store import LongTermMemoryStore
from repopilot.memory.raw_store import RawMemoryStore


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name + "_store_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["ADD", "MERGE", "UPDATE", "INVALIDATE", "SKIP"])
def test_existing_manual_report_scenarios_can_be_simulated_without_any_storage_access(name, monkeypatch, tmp_path, capsys):
    inspect = load_script("inspect_consolidation")
    script = load_script("inspect_memory_store")
    case = inspect.build_scenarios()[name]
    payload = json.loads(MemoryConsolidator(Mock(api_key=None)).prepare_messages(case.records, case.memories,
                                                                                as_of=inspect.AS_OF)[1]["content"])
    candidate = payload["candidates"][0]
    memory = case.memories[0]
    has_content = name not in {"INVALIDATE", "SKIP"}
    content = memory.content + " " + candidate["content"] if name == "MERGE" else candidate["content"]
    proposal = ConsolidationResult([ConsolidationOperation(
        name, None if name == "ADD" else memory.memory_id, None if name == "ADD" else memory.version,
        [candidate["candidate_id"]], content if has_content else None, "user_stated" if has_content else None,
        "Mock evidence-grounded judgment.", [*(memory.sources if name != "ADD" else []), MemorySource(**candidate["source"])])],
        inspect.AS_OF.isoformat())
    path = tmp_path / "consolidation.json"
    path.write_text(json.dumps({"scenarios": [{"scenario": name, "input": payload, "result": inspect._result_dict(proposal)}]}))
    original = path.read_bytes()
    blocked = Mock(side_effect=AssertionError("Report simulation must not access memory storage"))
    monkeypatch.setattr(script, "LongTermMemoryStore", blocked)
    for method in ("get", "save", "mark_consolidated"):
        monkeypatch.setattr(RawMemoryStore, method, blocked)
    monkeypatch.setattr("sys.argv", ["inspect_memory_store.py", str(path), "--scenario", name, "--use-report-input"])
    assert script.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["applied"] and report["mode"] == "report-input-simulation"
    assert report["preview"]["applied_operations"] == 1 and path.read_bytes() == original
    if name == "SKIP":
        assert report["changes"] == []
    else:
        assert len(report["changes"]) == 1
    if name == "INVALIDATE":
        assert report["changes"][0]["after"]["status"] == "invalidated"
        assert report["changes"][0]["after"]["content"] == memory.content
    blocked.assert_not_called()
    assert list(tmp_path.iterdir()) == [path]


def test_bare_result_previews_actual_project_raw_records_without_writing_memories(monkeypatch, tmp_path, capsys):
    script = load_script("inspect_memory_store")
    repo, home = tmp_path / "repo", tmp_path / "home"
    repo.mkdir()
    home.mkdir()
    store = LongTermMemoryStore(repo, home=home)
    raw = store.raw_store.save("session", "task", ExtractionResult("Task summary", [
        MemoryCandidate("Future project rule.", ["user-event"], "user_stated")]))
    candidate_id = f"{raw.record_id}:candidate:0"
    source = MemorySource(candidate_id, raw.session_id, raw.task_id, ["user-event"], "user_stated", raw.extracted_at)
    proposed = ConsolidationResult([ConsolidationOperation("ADD", None, None, [candidate_id], "Future project rule.",
                                                          "user_stated", "Explicit lasting rule.", [source])], raw.extracted_at)
    proposal = tmp_path / "proposal.json"
    proposal.write_text(json.dumps(asdict(proposed)))
    output = tmp_path / "preview.json"
    monkeypatch.setattr(script, "LongTermMemoryStore", lambda project: store)
    mark = Mock(side_effect=AssertionError("Preview cannot mark Raw Records"))
    monkeypatch.setattr(store.raw_store, "mark_consolidated", mark)
    monkeypatch.setattr("sys.argv", ["inspect_memory_store.py", str(proposal), "--repo", str(repo), "--output", str(output)])
    assert script.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text()) == report and report["mode"] == "project-preview"
    assert len(report["changes"]) == 1 and not report["applied"]
    assert not store.path.exists() and not store.raw_store.get("session", "task").consolidated
    mark.assert_not_called()


def test_multi_case_report_requires_explicit_selection(monkeypatch, tmp_path):
    script = load_script("inspect_memory_store")
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"scenarios": [{"scenario": "ADD"}, {"scenario": "SKIP"}]}))
    monkeypatch.setattr("sys.argv", ["inspect_memory_store.py", str(path), "--use-report-input"])
    with pytest.raises(SystemExit) as caught:
        script.main()
    assert caught.value.code == 2


def test_existing_output_is_never_overwritten(monkeypatch, tmp_path):
    script = load_script("inspect_memory_store")
    path = tmp_path / "existing.json"
    path.write_text("original")
    monkeypatch.setattr("sys.argv", ["inspect_memory_store.py", str(path), "--output", str(path)])
    with pytest.raises(SystemExit):
        script.main()
    assert path.read_text() == "original"


def test_invalid_json_fails_without_writes(monkeypatch, tmp_path, capsys):
    script = load_script("inspect_memory_store")
    path = tmp_path / "invalid.json"
    path.write_text("{bad json")
    monkeypatch.setattr("sys.argv", ["inspect_memory_store.py", str(path)])
    assert script.main() == 2 and capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]
