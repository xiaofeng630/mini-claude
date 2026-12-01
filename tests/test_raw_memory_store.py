"""Local raw records: no models, semantic filtering, or real user data."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from repopilot.memory import raw_store
from repopilot.memory.extractor import CandidateRejection, ExtractionResult, MemoryCandidate
from repopilot.memory.raw_store import RawMemoryConflictError, RawMemoryFormatError, RawMemoryStore
from repopilot.model import TokenUsage
from repopilot.storage import project_storage_path


@pytest.fixture
def store(tmp_path):
    repo, home = tmp_path / "repo", tmp_path / "home"
    repo.mkdir()
    home.mkdir()
    return RawMemoryStore(repo, home=home)


@pytest.fixture
def extraction():
    return ExtractionResult(
        "Implemented the CLI and verified its behavior.",
        [MemoryCandidate("该项目的 CLI 错误提示使用中文。", ["s:line:2:u#/message"], "user_stated"),
         MemoryCandidate("Observed behavior under these conditions.", ["call", "result"], "verified")],
        usage=TokenUsage(100, 20, 120, 50), cost_usd=0.001, estimated_input_tokens=130,
    )


def record_path(store, record):
    return store.directory / f"{record.record_id}.json"


def test_round_trip_preserves_all_extraction_fields_and_permissions(store, extraction):
    saved = store.save("session", "task", extraction)
    assert store.directory == project_storage_path(store.repo, store.home) / "memory" / "raw"
    assert store.get("session", "task") == saved
    assert saved.extraction == extraction and not saved.consolidated
    assert datetime.fromisoformat(saved.extracted_at).utcoffset() == timedelta(0)
    data = json.loads(record_path(store, saved).read_text())
    assert data == asdict(saved) and data["schema_version"] == 1
    assert data["session_id"] == "session" and data["task_id"] == "task"
    assert data["extraction"]["candidates"][1]["evidence_ids"] == ["call", "result"]
    assert record_path(store, saved).stat().st_mode & 0o777 == 0o600
    assert store.directory.stat().st_mode & 0o777 == 0o700
    assert store.directory.parent.stat().st_mode & 0o777 == 0o700
    assert not list(store.directory.glob("*.tmp"))
    assert not list(store.directory.glob(".raw-*.tmp"))


def test_same_task_save_is_idempotent_and_conflicting_extraction_preserves_original(store, extraction):
    first = store.save("session", "task", extraction)
    original = record_path(store, first).read_bytes()
    assert store.save("session", "task", extraction) == first
    with pytest.raises(RawMemoryConflictError):
        store.save("session", "task", replace(extraction, rollout_summary="Different extraction"))
    assert record_path(store, first).read_bytes() == original
    assert list(store.directory.glob("*.json")) == [record_path(store, first)]


def test_empty_candidates_still_save_summary(store):
    result = ExtractionResult("No lasting information; task completed.", [])
    saved = store.save("session", "task", result)
    assert saved.extraction == result and saved.extraction.validation_status == "valid"
    assert store.list_unconsolidated() == [saved]


def test_store_preserves_duplicate_candidates_order_and_rejection_diagnostics(store, extraction):
    rejection = CandidateRejection(3, "unknown_evidence_id", "Unaccepted proposal", "inferred", ["missing"],
                                   {"event_ids": ["missing"]})
    original = replace(extraction, candidates=[extraction.candidates[1], extraction.candidates[0], extraction.candidates[0]],
                       rejected_candidates=[rejection])
    saved = store.save("session", "task", original)
    assert store.get("session", "task").extraction == original
    assert saved.extraction.validation_status == "partial"
    # Returned data does not alias the original result or affect the disk record.
    saved.extraction.candidates[0].evidence_ids.append("local mutation")
    assert original.candidates[0].evidence_ids == ["call", "result"]
    assert store.get("session", "task").extraction == original


def test_same_task_in_different_sessions_and_projects_is_isolated(store, extraction, tmp_path):
    other_repo = tmp_path / "other" / "repo"
    other_repo.mkdir(parents=True)
    other = RawMemoryStore(other_repo, home=store.home)
    first = store.save("session", "task", extraction)
    second = store.save("other-session", "task", extraction)
    third = store.save("session", "other-task", extraction)
    assert len({first.record_id, second.record_id, third.record_id}) == 3
    assert other.get("session", "task") is None and other.list_unconsolidated() == []
    separate = other.save("session", "task", replace(extraction, rollout_summary="Other project"))
    assert separate.record_id == first.record_id and store.directory != other.directory
    other.mark_consolidated("session", "task")
    assert len(store.list_unconsolidated()) == 3 and other.list_unconsolidated() == []


def test_special_identifiers_are_hashed_without_path_interpretation(store, extraction):
    session, task = "/absolute/session", "../../outside\n中文:task?x=1\\name\x00"
    saved = store.save(session, task, extraction)
    assert len(saved.record_id) == 64 and set(saved.record_id) <= set("0123456789abcdef")
    assert record_path(store, saved).parent == store.directory
    assert store.get(session, task) == saved
    assert not (store.home / "outside").exists()
    ambiguous_a = store.save("ab", "c", extraction)
    ambiguous_b = store.save("a", "bc", extraction)
    assert ambiguous_a.record_id != ambiguous_b.record_id


def test_reading_missing_records_has_no_filesystem_side_effects(store):
    assert store.get("session", "task") is None and store.list_unconsolidated() == []
    with pytest.raises(FileNotFoundError):
        store.mark_consolidated("session", "task")
    assert list(store.home.iterdir()) == []


def test_pending_order_and_consolidation_are_stable_and_preserve_payload(store, extraction):
    later = datetime(2026, 10, 27, 12, tzinfo=timezone(timedelta(hours=8)))
    earlier = datetime(2026, 10, 26, 12, tzinfo=timezone.utc)
    second = store.save("session", "later", extraction, extracted_at=later)
    first = store.save("session", "earlier", extraction, extracted_at=earlier)
    assert store.list_unconsolidated() == [first, second]
    updated = store.mark_consolidated("session", "earlier")
    assert updated.consolidated and updated.consolidated_at
    assert updated.extraction == first.extraction and updated.extracted_at == first.extracted_at
    assert updated.record_id == first.record_id
    assert store.list_unconsolidated() == [second]
    assert store.mark_consolidated("session", "earlier") == updated
    assert store.save("session", "earlier", extraction) == updated
    assert store.get("session", "earlier") == updated
    assert second.extracted_at == "2026-10-27T04:00:00+00:00"


@pytest.mark.parametrize("session,task", [(None, "task"), ("session", ""), (" ", "task"),
                                         ("session", 12), ("session", "\ud800")])
def test_invalid_identity_is_rejected_before_writing(store, extraction, session, task):
    with pytest.raises(RawMemoryFormatError):
        store.save(session, task, extraction)
    assert list(store.home.iterdir()) == []


@pytest.mark.parametrize("change", [
    {"rollout_summary": " "}, {"rollout_summary": None},
    {"candidates": [MemoryCandidate(" ", ["user"], "user_stated")]},
    {"candidates": [MemoryCandidate("text", [], "verified")]},
    {"candidates": [MemoryCandidate("text", ["same", "same"], "verified")]},
    {"candidates": [MemoryCandidate("text", ["user"], "invalid")]},
    {"usage": TokenUsage(-1)}, {"usage": TokenUsage(True)},
    {"cost_usd": float("nan")}, {"cost_usd": float("inf")}, {"cost_usd": -1},
    {"estimated_input_tokens": -1},
])
def test_invalid_extraction_does_not_create_storage(store, extraction, change):
    with pytest.raises(RawMemoryFormatError):
        store.save("session", "task", replace(extraction, **change))
    assert list(store.home.iterdir()) == []


def test_wrong_result_type_and_naive_time_are_rejected(store, extraction):
    with pytest.raises(RawMemoryFormatError):
        store.save("session", "task", {"rollout_summary": "not a dataclass"})
    with pytest.raises(RawMemoryFormatError):
        store.save("session", "task", extraction, extracted_at=datetime(2026, 1, 1))
    assert list(store.home.iterdir()) == []


@pytest.mark.parametrize("corrupt", [
    lambda data: "{truncated", lambda data: "[]", lambda data: '{"duplicate":1,"duplicate":2}',
    lambda data: json.dumps({**data, "schema_version": 2}),
    lambda data: json.dumps({**data, "task_id": "other"}),
    lambda data: json.dumps({**data, "extracted_at": "yesterday"}),
    lambda data: json.dumps({**data, "consolidated_at": "2026-10-27T00:00:00"}),
    lambda data: json.dumps({**data, "extraction": {**data["extraction"], "cost_usd": float("nan")}}),
    lambda data: json.dumps(data).replace('"cost_usd": 0.001', '"cost_usd": 1e9999'),
    lambda data: json.dumps({**data, "extraction": {"candidates": []}}),
])
def test_corrupt_files_fail_explicitly_without_overwriting(store, extraction, corrupt):
    saved = store.save("session", "task", extraction)
    path = record_path(store, saved)
    path.write_text(corrupt(asdict(saved)))
    original = path.read_bytes()
    for operation in (lambda: store.get("session", "task"), store.list_unconsolidated,
                      lambda: store.mark_consolidated("session", "task"),
                      lambda: store.save("session", "task", extraction)):
        with pytest.raises(RawMemoryFormatError):
            operation()
        assert path.read_bytes() == original


def test_invalid_utf8_and_filename_identity_are_rejected(store, extraction):
    saved = store.save("session", "task", extraction)
    path = record_path(store, saved)
    original = path.read_bytes()
    path.write_bytes(b"\xff")
    with pytest.raises(RawMemoryFormatError):
        store.get("session", "task")
    path.write_bytes(original)
    path.rename(path.with_name("0" * 64 + ".json"))
    with pytest.raises(RawMemoryFormatError):
        store.list_unconsolidated()
    path.with_name("0" * 64 + ".json").rename(path.with_name("arbitrary.json"))
    with pytest.raises(RawMemoryFormatError):
        store.list_unconsolidated()


def test_create_only_publication_exposes_complete_synced_json(store, extraction, monkeypatch):
    original_link = os.link
    sync = Mock(wraps=os.fsync)
    monkeypatch.setattr(raw_store.os, "fsync", sync)

    def publish(source, target):
        assert not Path(target).exists() and sync.call_count >= 1
        data = json.loads(Path(source).read_text())
        assert data["extraction"] == asdict(extraction)
        assert Path(source).stat().st_mode & 0o777 == 0o600
        original_link(source, target)

    monkeypatch.setattr(raw_store.os, "link", publish)
    saved = store.save("session", "task", extraction)
    assert store.get("session", "task") == saved and sync.call_count == 2


@pytest.mark.parametrize("failure_point", ["fsync", "link"])
def test_failed_initial_write_does_not_publish_partial_file(store, extraction, monkeypatch, failure_point):
    monkeypatch.setattr(raw_store.os, failure_point, Mock(side_effect=OSError("injected failure")))
    with pytest.raises(OSError):
        store.save("session", "task", extraction)
    assert list(store.directory.iterdir()) == []


def test_failed_status_replace_preserves_original_record(store, extraction, monkeypatch):
    saved = store.save("session", "task", extraction)
    original = record_path(store, saved).read_bytes()
    monkeypatch.setattr(raw_store.os, "replace", Mock(side_effect=OSError("injected replace failure")))
    with pytest.raises(OSError):
        store.mark_consolidated("session", "task")
    assert record_path(store, saved).read_bytes() == original
    assert store.get("session", "task") == saved and not list(store.directory.glob(".raw-*.tmp"))


def test_status_update_publishes_whole_new_record_atomically(store, extraction, monkeypatch):
    saved = store.save("session", "task", extraction)
    original_replace = os.replace

    def publish(source, target):
        assert store.get("session", "task") == saved
        data = json.loads(Path(source).read_text())
        assert data["consolidated_at"] is not None and data["extraction"] == asdict(extraction)
        original_replace(source, target)

    monkeypatch.setattr(raw_store.os, "replace", publish)
    updated = store.mark_consolidated("session", "task")
    assert store.get("session", "task") == updated


def test_concurrent_identical_saves_publish_one_valid_record(store, extraction):
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(lambda _: store.save("session", "task", extraction), range(16)))
    assert all(record == records[0] for record in records)
    assert len(list(store.directory.glob("*.json"))) == 1
    assert store.get("session", "task") == records[0]
    assert not list(store.directory.glob(".raw-*.tmp"))


def test_concurrent_different_results_conflict_without_overwrite(store, extraction):
    def save(summary):
        try:
            return store.save("session", "task", replace(extraction, rollout_summary=summary))
        except RawMemoryConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(save, ["first", "second"]))
    accepted = [record for record in records if record is not None]
    assert len(accepted) == 1 and store.get("session", "task") == accepted[0]


@pytest.mark.parametrize("folder_name", [".repopilot", "memory", "raw"])
def test_linked_storage_directories_are_never_followed(store, extraction, tmp_path, folder_name):
    folder = store.home / ".repopilot" if folder_name == ".repopilot" else (
        store.directory.parent if folder_name == "memory" else store.directory)
    folder.parent.mkdir(parents=True, exist_ok=True)
    external = tmp_path / "external"
    external.mkdir()
    folder.symlink_to(external, target_is_directory=True)
    for operation in (lambda: store.save("session", "task", extraction),
                      lambda: store.get("session", "task"), store.list_unconsolidated):
        with pytest.raises(RawMemoryFormatError):
            operation()
    assert list(external.iterdir()) == []


def test_linked_record_is_never_read_or_overwritten(store, extraction, tmp_path):
    saved = store.save("session", "task", extraction)
    path = record_path(store, saved)
    external = tmp_path / "external.json"
    external.write_bytes(path.read_bytes())
    original = external.read_bytes()
    path.unlink()
    path.symlink_to(external)
    for operation in (lambda: store.get("session", "task"), store.list_unconsolidated,
                      lambda: store.save("session", "task", extraction),
                      lambda: store.mark_consolidated("session", "task")):
        with pytest.raises(RawMemoryFormatError):
            operation()
        assert external.read_bytes() == original


def test_old_memory_files_and_session_journal_are_untouched(store, extraction):
    project = store.directory.parent.parent
    memory = project / "memory"
    sessions = project / "sessions"
    memory.mkdir(parents=True)
    sessions.mkdir()
    originals = {memory / "MEMORY.md": b"old index", memory / "feedback.md": b"old feedback",
                 memory / ".auto-memory.lock": b"old lock", sessions / "session.jsonl": b'{"type":"state"}\n'}
    for path, content in originals.items():
        path.write_bytes(content)
    store.save("session", "task", extraction)
    store.mark_consolidated("session", "task")
    assert all(path.read_bytes() == content for path, content in originals.items())
