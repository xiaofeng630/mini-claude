"""Transactional local snapshots, provenance and post-commit Raw Record recovery."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from repopilot.memory import long_term_store
from repopilot.memory.consolidator import ConsolidationOperation, ConsolidationResult, MemorySource
from repopilot.memory.extractor import ExtractionResult, MemoryCandidate
from repopilot.memory.long_term_store import (
    LongTermMemoryConflictError, LongTermMemoryError, LongTermMemoryStore, consolidation_result_from_dict,
    simulate_consolidation,
)


NOW = datetime(2026, 10, 27, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path):
    repo, home = tmp_path / "repo", tmp_path / "home"
    repo.mkdir()
    home.mkdir()
    return LongTermMemoryStore(repo, home=home)


def raw(store, task="task", count=1, status="user_stated"):
    return store.raw_store.save("session", task, ExtractionResult("Completed task.", [
        MemoryCandidate(f"Project rule {task} {index}.", [f"{task}-event-{index}"], status) for index in range(count)
    ]), extracted_at=NOW)


def source(record, index=0):
    candidate = record.extraction.candidates[index]
    return MemorySource(f"{record.record_id}:candidate:{index}", record.session_id, record.task_id,
                        candidate.evidence_ids, candidate.evidence_status, record.extracted_at)


def operation(record, kind="ADD", target=None, index=0, content="Durable scoped project rule."):
    sources = [*(target.sources if target else []), source(record, index)]
    return ConsolidationOperation(kind, target.memory_id if target else None, target.version if target else None,
                                  [source(record, index).candidate_id],
                                  content if kind not in {"INVALIDATE", "SKIP"} else None,
                                  record.extraction.candidates[index].evidence_status if kind not in {"INVALIDATE", "SKIP"} else None,
                                  "Evidence-grounded operation.", sources)


def result(*operations):
    return ConsolidationResult(list(operations), NOW.isoformat())


def seed(store):
    record = raw(store, "old")
    applied = store.apply(result(operation(record)))
    return store.get(applied.operation_memory_ids[0])


def test_add_persists_all_fields_stable_id_and_marks_raw_only_after_commit(store, monkeypatch):
    record = raw(store)
    original_mark = store.raw_store.mark_consolidated

    def mark(session, task):
        snapshot = store.read_snapshot()
        assert source(record).candidate_id in snapshot["processed_candidates"]
        assert snapshot["memories"][0]["sources"] == [asdict(source(record))]
        return original_mark(session, task)

    monkeypatch.setattr(store.raw_store, "mark_consolidated", mark)
    applied = store.apply(result(operation(record)))
    memory = store.get(applied.operation_memory_ids[0])
    assert memory.memory_id.startswith("memory-") and memory.version == 1 and memory.status == "active"
    assert memory.content == "Durable scoped project rule." and memory.evidence_status == "user_stated"
    assert memory.sources == [source(record)] and store.list_active() == [memory]
    assert applied.marked_raw_record_ids == [record.record_id] and not applied.raw_mark_errors
    assert store.raw_store.get("session", "task").consolidated
    assert store.path.stat().st_mode & 0o777 == 0o600
    assert store.directory.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("kind", ["MERGE", "UPDATE"])
def test_merge_and_update_keep_identity_increment_version_and_retain_all_sources(store, kind):
    old = seed(store)
    record = raw(store, "new")
    text = old.content + " Complementary rule." if kind == "MERGE" else "Replacement project rule."
    applied = store.apply(result(operation(record, kind, old, content=text)))
    assert applied.operation_memory_ids == [old.memory_id]
    updated = store.get(old.memory_id)
    assert updated.content == text and updated.version == old.version + 1
    assert updated.sources == [*old.sources, source(record)]
    assert updated.evidence_status == "user_stated" and updated.status == "active"
    assert store.raw_store.get(record.session_id, record.task_id).consolidated


def test_invalidate_retains_original_body_confidence_and_audit_sources(store):
    old = seed(store)
    record = raw(store, "obsolete")
    store.apply(result(operation(record, "INVALIDATE", old)))
    invalid = store.get(old.memory_id)
    assert invalid.status == "invalidated" and invalid.version == 2
    assert invalid.content == old.content and invalid.evidence_status == old.evidence_status
    assert invalid.sources == [*old.sources, source(record)] and store.list_active() == []


def test_skip_persists_receipt_but_does_not_change_target(store):
    old = seed(store)
    record = raw(store, "duplicate")
    store.apply(result(operation(record, "SKIP", old)))
    assert store.get(old.memory_id) == old
    receipt = store.read_snapshot()["processed_candidates"][source(record).candidate_id]
    assert receipt["operation"] == "SKIP" and receipt["source"] == asdict(source(record))
    assert store.raw_store.get(record.session_id, record.task_id).consolidated


def test_skip_without_target_is_a_durable_no_memory_decision(store):
    record = raw(store)
    applied = store.apply(result(operation(record, "SKIP")))
    assert store.list_active() == [] and applied.operation_memory_ids == [None]
    assert store.path.exists() and store.raw_store.get("session", "task").consolidated


def test_valid_batch_is_published_once_and_all_raw_marks_follow_it(store, monkeypatch):
    records = [raw(store, task) for task in ("first", "second")]
    publish = Mock(wraps=store._publish)
    monkeypatch.setattr(store, "_publish", publish)
    applied = store.apply(result(*(operation(record, content=record.task_id) for record in records)))
    assert applied.applied_operations == 2 and len(store.list_active()) == 2
    assert len(applied.marked_raw_record_ids) == 2 and publish.call_count == 1


@pytest.mark.parametrize("kind", ["ADD", "MERGE", "UPDATE", "INVALIDATE", "SKIP"])
def test_all_operation_retries_are_idempotent_even_after_target_version_changes(store, kind):
    old = seed(store) if kind != "ADD" else None
    record = raw(store, "new")
    proposal = result(operation(record, kind, old))
    first = store.apply(proposal)
    original = store.path.read_bytes()
    repeated = replace(proposal, operations=[replace(proposal.operations[0], reason="Rephrased reason.")])
    retry = store.apply(repeated)
    assert retry.applied_operations == 0 and retry.replayed_operations == 1
    assert retry.operation_memory_ids == first.operation_memory_ids
    assert store.path.read_bytes() == original


def test_different_proposal_for_processed_candidate_is_explicit_conflict(store):
    record = raw(store)
    original = operation(record)
    store.apply(result(original))
    before = store.path.read_bytes()
    with pytest.raises(LongTermMemoryConflictError, match="candidate_already_processed"):
        store.apply(result(replace(original, content="Different decision for same candidate.")))
    assert store.path.read_bytes() == before


@pytest.mark.parametrize("kind", ["MERGE", "UPDATE", "INVALIDATE"])
def test_stale_expected_version_rejects_without_marking_or_changing_store(store, monkeypatch, kind):
    old = seed(store)
    record = raw(store, "new")
    proposed = replace(operation(record, kind, old), expected_version=999)
    before = store.path.read_bytes()
    mark = Mock(side_effect=AssertionError("Must not mark before commit"))
    monkeypatch.setattr(store.raw_store, "mark_consolidated", mark)
    with pytest.raises(LongTermMemoryConflictError, match="target_version_mismatch"):
        store.apply(result(proposed))
    assert store.path.read_bytes() == before
    mark.assert_not_called()


def test_invalid_later_operation_cannot_partially_commit_valid_earlier_one(store):
    old = seed(store)
    first, second = raw(store, "first"), raw(store, "second")
    before = store.path.read_bytes()
    good = operation(first)
    bad = replace(operation(second, "UPDATE", old), expected_version=999)
    with pytest.raises(LongTermMemoryConflictError):
        store.apply(result(good, bad))
    assert store.path.read_bytes() == before
    assert not store.raw_store.get("session", "first").consolidated
    assert not store.raw_store.get("session", "second").consolidated


def test_forged_later_sources_do_not_publish_earlier_valid_operation(store):
    first, second = raw(store, "first"), raw(store, "second")
    bad = replace(operation(second), sources=[replace(source(second), evidence_ids=["forged"])])
    with pytest.raises(LongTermMemoryError, match="source_provenance_mismatch"):
        store.apply(result(operation(first), bad))
    assert not store.path.exists()
    assert not store.raw_store.get("session", "first").consolidated


@pytest.mark.parametrize("mutation", ["missing_new", "forged_new", "missing_old", "forged_old", "extra_source"])
def test_missing_or_forged_provenance_is_rejected_for_whole_batch(store, mutation):
    old = seed(store)
    record = raw(store, "new")
    proposed = operation(record, "MERGE", old)
    sources = list(proposed.sources)
    if mutation == "missing_new":
        sources.pop()
    elif mutation == "forged_new":
        sources[-1] = replace(sources[-1], evidence_ids=["fabricated-event"])
    elif mutation == "missing_old":
        sources.pop(0)
    elif mutation == "forged_old":
        sources[0] = replace(sources[0], evidence_status="verified")
    else:
        sources.append(source(raw(store, "unrelated")))
    before = store.path.read_bytes()
    with pytest.raises(LongTermMemoryError, match="missing_candidate_source|source_provenance_mismatch"):
        store.apply(result(replace(proposed, sources=sources)))
    assert store.path.read_bytes() == before and not store.raw_store.get("session", "new").consolidated


def test_missing_raw_and_weak_evidence_cannot_be_imported_as_verified(store):
    record = raw(store)
    proposed = operation(record)
    store.raw_store.directory.joinpath(record.record_id + ".json").unlink()
    with pytest.raises(LongTermMemoryError, match="raw_record_missing"):
        store.apply(result(proposed))
    weak = raw(store, "weak", status="inferred")
    with pytest.raises(LongTermMemoryError, match="unsupported_evidence_upgrade"):
        store.apply(result(replace(operation(weak), evidence_status="verified")))
    assert not store.path.exists()


def test_project_isolation_and_read_only_queries(store, tmp_path):
    assert store.list_active() == [] and store.get("../../not-a-file") is None
    assert list(store.home.iterdir()) == []
    record = raw(store)
    proposal = result(operation(record))
    other_repo = tmp_path / "other"
    other_repo.mkdir()
    other = LongTermMemoryStore(other_repo, home=store.home)
    with pytest.raises(LongTermMemoryError, match="raw_record_missing"):
        other.apply(proposal)
    applied = store.apply(proposal)
    assert other.get(applied.operation_memory_ids[0]) is None
    assert other.path != store.path


def test_empty_operations_do_not_invent_acknowledgements(store):
    record = raw(store, count=0)
    preview = store.preview(result())
    assert preview.before == preview.after and preview.applied_operations == 0
    applied = store.apply(result())
    assert applied.marked_raw_record_ids == [] and not store.path.exists()
    assert not store.raw_store.get(record.session_id, record.task_id).consolidated


def test_raw_with_multiple_candidates_is_marked_only_when_all_are_processed(store):
    record = raw(store, count=2)
    first = store.apply(result(operation(record, index=0)))
    assert first.unmarked_raw_record_ids == [record.record_id] and not first.raw_mark_errors
    assert not store.raw_store.get("session", "task").consolidated
    second = store.apply(result(operation(record, index=1, content="Other durable rule.")))
    assert record.record_id in second.marked_raw_record_ids
    assert store.raw_store.get("session", "task").consolidated and len(store.list_active()) == 2


def test_grouped_candidates_reorder_idempotently_but_partial_overlap_conflicts(store):
    record = raw(store, count=3)
    proposed = replace(operation(record), source_candidate_ids=[source(record, i).candidate_id for i in (0, 1)],
                       sources=[source(record, i) for i in (0, 1)])
    first = store.apply(result(proposed))
    reordered = replace(proposed, source_candidate_ids=list(reversed(proposed.source_candidate_ids)),
                        sources=list(reversed(proposed.sources)))
    assert store.apply(result(reordered)).operation_memory_ids == first.operation_memory_ids
    before = store.path.read_bytes()
    overlap = replace(proposed, source_candidate_ids=[source(record, i).candidate_id for i in (0, 2)],
                      sources=[source(record, i) for i in (0, 2)])
    with pytest.raises(LongTermMemoryConflictError):
        store.apply(result(overlap))
    assert store.path.read_bytes() == before and not store.raw_store.get("session", "task").consolidated


@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_precommit_write_failures_preserve_original_and_never_mark(store, monkeypatch, failure):
    old = seed(store)
    record = raw(store, "new")
    before = store.path.read_bytes()
    monkeypatch.setattr(long_term_store.os, failure, Mock(side_effect=OSError("injected failure")))
    mark = Mock()
    monkeypatch.setattr(store.raw_store, "mark_consolidated", mark)
    with pytest.raises(OSError):
        store.apply(result(operation(record, "UPDATE", old)))
    assert store.path.read_bytes() == before and not list(store.directory.glob(".long-term-*.tmp"))
    mark.assert_not_called()


def test_directory_sync_failure_after_replace_is_recoverable_without_duplicate(store, monkeypatch):
    record = raw(store)
    proposal = result(operation(record))
    sync = store._sync_directory
    monkeypatch.setattr(store, "_sync_directory", Mock(side_effect=OSError("directory sync failed")))
    with pytest.raises(OSError):
        store.apply(proposal)
    assert len(store.list_active()) == 1 and not store.raw_store.get("session", "task").consolidated
    original = store.path.read_bytes()
    monkeypatch.setattr(store, "_sync_directory", sync)
    retry = store.apply(proposal)
    assert retry.applied_operations == 0 and retry.replayed_operations == 1
    assert store.path.read_bytes() == original and store.raw_store.get("session", "task").consolidated


@pytest.mark.parametrize("recovery", ["same_proposal", "receipts_only"])
def test_crash_after_memory_commit_before_raw_mark_can_be_retried_safely(store, monkeypatch, recovery):
    record = raw(store)
    proposal = result(operation(record))
    original_mark = store.raw_store.mark_consolidated
    monkeypatch.setattr(store.raw_store, "mark_consolidated", Mock(side_effect=SystemExit("simulated crash")))
    with pytest.raises(SystemExit):
        store.apply(proposal)
    original = store.path.read_bytes()
    assert len(store.list_active()) == 1 and not store.raw_store.get("session", "task").consolidated
    monkeypatch.setattr(store.raw_store, "mark_consolidated", original_mark)
    recovered = store.apply(proposal) if recovery == "same_proposal" else store.recover_pending()
    assert recovered.applied_operations == 0 and record.record_id in recovered.marked_raw_record_ids
    assert store.path.read_bytes() == original and len(store.list_active()) == 1
    assert store.raw_store.get("session", "task").consolidated


def test_raw_mark_oserror_is_explicit_pending_work_after_successful_commit(store, monkeypatch):
    record = raw(store)
    original_mark = store.raw_store.mark_consolidated
    monkeypatch.setattr(store.raw_store, "mark_consolidated", Mock(side_effect=OSError("raw write failed")))
    applied = store.apply(result(operation(record)))
    assert applied.applied_operations == 1 and applied.raw_mark_errors == {record.record_id: "raw_mark_failed"}
    assert applied.unmarked_raw_record_ids == [record.record_id] and len(store.list_active()) == 1
    monkeypatch.setattr(store.raw_store, "mark_consolidated", original_mark)
    assert store.recover_pending().raw_mark_errors == {}


def test_crash_between_two_raw_marks_recovers_remaining_record_without_reapplying_batch(store, monkeypatch):
    records = [raw(store, task) for task in ("first", "second")]
    proposal = result(*(operation(record, content=record.task_id) for record in records))
    original_mark = store.raw_store.mark_consolidated

    def mark(session, task):
        if task == "second":
            raise SystemExit("crash after first raw mark")
        return original_mark(session, task)

    monkeypatch.setattr(store.raw_store, "mark_consolidated", mark)
    with pytest.raises(SystemExit):
        store.apply(proposal)
    assert store.raw_store.get("session", "first").consolidated
    assert not store.raw_store.get("session", "second").consolidated
    monkeypatch.setattr(store.raw_store, "mark_consolidated", original_mark)
    recovered = store.apply(proposal)
    assert recovered.replayed_operations == 2 and recovered.applied_operations == 0
    assert len(recovered.marked_raw_record_ids) == 2 and len(store.list_active()) == 2


def test_preview_and_atomic_publication_show_only_complete_snapshots(store, monkeypatch):
    old = seed(store)
    record = raw(store, "new")
    proposal = result(operation(record, "UPDATE", old, content="New complete text."))
    original = store.path.read_bytes()
    preview = store.preview(proposal)
    assert store.path.read_bytes() == original and not store.raw_store.get("session", "new").consolidated
    assert preview.after["memories"][0]["content"] == "New complete text."
    original_replace = long_term_store.os.replace

    def publish(source_path, destination):
        if destination == store.path:
            assert store.path.read_bytes() == original
            assert json.loads(open(source_path, encoding="utf-8").read())["memories"][0]["content"] == "New complete text."
        return original_replace(source_path, destination)

    monkeypatch.setattr(long_term_store.os, "replace", publish)
    store.apply(proposal)
    assert store.get(old.memory_id).content == "New complete text."


def test_concurrent_writers_do_not_lose_updates_and_identical_retries_create_one_memory(store):
    records = [raw(store, f"task-{index}") for index in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda record: store.apply(result(operation(record))), records))
    assert len(store.list_active()) == 4 and sum(item.applied_operations for item in results) == 4
    repeated = raw(store, "retry")
    with ThreadPoolExecutor(max_workers=4) as pool:
        retries = list(pool.map(lambda _: store.apply(result(operation(repeated))), range(8)))
    assert sum(item.applied_operations for item in retries) == 1 and len(store.list_active()) == 5


def test_competing_updates_with_same_expected_version_have_only_one_winner(store):
    old = seed(store)
    records = [raw(store, "first"), raw(store, "second")]

    def apply(record):
        try:
            return store.apply(result(operation(record, "UPDATE", old, content=record.task_id)))
        except LongTermMemoryConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(apply, records))
    assert sum(item is not None for item in outcomes) == 1
    updated = store.get(old.memory_id)
    assert updated.version == 2 and len(updated.sources) == 2
    assert sum(store.raw_store.get(record.session_id, record.task_id).consolidated for record in records) == 1


def test_invalidated_memory_cannot_be_silently_reactivated(store):
    old = seed(store)
    store.apply(result(operation(raw(store, "obsolete"), "INVALIDATE", old)))
    invalid = store.get(old.memory_id)
    with pytest.raises(LongTermMemoryError, match="active_target_required"):
        store.apply(result(operation(raw(store, "revive"), "UPDATE", invalid)))
    assert store.get(old.memory_id) == invalid


@pytest.mark.parametrize("corrupt", [
    lambda state: "{broken", lambda state: '{"duplicate":1,"duplicate":2}',
    lambda state: json.dumps({**state, "schema_version": 2}),
    lambda state: json.dumps({**state, "extra": True}),
    lambda state: json.dumps({**state, "processed_candidates": {}}),
    lambda state: json.dumps({**state, "updated_at": "not-a-date"}),
    lambda state: json.dumps({**state, "memories": [{**state["memories"][0], "sources": []}]}),
])
def test_corrupt_snapshot_is_not_silently_reset_or_overwritten(store, corrupt):
    seed(store)
    store.path.write_text(corrupt(store.read_snapshot()))
    before = store.path.read_bytes()
    for action in (store.read_snapshot, store.list_active, lambda: store.apply(result())):
        with pytest.raises(LongTermMemoryError):
            action()
        assert store.path.read_bytes() == before


@pytest.mark.parametrize("which", ["memory", "snapshot", "lock"])
def test_symlinks_are_never_followed_or_overwritten(store, tmp_path, which):
    record = raw(store)
    external = tmp_path / "external"
    if which == "memory":
        external.mkdir()
        store.directory.rename(tmp_path / "old-memory")
        store.directory.symlink_to(external, target_is_directory=True)
    else:
        external.write_text("external original")
        path = store.path if which == "snapshot" else store.directory / ".long-term.lock"
        path.symlink_to(external)
    with pytest.raises(LongTermMemoryError):
        store.apply(result(operation(record)))
    assert list(external.iterdir()) == [] if which == "memory" else external.read_text() == "external original"


def test_result_json_codec_reuses_current_debug_format_and_rejects_forged_properties(store):
    record = raw(store)
    original = result(operation(record))
    data = asdict(original)
    data["has_changes"] = True
    data["operations"][0]["resulting_version"] = 1
    data["operations"][0]["resulting_status"] = "active"
    assert consolidation_result_from_dict(data) == original
    data["operations"][0]["resulting_version"] = 99
    with pytest.raises(LongTermMemoryError, match="invalid_consolidation_result"):
        consolidation_result_from_dict(data)


def test_in_memory_simulation_uses_same_validator_without_writing(store):
    record = raw(store)
    original_files = sorted(store.directory.rglob("*"))
    preview = simulate_consolidation(result(operation(record)), [], [record])
    assert preview.before["memories"] == [] and len(preview.after["memories"]) == 1
    assert not store.path.exists() and sorted(store.directory.rglob("*")) == original_files
