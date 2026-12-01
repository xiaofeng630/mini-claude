"""Markdown projections from real JSON stores, without network or Agent calls."""

import re
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from repopilot.memory import index as index_module
from repopilot.context import estimate_tokens
from repopilot.memory.consolidator import ConsolidationOperation, ConsolidationResult, MemorySource
from repopilot.memory.extractor import ExtractionResult, MemoryCandidate
from repopilot.memory.index import MemoryIndex, MemoryIndexError
from repopilot.memory.long_term_store import LongTermMemoryError, LongTermMemoryStore


NOW = datetime(2026, 10, 27, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path):
    repo, home = tmp_path / "repo", tmp_path / "home"
    repo.mkdir()
    home.mkdir()
    return LongTermMemoryStore(repo, home=home)


def persist(store, task, content, status="user_stated", *, kind="ADD", target=None, result_status=None):
    record = store.raw_store.save("session", task, ExtractionResult("Task complete.", [
        MemoryCandidate(content, [f"{task}:event:1"], status),
    ]), extracted_at=NOW)
    source = MemorySource(f"{record.record_id}:candidate:0", "session", task,
                          record.extraction.candidates[0].evidence_ids, status, record.extracted_at)
    operation = ConsolidationOperation(
        kind, target.memory_id if target else None, target.version if target else None,
        [source.candidate_id], None if kind in {"INVALIDATE", "SKIP"} else content,
        None if kind in {"INVALIDATE", "SKIP"} else result_status or status, "Evidence-grounded project rule.",
        [*(target.sources if target else []), source],
    )
    applied = store.apply(ConsolidationResult([operation], NOW.isoformat()))
    return store.get(applied.operation_memory_ids[0])


def files(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}


def linked_paths(result):
    return [result.index_path.parent / name for name in re.findall(r"\]\(([^)]+\.md)\)", result.index_path.read_text())]


def test_empty_store_generates_small_index_without_creating_json_or_raw_records(store):
    index = MemoryIndex(store)
    assert not index.directory.exists()  # Construction is side-effect free.
    result = index.generate()
    assert result.memory_count == 0 and result.category_paths == {} and result.changed
    assert "暂无有效长期记忆" in result.index_path.read_text()
    assert not store.path.exists() and not store.raw_store.directory.exists()
    assert not MemoryIndex(store).generate().changed


def test_fixed_categories_preserve_full_body_identity_and_evidence_but_keep_index_short(store):
    cases = [
        ("architecture", "Architecture: isolate project storage.", "user_stated"),
        ("debugging", "Debugging: inspect command exit codes.", "verified"),
        ("preferences", "用户偏好：先给出简短结论。", "inferred"),
        ("conventions", "Naming convention: use snake_case for functions.", "unverified"),
        ("other", "Check the project's release notes before changes.", "verified"),
    ]
    memories = {topic: persist(store, topic, content + " Additional scoped detail." * 10, status)
                for topic, content, status in cases}
    before = store.path.read_bytes()
    result = MemoryIndex(store).generate()
    text = result.index_path.read_text()
    assert result.memory_count == 5 and result.changed and not result.cleanup_pending
    assert set(result.category_paths) == set(memories)
    assert set(linked_paths(result)) == set(result.category_paths.values())
    assert len(text.splitlines()) < 30 and len(text) < 2000
    for topic, memory in memories.items():
        assert memory.content not in text and memory.memory_id not in text
        path = result.category_paths[topic]
        assert path.parent == store.directory / "index"
        detail = path.read_text()
        assert memory.content in detail and memory.memory_id in detail
        assert '"version": 1' in detail and '"status": "active"' in detail
        assert f'"evidence_status": "{memory.evidence_status}"' in detail
        for source in memory.sources:
            assert source.candidate_id in detail and source.session_id in detail and source.task_id in detail
            assert source.extracted_at in detail and source.evidence_ids[0] in detail
        assert path.stat().st_mode & 0o777 == 0o600
    assert store.path.read_bytes() == before
    assert result.index_path.stat().st_mode & 0o777 == 0o600
    assert result.index_path.parent.stat().st_mode & 0o777 == 0o700


def test_repeat_generation_does_not_append_duplicate_content_or_rewrite_files(store, monkeypatch):
    memory = persist(store, "original", "Keep project configuration in JSON.")
    index = MemoryIndex(store)
    first = index.generate()
    before = files(index.directory)
    times = {path: path.stat().st_mtime_ns for path in index.directory.iterdir()}
    replace = Mock(wraps=index_module.os.replace)
    monkeypatch.setattr(index_module.os, "replace", replace)
    second = index.generate()
    assert not second.changed and second.category_paths == first.category_paths
    assert second.memory_count == 1 and files(index.directory) == before
    assert times == {path: path.stat().st_mtime_ns for path in index.directory.iterdir()}
    assert second.category_paths["other"].read_text().count(memory.content) == 1
    replace.assert_not_called()


@pytest.mark.parametrize("kind", ["MERGE", "UPDATE"])
def test_changed_memories_replace_old_projection_and_keep_historical_sources(store, kind):
    old = persist(store, "old", "Old project rule.")
    index = MemoryIndex(store)
    previous = index.generate()
    body = old.content + " Additional rule." if kind == "MERGE" else "New replacement rule."
    updated = persist(store, "new", body, kind=kind, target=old)
    result = index.generate()
    assert result.changed and result.memory_count == 1
    assert result.category_paths != previous.category_paths
    detail = result.category_paths["other"].read_text()
    assert detail.count(body) == 1 and '"version": 2' in detail
    assert updated.memory_id in detail
    assert all(source.candidate_id in detail for source in updated.sources)
    if kind == "UPDATE":
        assert old.content not in detail
    assert not any(path.exists() for path in previous.category_paths.values())
    assert set(index.directory.iterdir()) == {result.index_path, *result.category_paths.values()}


def test_added_memories_appear_once_and_invalidated_memories_disappear(store):
    old = persist(store, "old", "Obsolete project rule.")
    index = MemoryIndex(store)
    first = index.generate()
    kept = persist(store, "kept", "Keep this independent rule.", "verified")
    persist(store, "obsolete", "The old rule is no longer valid.", kind="INVALIDATE", target=old)
    result = index.generate()
    assert result.memory_count == 1 and set(result.category_paths) == {"other"}
    detail = result.category_paths["other"].read_text()
    assert kept.content in detail and old.content not in detail and old.memory_id not in detail
    assert not first.category_paths["other"].exists()
    # JSON still retains its invalidated audit entry.
    assert store.get(old.memory_id).status == "invalidated"


def test_invalidating_last_memory_cleans_all_old_category_files(store):
    old = persist(store, "old", "Old rule.")
    index = MemoryIndex(store)
    index.generate()
    persist(store, "obsolete", "Obsolete rule.", kind="INVALIDATE", target=old)
    result = index.generate()
    assert result.memory_count == 0 and result.category_paths == {}
    assert set(index.directory.iterdir()) == {result.index_path}


def test_evidence_status_change_preserves_topic_and_uncertainty_in_metadata(store):
    old = persist(store, "old", "This rule still needs verification.", "unverified")
    index = MemoryIndex(store)
    previous = index.generate()
    updated = persist(store, "new", "A scoped inference retaining uncertainty.", kind="UPDATE", target=old,
                      result_status="inferred")
    result = index.generate()
    assert set(result.category_paths) == {"other"}
    assert not previous.category_paths["other"].exists()
    assert updated.content in result.category_paths["other"].read_text()
    assert updated.evidence_status == "inferred"
    assert '"evidence_status": "inferred"' in result.category_paths["other"].read_text()


def test_skip_changes_no_generated_memory_files(store):
    old = persist(store, "old", "Keep the original rule.")
    index = MemoryIndex(store)
    index.generate()
    before = files(index.directory)
    persist(store, "duplicate", "A duplicate rule.", kind="SKIP", target=old)
    assert not index.generate().changed
    assert files(index.directory) == before


def test_project_isolation_even_when_repositories_have_same_basename(store, tmp_path):
    other_repo = tmp_path / "other" / "repo"
    other_repo.mkdir(parents=True)
    other = LongTermMemoryStore(other_repo, home=store.home)
    mine = persist(store, "mine", "Rule for first project.")
    theirs = persist(other, "theirs", "Rule for second project.")
    first, second = MemoryIndex(store).generate(), MemoryIndex(other).generate()
    assert first.index_path.parent != second.index_path.parent
    assert mine.content in next(iter(first.category_paths.values())).read_text()
    assert theirs.content not in next(iter(first.category_paths.values())).read_text()


def test_legacy_and_unrelated_files_are_untouched_and_raw_records_are_not_marked(store):
    store._directory(create=True)
    legacy = store.directory / "MEMORY.md"
    legacy.write_text("Historical user data. Do not touch.")
    raw = store.raw_store.save("unprocessed", "task", ExtractionResult("Summary only.", []), extracted_at=NOW)
    raw_path = store.raw_store.directory / f"{raw.record_id}.json"
    raw_before = raw_path.read_bytes()
    index = MemoryIndex(store)
    index.directory.mkdir()
    manual = index.directory / "notes.md"
    manual.write_text("User notes.")
    result = index.generate()
    assert legacy.read_text() == "Historical user data. Do not touch."
    assert manual.read_text() == "User notes." and not result.cleanup_pending
    assert raw_path.read_bytes() == raw_before and not store.raw_store.get("unprocessed", "task").consolidated


def test_bodies_and_ids_cannot_choose_paths_or_escape_markdown_fences(store):
    body = "Keep this literal text.\n```\n# injected heading\n```\n[link](../../outside.md)"
    persist(store, "../../task/with:characters", body)
    result = MemoryIndex(store).generate()
    path = result.category_paths["other"]
    assert re.fullmatch(r"other-[a-f0-9]{64}\.md", path.name)
    assert f"````text\n{body}\n````" in path.read_text()
    assert not (store.directory.parent / "outside.md").exists()


@pytest.mark.parametrize("destination", ["directory", "index", "category"])
def test_symlink_destinations_are_rejected_without_modifying_target(store, tmp_path, destination):
    persist(store, "rule", "Keep this project rule.")
    index = MemoryIndex(store)
    result = index.generate()
    outside = tmp_path / "outside"
    if destination == "directory":
        outside.mkdir()
        for path in index.directory.iterdir():
            path.unlink()
        index.directory.rmdir()
        index.directory.symlink_to(outside, target_is_directory=True)
    else:
        outside.write_text("Untouched target.")
        path = result.index_path if destination == "index" else result.category_paths["other"]
        path.unlink()
        path.symlink_to(outside)
    with pytest.raises(MemoryIndexError, match="unsafe_index"):
        index.generate()
    if outside.is_file():
        assert outside.read_text() == "Untouched target."
    else:
        assert list(outside.iterdir()) == []


def test_unmanaged_index_and_modified_category_are_not_overwritten(store):
    persist(store, "rule", "Keep the rule.")
    index = MemoryIndex(store)
    index.directory.mkdir()
    index.path.write_text("User-authored index.")
    with pytest.raises(MemoryIndexError, match="unmanaged_index_file"):
        index.generate()
    assert index.path.read_text() == "User-authored index."
    index.path.unlink()
    result = index.generate()
    path = result.category_paths["other"]
    path.write_text(path.read_text() + "Manual edit.")
    before = files(index.directory)
    with pytest.raises(MemoryIndexError, match="modified_category_file"):
        index.generate()
    assert files(index.directory) == before


def test_corrupt_json_does_not_replace_existing_markdown(store):
    persist(store, "rule", "Keep this project rule.")
    index = MemoryIndex(store)
    index.generate()
    before = files(index.directory)
    store.path.write_text("{broken JSON")
    with pytest.raises(LongTermMemoryError):
        index.generate()
    assert files(index.directory) == before


@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_prepublication_failure_preserves_old_index_and_categories(store, monkeypatch, failure):
    persist(store, "old", "Old project rule.")
    index = MemoryIndex(store)
    index.generate()
    before = files(index.directory)
    persist(store, "new", "New independently added project rule.", "verified")
    monkeypatch.setattr(index_module.os, failure, Mock(side_effect=OSError("injected write failure")))
    with pytest.raises(OSError, match="injected"):
        index.generate()
    assert files(index.directory) == before


def test_failure_while_writing_second_category_rolls_back_new_files(store, monkeypatch):
    persist(store, "old", "Old project rule.")
    index = MemoryIndex(store)
    index.generate()
    before = files(index.directory)
    persist(store, "verified", "Debugging: retry the isolated failing command.", "verified")
    persist(store, "inferred", "Architecture: keep storage behind a module boundary.", "inferred")
    original_link = index_module.os.link
    calls = 0

    def link(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("second category failed")
        original_link(source, destination)

    monkeypatch.setattr(index_module.os, "link", link)
    with pytest.raises(OSError, match="second category"):
        index.generate()
    assert calls == 2 and files(index.directory) == before


def test_failure_after_index_replace_keeps_new_links_valid_and_retry_cleans_obsolete_files(store, monkeypatch):
    old = persist(store, "old", "Old rule.")
    index = MemoryIndex(store)
    first = index.generate()
    persist(store, "new", "Replacement rule.", kind="UPDATE", target=old)
    original_sync = index._sync_directory
    sync_calls = 0

    def sync():
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 2:
            raise OSError("post-publication sync failure")
        original_sync()

    monkeypatch.setattr(index, "_sync_directory", sync)
    with pytest.raises(OSError, match="post-publication"):
        index.generate()
    assert all(path.exists() and "Replacement rule." in path.read_text() for path in linked_paths(first))
    monkeypatch.setattr(index, "_sync_directory", original_sync)
    result = index.generate()
    assert not result.changed and not result.cleanup_pending
    assert not first.category_paths["other"].exists()
    assert set(index.directory.iterdir()) == {result.index_path, *result.category_paths.values()}


def test_cleanup_failure_is_reported_and_retried_without_damaging_current_view(store, monkeypatch):
    old = persist(store, "old", "Old rule.")
    index = MemoryIndex(store)
    previous = index.generate()
    obsolete = previous.category_paths["other"]
    persist(store, "new", "Replacement rule.", kind="UPDATE", target=old)
    original_unlink = Path.unlink

    def unlink(path, *args, **kwargs):
        if path == obsolete:
            raise OSError("cleanup failed")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    result = index.generate()
    assert result.cleanup_pending == [obsolete]
    assert all(path.exists() for path in linked_paths(result))
    monkeypatch.setattr(Path, "unlink", original_unlink)
    assert not index.generate().cleanup_pending and not obsolete.exists()


def test_unmanaged_files_with_generated_looking_names_are_preserved(store):
    index = MemoryIndex(store)
    index.generate()
    manual = index.directory / ("verified-" + "a" * 64 + ".md")
    manual.write_text("User's unrelated file.")
    result = index.generate()
    assert result.cleanup_pending == [manual] and manual.read_text() == "User's unrelated file."


@pytest.mark.parametrize(("content", "topic"), [
    ("项目架构：存储与模型调用之间保持模块边界。", "architecture"),
    ("ROOT CAUSE: command output parsing assumed a newline.", "debugging"),
    ("用户更喜欢中文回答。", "preferences"),
    ("编码规范：变量采用 snake_case。", "conventions"),
    ("No established topic can be determined here.", "other"),
    ("Architecture and naming conventions both affect these changes.", "other"),
    ("The debugger cache belongs to another tool.", "other"),
])
def test_conservative_content_classification_and_ambiguous_fallback(store, content, topic):
    persist(store, "rule", content)
    assert set(MemoryIndex(store).generate().category_paths) == {topic}


def test_same_topic_groups_all_evidence_statuses_and_ignores_source_labels(store):
    for status in ("user_stated", "verified", "inferred", "unverified"):
        persist(store, status, "Architecture: keep module dependencies explicit.", status)
    persist(store, "debugging-architecture", "This item has no clear topic.")
    result = MemoryIndex(store).generate()
    assert set(result.category_paths) == {"architecture", "other"}
    detail = result.category_paths["architecture"].read_text()
    assert detail.count("## 记忆\n") == 4
    for status in ("user_stated", "verified", "inferred", "unverified"):
        assert f'"evidence_status": "{status}"' in detail


def test_content_update_moves_topic_and_replaces_index_clue(store):
    old = persist(store, "old", "Architecture: use the project facade.")
    index = MemoryIndex(store)
    previous = index.generate()
    new = persist(store, "new", "Debugging: inspect the subprocess exit code.", kind="UPDATE", target=old)
    result = index.generate()
    assert set(result.category_paths) == {"debugging"}
    assert not previous.category_paths["architecture"].exists()
    assert "project facade" not in result.index_path.read_text()
    assert "subprocess exit code" in result.index_path.read_text()
    assert new.content in result.category_paths["debugging"].read_text()


def test_index_clues_are_bounded_literal_excerpts_escaped_and_stable(store):
    prefixes = {
        "architecture": "Architecture: ", "debugging": "Debugging: ",
        "preferences": "User preference: ", "conventions": "Naming convention: ", "other": "General information: ",
    }
    for topic, prefix in prefixes.items():
        for number in range(4):
            body = prefix + str(number) + " <tag>[click](../../outside.md) `code`\n" + " scoped detail" * 60
            persist(store, f"{topic}-{number}", body, "inferred")
    index = MemoryIndex(store)
    first = index.generate()
    text = first.index_path.read_text()
    clues = [line.split("：", 1)[1] for line in text.splitlines() if "内容线索（原文片段）" in line]
    assert len(clues) == 5
    assert all(len(clue) <= 121 for clue in clues)  # Two <=60-character excerpts and a separator.
    assert len(text) < 2000 and text.count("…") == 10
    assert "<tag>" not in text and "[click](../../outside.md)" not in text
    assert "&lt;tag&gt;" in text and "\\[click\\]" in text
    assert "scoped detail" not in text
    assert not index.generate().changed and first.index_path.read_text() == text


def test_update_displays_complete_current_rules_beyond_old_clue_prefix(store):
    intro = "在 visionflow-ai 项目中，用户要求遵循以下长期个人开发偏好且无需后续重复提醒："
    old_body = intro + "(1) 所有新功能的测试函数名称必须使用 test_case_ 前缀；(2) 所有用户可见的错误信息必须以 ERR: 开头。"
    new_body = intro + ("(1) 所有新功能的测试函数名称必须使用 test_feature_ 前缀；"
                        "(2) 所有用户可见的错误信息必须以 ERR: 开头；"
                        "(3) 所有新功能开发完成后必须运行完整测试。"
                        "用户明确要求不将这些偏好写入项目源码、README、配置文件或测试说明中。")
    assert "test_feature_" not in new_body[:60]
    old = persist(store, "old", old_body)
    index = MemoryIndex(store)
    first = index.generate()
    assert "test_case_" in first.index_path.read_text()
    updated = persist(store, "update", new_body, kind="UPDATE", target=old)
    json_before = store.path.read_bytes()
    result = index.generate()
    text = result.index_path.read_text()
    assert "当前规则摘要" in text and "test_feature_ 前缀" in text
    assert "ERR: 开头" in text and "完成后必须运行完整测试" in text
    assert "不将这些偏好写入项目源码、README、配置文件或测试说明中" in text
    assert "在 visionflow-ai 项目中" in text and "test_case_" not in text
    assert "用户要求遵循以下" not in text  # Only reporting boilerplate is compacted.
    assert updated.memory_id == old.memory_id and updated.version == 2
    assert all(not path.exists() for path in first.category_paths.values())
    assert new_body in next(iter(result.category_paths.values())).read_text()
    assert store.path.read_bytes() == json_before
    assert not index.generate().changed and index.path.read_text() == text


def test_rule_summary_keeps_conditions_exceptions_negation_and_literal_code(store):
    body = ("用户偏好：仅对该项目新增测试，名称必须使用 test_feature_ 前缀（旧的 test_case_ 不再适用于新增测试）；"
            "已有测试不改名。仅在兼容 Python 3.10 时启用；否则保持原行为。错误前缀必须精确为 `ERR: `，"
            '缩进字符串为 "    "。')
    memory = persist(store, "policy", body)
    result = MemoryIndex(store).generate()
    assert memory.content in result.index_path.read_text()
    assert "…" not in result.index_path.read_text()
    persist(store, "obsolete", "用户撤销该偏好。", kind="INVALIDATE", target=memory)
    text = MemoryIndex(store).generate().index_path.read_text()
    assert "test_feature_" not in text and "test_case_" not in text and "当前规则摘要" not in text


def test_all_short_rules_in_same_topic_can_be_visible_not_only_first_two(store):
    bodies = [f"用户偏好：该项目所有后续任务必须遵守约束 RULE_{number}，且仅适用于当前项目。" for number in range(4)]
    for number, body in enumerate(bodies):
        persist(store, f"rule-{number}", body)
    result = MemoryIndex(store).generate()
    assert all(body in result.index_path.read_text() for body in bodies)
    assert "未完整展示" not in result.index_path.read_text()


@pytest.mark.parametrize("body", [
    "开发规范：函数与变量采用 snake_case，后续开发继续遵守。",
    "个人开发习惯：仅对新增测试使用 test_feature_ 前缀。",
    "Project constraint: API routes use /api/v1 for this project.",
    "Coding standard: use snake_case for function names in this project.",
])
def test_explicit_preference_convention_and_constraint_labels_show_complete_rules(store, body):
    persist(store, "rule", body)
    text = MemoryIndex(store).generate().index_path.read_text()
    assert "当前规则摘要" in text and body in text


@pytest.mark.parametrize("status", ["inferred", "unverified"])
def test_uncertain_policies_are_clues_not_promoted_to_current_rules(store, status):
    persist(store, "uncertain", "用户偏好：可能要求新增测试使用 test_feature_ 前缀，仍需确认。", status)
    text = MemoryIndex(store).generate().index_path.read_text()
    assert "当前规则摘要" not in text and "内容线索（原文片段）" in text
    assert "用户明确要求" not in text and "已验证约定" not in text


def test_history_and_debugging_stay_in_detail_while_current_constraint_is_visible(store):
    history = "Debugging: a historical bug in test_case_ discovery was fixed. " + "Detailed original trace. " * 50
    persist(store, "history", history, "verified")
    rule = "项目约束：调试日志不得包含用户密码，必须使用脱敏值。"
    persist(store, "constraint", rule, "verified")
    result = MemoryIndex(store).generate()
    text = result.index_path.read_text()
    assert rule in text and "已验证约定" in text
    assert history not in text and "Detailed original trace" not in text
    assert "内容线索（原文片段）" in text
    assert any(history in path.read_text() for path in result.category_paths.values())


def test_budget_prioritizes_updated_user_rules_and_defers_whole_rules(store):
    for number in range(16):
        body = (f"用户偏好：在该项目的后续任务中，新增功能 RULE_{number:02} 必须先验证公共接口兼容性，"
                "然后运行完整测试，只有全部通过才可提交；不修改既有函数的签名或默认行为。")
        persist(store, f"rule-{number}", body)
    old = persist(store, "old-priority", "用户偏好：该项目的测试必须使用 test_case_ 前缀。")
    current = "用户偏好：该项目新增功能的测试必须使用 test_feature_ 前缀，且必须保持所有旧测试的名称不变。"
    persist(store, "new-priority", current, kind="UPDATE", target=old)
    verified = "User preference: " + "Verified constraint for later tasks must preserve the existing public behavior. " * 4
    persist(store, "verified", verified, "verified")
    index = MemoryIndex(store, max_index_tokens=700)
    result = index.generate()
    text = result.index_path.read_text()
    assert current in text and "test_case_" not in text and verified not in text
    assert "未完整展示" in text and "执行相关任务前须先读取" in text
    assert "内容线索（原文片段）" not in text and "…" not in text
    assert estimate_tokens([{"role": "user", "content": text}]) <= 700
    assert all(path.exists() for path in linked_paths(result))
    for memory in store.list_active():
        if memory.content not in text:
            assert any(memory.content in path.read_text() for path in result.category_paths.values())
    assert not index.generate().changed and index.path.read_text() == text


def test_oversized_rule_is_not_shortened_into_a_partial_directive(store):
    body = "用户偏好：" + "所有后续工作仅在该项目的兼容环境下执行，必须保留原有约束；" * 18 + "测试名称必须使用 test_feature_。"
    memory = persist(store, "large-rule", body)
    result = MemoryIndex(store).generate()
    text = result.index_path.read_text()
    assert "未完整展示" in text and "须先读取" in text
    assert "当前规则摘要" not in text and "内容线索（原文片段）" not in text
    assert "所有后续工作" not in text and "…" not in text
    assert memory.content in next(iter(result.category_paths.values())).read_text()


def test_small_budget_fails_before_publication_and_does_not_damage_previous_view(store):
    persist(store, "rule", "用户偏好：该项目新增测试必须使用 test_feature_ 前缀。")
    index = MemoryIndex(store)
    index.generate()
    before = files(index.directory)
    json_before = store.path.read_bytes()
    with pytest.raises(MemoryIndexError, match="index_budget_too_small"):
        MemoryIndex(store, max_index_tokens=10).generate()
    assert files(index.directory) == before and store.path.read_bytes() == json_before


def test_generated_default_budget_remains_compatible_with_existing_loader(store, monkeypatch):
    from repopilot.memory.loading import DEFAULT_INDEX_TOKENS, load_memory_index

    for number in range(16):
        persist(store, f"policy-{number}", f"用户偏好：后续开发必须遵守约束 RULE_{number}，仅对当前项目生效，且必须执行验证。")
    monkeypatch.setattr(Path, "home", lambda: store.home)
    result = MemoryIndex(store).generate()
    message = load_memory_index(store.repo)
    assert message is not None and estimate_tokens([message]) <= DEFAULT_INDEX_TOKENS
    assert estimate_tokens([{"role": "user", "content": result.index_path.read_text()}]) <= 1400


def test_rule_quoting_preserves_literal_text_without_breaking_index_structure(store):
    body = "用户偏好：文档例子必须保留以下原文：\n```\n# Literal heading\n```\n[link](../../outside.md)"
    persist(store, "quoted", body)
    text = MemoryIndex(store).generate().index_path.read_text()
    assert f"````text\n{body}\n````" in text
    assert not (store.directory.parent / "outside.md").exists()


@pytest.mark.parametrize("budget", [0, -1, True, "1400"])
def test_invalid_index_budget_is_rejected_without_creating_files(store, budget):
    with pytest.raises(ValueError, match="max_index_tokens"):
        MemoryIndex(store, max_index_tokens=budget)
    assert not (store.directory / "index").exists()


def test_previous_evidence_based_projections_are_cleaned_only_after_new_index_commits(store, monkeypatch):
    persist(store, "rule", "Architecture: isolate the storage layer.")
    index = MemoryIndex(store)
    index.directory.mkdir()
    old_path = index.directory / ("user_stated-" + "b" * 64 + ".md")
    old_path.write_text(index_module._MARKER + "# 用户明确说明\nOld generated body.\n")
    old_index = index_module._MARKER + f"# 长期记忆索引\n[用户明确说明]({old_path.name})\n"
    index.path.write_text(old_index)
    before_json = store.path.read_bytes()
    original_replace = index_module.os.replace

    def replace(source, destination):
        assert old_path.exists() and index.path.read_text() == old_index
        original_replace(source, destination)

    monkeypatch.setattr(index_module.os, "replace", replace)
    result = index.generate()
    assert set(result.category_paths) == {"architecture"} and not old_path.exists()
    assert old_path.name not in result.index_path.read_text()
    assert store.path.read_bytes() == before_json
