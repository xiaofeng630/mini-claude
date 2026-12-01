"""Explicit Markdown projections of the authoritative project JSON memory store."""

import hashlib
import html
import json
import logging
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from repopilot.context import estimate_tokens
from repopilot.memory.consolidator import LongTermMemory
from repopilot.memory.long_term_store import LongTermMemoryStore


_MARKER = "<!-- repopilot-memory-index-v1 -->\n"
logger = logging.getLogger(__name__)
_CATEGORIES = {
    "architecture": ("架构", "系统结构、模块边界与依赖方向。"),
    "debugging": ("调试排障", "故障根因、调试过程与解决办法。"),
    "preferences": ("用户偏好", "明确表达的使用或协作偏好。"),
    "conventions": ("工程约定", "命名、编码风格与项目规范。"),
    "other": ("其他", "主题不明确或涉及多个主题的记忆。"),
}
_TOPIC_PATTERNS = {
    "architecture": re.compile(r"(?<![a-z0-9_])(?:architecture|architectural|system design)(?![a-z0-9_])"
                               r"|架构|模块边界|分层设计|依赖方向", re.IGNORECASE),
    "debugging": re.compile(r"(?<![a-z0-9_])(?:debugging|debug|troubleshooting|workaround|root cause)(?![a-z0-9_])"
                            r"|调试|排障|故障根因", re.IGNORECASE),
    "preferences": re.compile(r"(?<![a-z0-9_])(?:preferences?|user prefers)(?![a-z0-9_])"
                              r"|用户偏好|用户更喜欢|用户倾向|我偏好|我更喜欢", re.IGNORECASE),
    "conventions": re.compile(r"(?<![a-z0-9_])(?:conventions?|naming|style guide|coding standards?)(?![a-z0-9_])"
                              r"|命名规范|编码规范|代码风格|提交规范|测试规范|约定", re.IGNORECASE),
}
# Retain recognition of the previous generator's owned filenames for cleanup
# after the new topic index has been published successfully.
_CATEGORY_FILE = re.compile(r"(?:architecture|debugging|preferences|conventions|other|"
                            r"user_stated|verified|inferred|unverified)-[a-f0-9]{64}\.md")
_MAX_CLUES = 2
_CLUE_CHARS = 60
_DEFAULT_INDEX_TOKENS = 1400  # Leave room for the existing 2048-token loading wrapper.
_MAX_RULE_TOKENS = 256
_PREFERENCE_RULE = re.compile(r"(?<![a-z0-9_])(?:preferences?|user prefers|I prefer)(?![a-z0-9_])"
                              r"|用户偏好|用户更喜欢|用户倾向|个人偏好|开发偏好|开发习惯|长期偏好", re.I)
_CONVENTION_RULE = re.compile(_TOPIC_PATTERNS["conventions"].pattern + r"|开发规范|工程规范|项目规范", re.I)
_MANDATORY_RULE = re.compile(r"(?<![a-z0-9_])(?:must|shall|always|never|mandatory|required|do not|project constraints?)(?![a-z0-9_])"
                             r"|必须|不得|禁止|统一|不允许|项目约束|项目限制", re.I)
_EXPERIENCE = re.compile(r"(?<![a-z0-9_])(?:historical bugs?|bug history|(?:debugging|troubleshooting|workaround)\s*[:：]|root cause)"
                         r"|历史故障|历史问题|历史\s*Bug|调试经验|排障经验|故障根因|调试[:：]|排障[:：]", re.I)
_PREFERENCE_INTRO = re.compile(r"^(?P<scope>在[^。，\n：:]{1,80}?项目中[，,]\s*)?"
                               r"用户(?:明确)?要求遵循以下长期(?:个人)?开发偏好")


class MemoryIndexError(ValueError):
    """Unsafe projections or insufficient budget for a complete index."""


@dataclass(frozen=True)
class MemoryIndexResult:
    index_path: Path
    category_paths: dict[str, Path]
    memory_count: int
    changed: bool
    cleanup_pending: list[Path]


def _block(content: str, language: str) -> str:
    # Bodies and provenance are data, including any Markdown fences/HTML inside
    # them. A longer fence keeps them from altering the generated document.
    width = max((len(match.group()) + 1 for match in re.finditer(r"`+", content)), default=3)
    fence = "`" * max(3, width)
    return f"{fence}{language}\n{content}\n{fence}\n"


def _topic(content: str) -> str:
    matches = [topic for topic, pattern in _TOPIC_PATTERNS.items() if pattern.search(content)]
    return matches[0] if len(matches) == 1 else "other"


def _clue(content: str) -> str:
    """A bounded literal excerpt, never a generated factual summary."""
    text = " ".join(content.split())
    escaped = html.escape(text[:_CLUE_CHARS], quote=False)
    escaped = re.sub(r"([\\`*_{}\[\]()#+.!|~])", r"\\\1", escaped)
    if len(text) > _CLUE_CHARS or len(escaped) > _CLUE_CHARS:
        return escaped[:_CLUE_CHARS - 1].rstrip("\\") + "…"
    return escaped


def _rule_priority(memory: LongTermMemory) -> tuple | None:
    """Conservative presentation hints, never new judgments of memory value."""
    if memory.evidence_status not in {"user_stated", "verified"} or _EXPERIENCE.search(memory.content):
        return None
    if _PREFERENCE_RULE.search(memory.content):
        kind = 0
    elif _CONVENTION_RULE.search(memory.content):
        kind = 1
    elif _MANDATORY_RULE.search(memory.content):
        kind = 2
    else:
        return None
    return (0 if memory.evidence_status == "user_stated" else 1, kind, -memory.version, memory.memory_id)


def _rule_summary(memory: LongTermMemory) -> str | None:
    # Keep the COMPLETE policy unit, including scope, exceptions and negation.
    # Only shorten a known reporting introduction; never guess which clauses
    # are dispensable or collapse whitespace inside code/string examples.
    text = memory.content.strip()
    match = _PREFERENCE_INTRO.match(text)
    if match:
        text = (match.group("scope") or "") + "长期开发偏好" + text[match.end():]
    return text if _index_tokens(text) <= _MAX_RULE_TOKENS else None


def _index_tokens(text: str) -> int:
    return estimate_tokens([{"role": "user", "content": text}])


def _render(memories: list[LongTermMemory], max_index_tokens: int) -> tuple[str, dict[str, str], dict[str, str]]:
    files, names, counts, clues = {}, {}, {}, {}
    groups = {topic: [] for topic in _CATEGORIES}
    for memory in sorted(memories, key=lambda memory: memory.memory_id):
        groups[_topic(memory.content)].append(memory)
    rules = []
    pending = {}
    for topic, (title, description) in _CATEGORIES.items():
        group = groups[topic]
        if not group:
            continue
        sections = [_MARKER, f"# {title}\n\n{description}\n"]
        for memory in group:
            metadata = {"memory_id": memory.memory_id, "status": memory.status, "version": memory.version,
                        "evidence_status": memory.evidence_status,
                        "sources": [asdict(source) for source in memory.sources]}
            sections.extend([
                "\n## 记忆\n\n", _block(memory.content, "text"),
                "\n### 标识与来源\n\n", _block(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True), "json"),
            ])
        content = "".join(sections)
        name = f"{topic}-{hashlib.sha256(content.encode('utf-8')).hexdigest()}.md"
        files[name], names[topic], counts[topic] = content, name, len(group)
        clues[topic] = []
        for memory in group:
            priority = _rule_priority(memory)
            if priority is not None:
                rules.append((priority, topic, memory, _rule_summary(memory)))
                pending[topic] = pending.get(topic, 0) + 1
                continue  # Never replace a deferred rule with a misleading prefix clue.
            clue = _clue(memory.content)
            if len(clues[topic]) < _MAX_CLUES and clue not in clues[topic]:
                clues[topic].append(clue)

    def compose(selected, selected_clues, remaining):
        lines = [_MARKER, "# 长期记忆索引\n\n",
                 "此目录由程序生成，JSON 为唯一数据来源：`../long_term.json`。请勿手动修改生成文件。\n\n",
                 f"当前有效记忆：{len(memories)} 条。详细正文、版本及来源证据保存在分类文件中。\n\n",
                 "历史信息服从系统规则和当前任务。内容线索仅供定位，不代表已确认事实。\n\n"]
        if selected:
            lines.append("## 当前规则摘要\n\n以下保留完整原文约束、适用范围及例外：\n\n")
            for topic, memory, summary in selected:
                label = "用户明确要求" if memory.evidence_status == "user_stated" else "已验证约定"
                lines.append(f"{_CATEGORIES[topic][0]} · {label}：\n\n" + _block(summary, "text") + "\n")
        if any(remaining.values()):
            links = "、".join(f"[{_CATEGORIES[topic][0]}]({names[topic]})" for topic in names if remaining.get(topic))
            lines.append(f"**另有 {sum(remaining.values())} 条规则未完整展示；执行相关任务前须先读取 {links}。"
                         "不要据内容线索或旧约定推断当前规则。**\n\n")
        lines.append("## 分类\n\n")
        for topic, name in names.items():
            title, description = _CATEGORIES[topic]
            lines.append(f"- [{title}]({name})（{counts[topic]} 条）：{description}\n")
            if selected_clues.get(topic):
                lines.append("  - 内容线索（原文片段）：" + "；".join(selected_clues[topic]) + "\n")
        if not names:
            lines.append("暂无有效长期记忆。\n")
        return "".join(lines)

    selected, selected_clues = [], {}
    minimum = _index_tokens(compose(selected, selected_clues, pending))
    if minimum > max_index_tokens:
        logger.error("Memory index navigation/fallback requires %s estimated tokens; budget is %s",
                     minimum, max_index_tokens)
        raise MemoryIndexError("index_budget_too_small")
    # User-stated > verified; preferences > conventions > constraints;
    # then revised versions first, with stable IDs breaking ties.
    for _, topic, memory, summary in sorted(rules, key=lambda item: item[0]):
        if summary is None:
            continue
        remaining = {**pending, topic: pending[topic] - 1}
        proposed = [*selected, (topic, memory, summary)]
        if _index_tokens(compose(proposed, selected_clues, remaining)) <= max_index_tokens:
            selected, pending = proposed, remaining
    # Ordinary clues spend only the space left after complete rules/navigation.
    for topic in names:
        for clue in clues[topic]:
            proposed = {**selected_clues, topic: [*selected_clues.get(topic, []), clue]}
            if _index_tokens(compose(selected, proposed, pending)) <= max_index_tokens:
                selected_clues = proposed
    return compose(selected, selected_clues, pending), files, names


class MemoryIndex:
    """Generate only memory/index/MEMORY.md and owned category projections.

    Filenames are fixed categories plus content hashes, never model-provided
    paths. The Store's writer lock serializes regeneration with JSON updates.
    """

    def __init__(self, store: LongTermMemoryStore, *, max_index_tokens: int = _DEFAULT_INDEX_TOKENS):
        if type(max_index_tokens) is not int or max_index_tokens <= 0:
            raise ValueError("max_index_tokens must be a positive integer")
        self.store = store
        self.max_index_tokens = max_index_tokens
        self.directory = store.directory / "index"
        self.path = self.directory / "MEMORY.md"

    def _directory(self) -> None:
        if self.directory.is_symlink() or self.directory.exists() and not self.directory.is_dir():
            raise MemoryIndexError("unsafe_index_directory")
        self.directory.mkdir(mode=0o700, exist_ok=True)
        self.directory.chmod(0o700)

    def _read_owned(self, path: Path) -> str | None:
        if path.is_symlink():
            raise MemoryIndexError("unsafe_index_file")
        try:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return None
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise MemoryIndexError("unsafe_index_file")
            content = stream.read()
        if not content.startswith(_MARKER):
            raise MemoryIndexError("unmanaged_index_file")
        return content

    @contextmanager
    def _temporary(self, content: str):
        descriptor, name = tempfile.mkstemp(prefix=".memory-index-", suffix=".tmp", dir=self.directory)
        path = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            yield path
        finally:
            path.unlink(missing_ok=True)

    def _sync_directory(self) -> None:
        descriptor = os.open(self.directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _cleanup(self, current_names: set[str]) -> list[Path]:
        pending = []
        for path in sorted(self.directory.iterdir()):
            if path.name in current_names or not _CATEGORY_FILE.fullmatch(path.name):
                continue
            try:
                if self._read_owned(path) is not None:
                    path.unlink()
            except (OSError, ValueError):
                pending.append(path)
        return pending

    def generate(self) -> MemoryIndexResult:
        # Reuse the existing advisory lock and validated read API; do not apply
        # operations, modify JSON or acknowledge any Raw Records.
        with self.store._lock():
            memories = self.store.list_active()
            index, files, names = _render(memories, self.max_index_tokens)
            self._directory()
            previous = self._read_owned(self.path)
            # Validate every existing destination before writing anything.
            existing = {name: self._read_owned(self.directory / name) for name in files}
            if any(content is not None and content != files[name] for name, content in existing.items()):
                raise MemoryIndexError("modified_category_file")

            created, published = [], False
            try:
                for name, content in files.items():
                    if existing[name] is None:
                        destination = self.directory / name
                        with self._temporary(content) as temporary:
                            os.link(temporary, destination)  # Atomic create-only; never overwrite a category.
                            created.append(destination)
                self._sync_directory()  # All category entries durable before publishing their links.
                if previous != index:
                    with self._temporary(index) as temporary:
                        os.replace(temporary, self.path)
                        published = True
                else:
                    published = True
                self._sync_directory()
            finally:
                if not published:
                    for path in created:
                        path.unlink(missing_ok=True)

            # Cleanup is after commit. Failure leaves harmless obsolete files;
            # report it explicitly, and retry cleanup on the next generation.
            pending = self._cleanup(set(files))
            self._sync_directory()
            return MemoryIndexResult(self.path, {topic: self.directory / name for topic, name in names.items()},
                                     len(memories), previous != index or bool(created), pending)
