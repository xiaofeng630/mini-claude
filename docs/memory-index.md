# Memory Index V1

`repopilot.memory.index.MemoryIndex` 显式将当前项目的有效长期记忆导出为 Markdown。JSON Store 仍是唯一数据来源；本模块不执行整合操作、不修改 JSON 或 Raw Record，不接入 Agent Loop、上下文构建或任何自动读取机制。

```python
from pathlib import Path

from repopilot.memory.index import MemoryIndex
from repopilot.memory.long_term_store import LongTermMemoryStore

store = LongTermMemoryStore(Path("/path/to/project"))
result = MemoryIndex(store, max_index_tokens=1400).generate()
print(result.index_path)
print(result.category_paths)
print(result.memory_count, result.changed, result.cleanup_pending)
```

## 文件结构

```text
~/.repopilot/projects/<project-id>/memory/
├── long_term.json                 # 原有权威数据，不修改
├── raw/                           # 原有提取记录，不修改
└── index/                         # 本模块专属导出目录
    ├── MEMORY.md
    ├── architecture-<sha256>.md    # 只生成非空分类
    ├── debugging-<sha256>.md
    ├── preferences-<sha256>.md
    ├── conventions-<sha256>.md
    └── other-<sha256>.md
```

不覆盖 `memory/MEMORY.md` 或旧版记忆文件，也不读取旧版记忆。路径和文件名完全由程序控制；正文中的记忆 ID、任务 ID 或路径字符串不参与路径拼接。

## 索引和分类规则

- 复用 Store 的 `list_active()`，只处理当前项目的 active 记忆。不会导出 invalidated 记忆；不会删除其 JSON 审计记录。
- 现有数据没有主题字段，因此只用正文中的明确线索作保守主题分类，不检查证据状态或来源 ID。`architecture` 对应 architecture、system design、架构、模块边界等；`debugging` 对应 debugging、root cause、workaround、调试、排障等；`preferences` 对应 preference、user prefers、用户偏好、用户更喜欢等；`conventions` 对应 convention、naming、coding standard、命名规范、编码规范等。英文匹配不区分大小写，并避免在其他单词或代码标识符内部匹配。
- 只有命中唯一主题才归类；无明确线索或同时涉及多个主题时放入 `other`，不以任意优先级猜测。不更改正文、证据状态或适用范围；同一文件可以包含各种证据状态。
- `MEMORY.md` 包含数据来源、有效数量、当前规则摘要、最多五项主题说明及相对文件链接。索引不会将所有分类文件的正文一起复制进来。
- 只从 `user_stated` 或 `verified` 的有效记忆中，用明确的偏好、命名/编码约定、must/必须/不得/统一/项目约束等固定线索识别规则展示候选。明确标记为历史 Bug、调试经验、root cause 等的条目保留为详细经验。`inferred`/`unverified` 不升级为当前规则；证据状态依然在详细文件中完整保留。这些规则只决定展示方式，不重新判断记忆价值或修改 Store 数据。
- 规则摘要采用完整、可执行的原文规则单元，仅压缩已知的报告式引导语，保留项目范围、条件、例外、否定、代码标识符及字符串中的空白。不会用前 N 个字符充当规则，也不猜测可以删掉哪些后续约束。单条超过 256 个估算 Token 时，不生成不完整摘要，而是整条留在分类文件中。规则使用安全长度的代码围栏作为引用数据展示。
- 历史经验和其他信息仍为每类最多两段不同的原文开头线索，按记忆 ID 稳定选取；每段经空白折叠和 Markdown/HTML 转义后最多 60 个字符，截断以 `…` 标记。线索只用于定位，不能替代完整规则或证据；未展示的详细信息仍保存在分类文件中。
- 分类文件按稳定 `memory_id` 排序，包含全文、ID、状态、版本、证据状态及完整来源证据。正文和元数据使用长度足够的代码围栏，避免原文中的 Markdown 改变文件结构。
- 分类文件名使用完整文件内容的 SHA-256。相同输入生成相同路径和内容，重复执行不追加、不重复写入。ADD/MERGE/UPDATE/INVALIDATE 在 JSON 中成功后，下次显式生成会反映变化。SKIP 不会增加记忆内容。分类变空时移除旧的分类文件和索引链接。

## 预算与降级

默认 `max_index_tokens=1400`，使用现有 `context.estimate_tokens` 度量完整 Markdown 的消息表示，包含标题、代码围栏、分类路径、提示及转义开销。为现有 Loading 默认 2048 Token 的完整上下文包装留出余量；Loading 自身的路径、字节数、上下文预算检查继续保留，不改变加载逻辑。调用者可设置正整数预算；估算不是供应商精确 Token 数。

先预留所有分类导航和必要的安全降级提示，再按以下确定性顺序尝试放入完整规则：用户明确表达优先于工具验证；同证据等级下，偏好优先于工程约定，再到项目约束；同类先展示较高版本，最后按稳定 ID 排序。无法整体容纳的规则不会被字符截断，也不会退回为可能误导的正文前缀。随后，普通线索只使用剩余空间。

未完整展示的规则数量及其分类文件链接会直接写入索引，明确提示相关任务执行前先读取详情，不要据线索或旧约定推断当前规则。若连分类导航和降级提示都无法容纳，生成抛出 `MemoryIndexError("index_budget_too_small")` 并记录预算诊断，在发布前停止，保持之前的完整视图不受损。它不会静默宣称生成成功。过长、含混或不符合固定模式的记忆不保证自动摘要，仍需要按链接读取；本阶段不引入语义模型或自由改写。

## 发布与失败恢复

使用现有 Store 的 POSIX writer lock，在一次快照上串行生成，并与 JSON 写入互斥；不增加 Store 的公共接口或修改整合逻辑。此锁会按原有机制创建缺失的项目目录及锁文件。构造 `MemoryIndex` 本身不创建目录。

先校验已有目标文件，再将新分类文件写入同目录临时文件，flush/fsync 后以 create-only 方式发布。新分类全部可用并同步目录后，才原子替换 `MEMORY.md`；已有分类文件不会原地覆盖。目录权限为 0700，新文件为 0600，符号链接和非普通/硬链接目标会被拒绝；未知的手写索引不会被覆盖。

替换索引前失败，会清理本次新文件并保留旧索引及其分类内容。替换后同步失败时，完整的新视图可能已经可见，调用者应重试，而不是假定回滚。索引发布成功后，再删除不再引用且带有本模块标记、符合固定命名规则的旧分类文件。清理失败在 `cleanup_pending` 中返回，下次生成重试，不影响当前索引的链接。

从旧的证据分类版本升级时，也在新索引发布后清理本模块生成的 `user_stated/verified/inferred/unverified-<sha256>.md`。不改 JSON，不触碰导出目录外的历史记忆，也不会删除没有生成标记的用户文件。

进程被直接终止可能留下不再被索引引用的分类文件或临时文件；下次生成会清理旧的已发布分类文件，崩溃遗留的 `.tmp` 文件不参与读取，也不批量删除。未发生变化时，`changed=False`，但仍可能完成上次失败的清理。

分类文件是派生视图，不支持手动编辑后写回 JSON。当前索引只做确定性的规则摘录和内容线索，没有 LLM 语义摘要、关键词检索、Embedding 或额外模型调用。并发外部读取者若在旧索引读取后恰逢重新生成并清理旧文件，可能需要重新读取索引；本阶段未提供读取协议。

## 测试

```bash
LITELLM_LOCAL_MODEL_COST_MAP=true PYTHONPATH=src python -m pytest -q \
  tests/test_memory_index.py tests/test_long_term_memory_store.py \
  tests/test_raw_memory_store.py tests/test_memory_consolidator.py
```

测试使用临时项目和临时 home，覆盖 UPDATE 后 test_feature_ 替换 test_case_、完整规则及例外保留、超过两条规则、历史与不确定信息不升级、预算优先级及整条降级、Loading 预算兼容、主题分类、线索转义、幂等、失效同步、项目隔离、来源保留、原子写入和失败恢复，无外部 LLM 调用。
