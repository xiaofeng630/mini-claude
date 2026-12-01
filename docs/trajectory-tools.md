# Memory Extraction Agent：第二阶段只读轨迹检索

第三阶段的最小只读 LLM 循环见 [调查 Agent](memory-investigation-agent.md)。

`TrajectoryTools` 复用 `TrajectoryIndexer`、`Journal` 和 `EvidenceRef`，提供独立的
JSON 返回值接口。它不调用 LLM、不运行 Agent Loop、不注册到 Coding Agent，
不改动 Memory Pipeline、Consolidator、Store 或 Coding Agent 执行流程。

## 接口

```python
from repopilot.memory.extraction_agent import TaskBoundary, TrajectoryTools

tools = TrajectoryTools("/path/session.jsonl", "TASK_ID")
# 旧日志仍须由调用方提供可信边界，不猜测 Task 文本或 Step：
# tools = TrajectoryTools("/path/old.jsonl",
#     TaskBoundary("SESSION_ID", "caller-task", 15, 120))

page = tools.list_events(offset=0, limit=5)
event_id = page["items"][0]["event_id"]
matches = tools.search_events("pytest", fields=["command", "output"], limit=5)
chunk = tools.read_event(event_id, part="input", value_pointer="/command",
                         start=0, length=1024)
users = tools.get_user_messages(offset=0, limit=5)
if users["items"]:
    original = tools.read_user_message(users["items"][0]["event_id"], start=0, length=1024)
```

| 方法 | 行为及分页 |
| --- | --- |
| `list_events(offset=0, limit=10)` | 按物理轨迹顺序浏览工具事件元数据；返回 `items`、`total`、`next_offset`。不按 Step 排序或选择任务。 |
| `search_events(query, fields=None, cursor=None, limit=10, case_sensitive=True)` | 在本 Task 搜索原始 progress、命令、目标文件、错误和工具输出；返回短 `matches` 和 `next_cursor`。每页可续查同一个字段的后续匹配。 |
| `read_event(event_id, part="input", output_index=0, start=0, length=2048, value_pointer="")` | 读取本 Task 已登记事件的原始输入或某条输出；支持 `part="user"` 读用户消息，`part="error"` 读任务状态错误。 |
| `get_user_messages(offset=0, limit=10)` | 按原顺序分页获取已记录的 `role=user` 消息预览、证据引用和可继续读取的位置。 |
| `read_user_message(event_id, start=0, length=2048)` | 等同于 `read_event(..., part="user")`，读取消息后续范围。 |

实例创建时固定一个 Session/Task 的日志快照；方法不接受切换 Session/Task、
任意文件路径或任意 EvidenceRef。另一个 Task/Session 的事件 ID、用户消息 ID
或搜索游标都会被拒绝。旧日志只有在调用方显式声明可信闭合行范围后才能使用。
已存在的结构化标记或 ID 与范围冲突仍会失败。

实例不会自动吸收追加的新事件；需要刷新时重新创建。旧证据在日志追加后仍可读，
被改写、截断或替换的证据会在读取时因字节哈希/身份不匹配而失败。事件浏览是
创建实例时的元数据快照。每次原文读取均校验证据行属于绑定范围，并检查记录上
已存在的 Session/Task 标签；不会追踪 `output_file`、执行命令或打开证据内的路径。

## 返回大小与范围

- 浏览、用户消息与搜索每页默认 10 条，最多 20 条；不足一个完整响应预算时提前
  结束该页并给出续页位置。
- 单次原文请求的 `length` 默认 2048，最大 8192。`start` 与 `length` 按 Unicode
  字符计数，`start` 从 0 开始；实际文本另外受 **8192 UTF-8 字节**上限约束。
- 所有成功响应按 `encode_response()` 的紧凑 UTF-8 JSON 序列化后，最多 **32768
  字节**，包括证据引用和其他元数据。控制字符转义增大 JSON 时，会进一步缩短
  文本并通过 `next_start` 续读。超大请求参数会报错，不会放宽硬上限。
- 用户消息单条预览最多 512 字节；搜索片段最多 320 字节；查询为非空字面字符串，
  最多 128 字节。默认大小写敏感，可设置 `case_sensitive=False`。不执行用户正则。
- 搜索每次最多扫描 256 个文本字段和 200 个事件。大任务可能返回空匹配页但仍有
  `next_cursor`，应继续同一查询，直到 `next_cursor` 为 `null`。匹配页满时不预读
  后面的长输出，因此最后一次续查可能是空页。
- `list_events` 只列出前三个输出的证据 ID，`output_count` 给出全部输出数。
  可以通过 `output_index` 读取其余结果；重复结果保持独立引用，不猜测哪条正确。

`read_event` 的默认 `value_pointer=""` 保留 JSONL 参数或 content 原始字符串。
`value_pointer="/command"`、`"/output"` 等则先解码原始参数/content 的一层 JSON，
再选择其中的值。非字符串值采用确定性的 JSON 文本表示。Pointer 无法退出已登记
的原始输入、输出或用户消息；负数组下标、无效转义和缺失路径会失败。

响应包含 `event_id`、派生的 `evidence_id`、原始 `source_ref` 和 `value_pointer`。
`source_ref` 延用原始事件 ID、物理行号、字节偏移、JSON Pointer 和整行 SHA-256。
`evidence_id` 包含 Session、Task、引用及解码后选择器的身份；搜索命中与相同选择器
的范围读取返回相同证据 ID。原始记录缺少 ID 时仍能用行号、偏移和哈希定位。

搜索的 `match_start` / `match_end` 是对应字段的字符位置，`snippet_start` 给出片段
起点，可直接用于同一 `value_pointer` 的范围读取。唯一的例外是由命令解析出的
`target_file`：Shell 去引号后的文件名可能不是原命令中的连续原文，因此明确返回
`range_is_projection=true`；这些位置仅适用于展示的文件名，原始证据仍指向命令，
不能把展示位置冒充为原文位置。

错误搜索包括工具返回的结构化 error/stderr、失败工具输出和本 Task 的原始
`state.error`。后者作为独立 `task_error` 事件返回，不归因到某个猜测的工具。
搜索 JSON 工具输出的字符串叶值，因此长正文、嵌套 MCP 文本、Unicode 错误消息
都可匹配。已压缩正文仍只返回现有原件，`read_event` 的 `complete=false` 明确
标记不完整。

## 原始用户消息

索引 schema version 2 新增 `TextEvent`、`user_messages` 和 `task_errors`，其中只有
引用和长度，没有正文。`get_user_messages` 包含当前 Task 的原始请求包装、后续
用户约束与可证明为新增后缀的快照消息；不会把前一个 Task 的上下文或压缩摘要
当作当前用户原话，也不据此提取、改写或推断偏好。

现有日志的 `role=user` 同时承载部分应用注入消息，不能完全证明其人类来源。
为避免遗漏明确偏好，本接口不按任意文本前缀丢弃记录：已知 memory context 与
完整中断提示分别标注 `origin_hint=memory_context/interruption_notice`，其余为
`unclassified`。这些提示不是新的用户偏好；原文仍可追溯读取。若原始消息本来
缺失，只会返回现有可证明的消息，不从 `current_task` 或 summary 拼造原话。

## cat heredoc 写文件识别

在 `operations.py` 增强以下单条字面命令的识别，长 heredoc 正文也可索引：

```bash
cat > file.py <<'EOF'
print('hello')
EOF

cat <<EOF >> file.txt
plain text
EOF
```

分别返回 `write` / `append` 和目标文件；支持输入/输出重定向交换顺序、引号路径、
引号 delimiter、`<<-` 制表符缩进、`/bin/cat` 与 `/usr/bin/cat`。这些是命令意图，
执行是否成功仍看工具状态。变量目标、多重重定向、管道、额外命令、缺失结束标记、
非标准头部空白、未加引号且带替换/续行的正文都保持 `operation=null`（unknown）。
不会为了识别命令调用 Shell。

## 无 LLM 测试入口

先用第一阶段的 `inspect_trajectory_index.py --list-tasks` 获取 Task ID，然后：

```bash
python scripts/inspect_trajectory_tools.py /path/session.jsonl --task TASK_ID list --limit 5
python scripts/inspect_trajectory_tools.py /path/session.jsonl --task TASK_ID search "pytest" --field command --limit 3
python scripts/inspect_trajectory_tools.py /path/session.jsonl --task TASK_ID search "error" --field output --ignore-case
python scripts/inspect_trajectory_tools.py /path/session.jsonl --task TASK_ID read EVENT_ID --part input --value-pointer /command --start 0 --length 1024
python scripts/inspect_trajectory_tools.py /path/session.jsonl --task TASK_ID users --limit 5
python scripts/inspect_trajectory_tools.py /path/session.jsonl --task TASK_ID read USER_EVENT_ID --part user --start 512 --length 1024

# 旧日志：三个边界参数必须一起给出，放在子命令之前
python scripts/inspect_trajectory_tools.py /path/old.jsonl --task caller-task \
  --session-id SESSION_ID --start-line 15 --end-line 120 list

# 也可通过模块运行
PYTHONPATH=src python -m repopilot.memory.extraction_agent.retrieval_cli /path/session.jsonl --task TASK_ID list
```

所有输出均为有硬上限的紧凑 JSON；游标续查使用 `search QUERY --cursor CURSOR`，
浏览续页使用 `list --offset NEXT_OFFSET`。此入口没有模型配置或 API key 依赖。

解析沿用第一阶段实现，构建时会在本机暂时物化 JSONL；原文读取也可能需要本机
解码整条长 JSONL 记录。它不是流式 JSON 解析器。工具实例不保留整份 Journal 或
rollout 正文，也不会将本机解码的全部长输出一次性返回给未来模型上下文。

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python -m pytest -q \
  tests/test_trajectory_tools.py tests/test_trajectory_indexer.py
```

本阶段验证：索引与检索专项 **120 passed**；完整仓库回归 **880 passed,
158 subtests passed**。完整回归中的 macOS `sandbox-exec` 集成测试需允许创建
测试沙箱；所有模型响应使用模拟数据。

新增文件为 `retrieval.py`、`retrieval_cli.py`、
`scripts/inspect_trajectory_tools.py`、`tests/test_trajectory_tools.py` 和本文档。
调整了子模块的 `indexer.py`、`models.py`、`journal.py`、`operations.py`、
`__init__.py`，并在第一阶段文档补充了本阶段链接。未修改 Coding Agent 或已有
Memory Pipeline 的执行代码。
