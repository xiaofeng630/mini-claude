# Memory Extraction Agent：第一阶段轨迹索引

第二阶段的只读分页、搜索与范围读取见 [轨迹检索工具](trajectory-tools.md)。

`repopilot.memory.extraction_agent` 是独立、确定性的离线模块。本阶段只读取
Session JSONL，生成当前 Task 的轻量工具事件索引，不调用 LLM，不运行 Agent
Loop，也不写入 Memory Pipeline、Consolidator、Raw/Long-term Store 或上下文。

## 源码检查结论

- `session_log.py`：追加日志，每个记录有 `id`、`session_id`、`parent_id`、
  `timestamp`、`type`。物理文件顺序才是轨迹顺序；时间戳和 Step 不作为排序键。
  `read_session()` 重放出的模型上下文可能已压缩，不能作为完整执行证据。
- `RunResult.save()`：`model_call.record.step` 通过 assistant `message` 的
  `model_call_event_id` 关联到工具调用。assistant `message.tool_calls` 保存
  原始 function arguments，独立的 `tool_call` 记录保存重复的 `tool` 和执行
  `action`。返回消息通过 `tool_call_event_id` 优先关联到记录 ID；缺少这一引用
  时，只允许在选定 Task 内用唯一的 `tool_call_id` 配对，不按位置或 Step 配对。
- 历史任务边界只有 `Task:` 消息包装和 `state.current_task` 文本，没有可靠的
  独立任务身份。同样的任务文本可能出现多次；摘要、普通用户消息也可能包含
  `Task:`。本模块不使用这些文本划分任务。
- 现有 `memory.rollout` 的 `MemoryRollout` / `RolloutEvent` 已支持源行号、JSON
  Pointer、上下文快照增量恢复、工具关联和 `RolloutIssue`。本模块复用其读取器
  和解析器，在适配层明确关闭文本任务推断。其原有默认行为保持兼容。
- 现有 `MemoryCandidate`、`ExtractionResult`、Store 的记录用于已有 LLM 提取和
  持久化流程；本阶段使用独立的 `TrajectoryIndex`，复用 `RolloutIssue` 诊断结构，
  不把工具正文放入已有存储结构。

## 最小日志兼容改动

新 Task 产生随机 `task_id`，第一次成功写检查点时在该 Task 的记录之前追加：

```json
{"id":"…","session_id":"…","parent_id":"…","timestamp":"…","type":"task_start","task_id":"…"}
```

该 Task 后续记录（包括 `state`）携带相同 `task_id`。下一个 `task_start` 前一行
是上个 Task 的结束行；最后一个 Task 以读取时的 EOF 为止，可以仍在运行。
`task_start` 不写任务正文，不进入模型消息，不增加模型或工具调用。重复保存不
重复标记；保存失败后可重试；恢复失败任务沿用已记录 ID，不创建新 Task。

旧日志不回填、不迁移，也不把“从旧日志恢复”伪装为新 Task 的起点。旧日志必须
由调用方提供可信的闭合物理行范围、Session ID 和 Task ID；调用方负责边界的
事实准确性。范围越界、跨结构化边界或与已记录 Task ID 冲突会被拒绝。
只有任务文本、只有 Step 范围、或没有可靠边界时，模块不会猜测。

## 使用方法

无需安装新依赖；在仓库根目录执行：

```bash
# 新格式日志：发现结构化 Task ID 与物理行范围
python scripts/inspect_trajectory_index.py /path/to/session.jsonl --list-tasks

# 只索引一个 Task，打印统计及最多 3 个示例事件
python scripts/inspect_trajectory_index.py /path/to/session.jsonl --task TASK_ID --examples 3

# 旧日志：显式指定可信边界，起止行均包含，行号从 1 开始并计入空行
python scripts/inspect_trajectory_index.py /path/to/old.jsonl \
  --task caller-task-001 --session-id SESSION_ID --start-line 15 --end-line 120

# 同一个入口也可作为模块运行
PYTHONPATH=src python -m repopilot.memory.extraction_agent /path/to/session.jsonl --task TASK_ID
```

Task 参数是精确 ID，不是任务描述或现有 rollout 的文本推断序号。新格式 ID 可
从 `--list-tasks` 或 `RunResult.task_id` 取得。旧日志 `--list-tasks` 返回空列表。
Session ID 优先取 JSONL 的 `session_id`；全部缺失时沿用旧读取器的文件名 stem
兼容规则并产生诊断。一个文件混入多个 Session ID 会失败。

Python API：

```python
import json
from repopilot.memory.extraction_agent import (
    TaskBoundary, TrajectoryIndexer, resolve_evidence,
)

indexer = TrajectoryIndexer()
index = indexer.build("/path/to/session.jsonl", "TASK_ID")
# 旧日志可改用：
# index = indexer.build("/path/to/old.jsonl",
#     TaskBoundary("SESSION_ID", "caller-task-001", 15, 120))
print(index.statistics())
metadata = index.to_dict()  # 可 JSON 序列化；模块不自动落盘
for event in index.events:
    if event.input_ref:
        original_input = resolve_evidence(index.source_path, event.input_ref)
        # function.arguments 通常是 JSON 字符串，按需 json.loads(original_input)
    for reference in event.output_refs:
        original_content = resolve_evidence(index.source_path, reference)
```

## 索引字段和证据语义

每个工具调用产生一个事件，包含其全部可配对结果引用。无匹配结果的调用保留为
`missing_result`，无法唯一配对的结果保留为 `orphan_result`，不悄悄丢失证据。

- `event_id`：由 Session ID、Task ID、源记录位置和 Pointer 的带边界编码生成
  SHA-256 身份。相同 Step、重复工具调用 ID、不同 Session 不会混用事件。
- `step`：只从记录的模型/调用引用传播，缺失或不可用时为 `null`。
- `tool_name`、`tool_call_id`、`source_line`：源调用身份及物理行位置。
- `progress`：最多 200 字符，`progress_truncated` 标记截断。
- `command_summary`：只保留可识别的可执行名称、字符数、行数；最多 120 字符。
  不存 Bash 参数、heredoc 或源码前缀。`command_chars` 是完整命令字符数。
- `status` / `returncode`：依据结构化返回值判定 `succeeded`、`failed`、
  `interrupted` 或 `unknown`。多个结果全部保留，并标为 `ambiguous_result`；
  不根据输出里的“成功”“错误”字样推断状态。
- `operation` / `target_files`：保守识别 download 的显式路径，以及简单的
  `cat/head/tail/touch/rm/cp/mv` 字面命令。`touch` 不声称文件一定是新建；
  copy/move 的目标列表按命令源、目的顺序保留，路径是原始拼写，不解析到磁盘。
  每个路径最多 512 字符，每事件最多 16 个；复杂 Bash、参数带值的 flags、
  重定向、变量、通配符、脚本、未知 MCP 语义均保持未知。授权 path 不被当作
  实际操作目标。
- `input_ref` / `output_refs`：引用原始 JSONL 中的参数和返回 content，每条包含
  行号、源事件 ID、JSON Pointer、UTF-8 字节偏移、完整行长度和 SHA-256。
  `resolve_evidence()` 只读该行并校验字节及 ID，再定位 JSON 值。追加日志不使
  已有引用失效；原行改写、日志替换或截断会报错。不会执行证据里的命令或打开
  `output_file` 等外部路径。
- `input_complete` / `output_complete`：原始 arguments 缺失、只剩 action，或
  返回正文已压缩时，明确标记不完整并产生 issue。缺失的全文不会从摘要或
  预览中“恢复”。输出在 JSONL 中完整存在时直接引用原件，不重复复制文件。

事件按调用在文件中的出现顺序排列，同一记录中的工具数组保持原顺序；结果先于
调用的异常关联不会被接受。结构破损 JSON、非对象记录、旧单对象 snapshot 和
混合 Session 会报格式错误；缺字段、断裂事件链、重复 ID、缺结果及关联歧义
以 issues 保留。索引体积随事件数量增长，不随命令/输出正文长度增长。

目前解析会暂时物化日志和选定 Task 的 rollout，内存占用随源日志增长；这是轻量
索引产物，不是流式解析实现。后续如需超大会话可替换兼容适配层，无需修改索引
或证据引用格式。

## 文件与验证

- `extraction_agent/models.py`：边界、证据引用、工具事件、统计与索引结构。
- `extraction_agent/journal.py`：日志兼容适配、边界校验、精确引用与证据读取。
- `extraction_agent/operations.py`：有界摘要和保守操作识别。
- `extraction_agent/indexer.py`：独立的 `TrajectoryIndexer`。
- `extraction_agent/__init__.py`、`__main__.py`：公共 API 和离线 CLI。
- `scripts/inspect_trajectory_index.py`：仓库内独立测试入口。
- `tests/test_trajectory_indexer.py`：长命令/长输出、任务和 Session 隔离、事件顺序、
  配对歧义、证据定位与改写、异常日志、CLI、日志标记、恢复和无 LLM 导入测试。

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python -m pytest -q \
  tests/test_trajectory_indexer.py tests/test_memory_rollout.py \
  tests/test_session_checkpoint.py tests/test_session_log.py
```

第一阶段验证：完整仓库回归 **820 passed, 158 subtests passed**。完整集成测试需要
允许 macOS `sandbox-exec` 创建测试沙箱；受限的外层沙箱会阻止这些既有集成测试。
独立入口也通过了基础 Python 运行检查；其导入测试确认不加载 LLM 或现有 Memory
Pipeline 模块。
