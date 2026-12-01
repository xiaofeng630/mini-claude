# Memory Extraction Agent：第三阶段只读调查循环

`MemoryInvestigationAgent` 调查一个固定 Session/Task，输出潜在长期记忆的调查报告。
本阶段不会创建正式 Raw Memory，不调用 Extractor、Consolidator 或任何 Store，
不修改长期记忆，也没有接入正常 Coding Agent Loop 或上下文压缩流程。

## 使用方法

使用第一阶段入口的 `--list-tasks` 获取结构化 Task ID，然后在仓库根目录运行：

```bash
# 只检查任务范围、来源校验与初始概览，不调用 LLM，不需要模型配置
python scripts/inspect_memory_agent.py /path/session.jsonl --task TASK_ID --dry-run

# 用确定性模拟模型跑完整的工具调用循环，不调用 LLM、不需要凭据
python scripts/inspect_memory_agent.py /path/session.jsonl --task TASK_ID --demo

# 使用已有共享模型配置，实际运行 LLM 调查
python scripts/inspect_memory_agent.py /path/session.jsonl --task TASK_ID \
  --max-rounds 12 --max-tool-calls 12 --max-total-tokens 256000

# 如提供方不支持严格 JSON Schema，可显式选择 JSON Object
python scripts/inspect_memory_agent.py /path/session.jsonl --task TASK_ID --response-mode json_object

# 旧日志必须显式提供可靠边界
python scripts/inspect_memory_agent.py /path/old.jsonl --task caller-task \
  --session-id SESSION_ID --start-line 15 --end-line 120 --dry-run
```

真实调用复用 `repopilot.cli.load_settings()`，读取现有共享
`~/.repopilot/settings.json` 的 model、api_base、api_key、模型窗口；不会打印密钥。
`--demo` 的报告明确标记 `mode=deterministic_demo`，不声称做过真实 LLM 调查。
CLI 只向 stdout 打印 JSON；`complete` / `dry_run` 退出码为 0，不完整或失败为 2。
不会自动创建报告文件、证据副本或写回原始日志。

Python API：

```python
from repopilot.memory.extraction_agent import InvestigationConfig, MemoryInvestigationAgent
from repopilot.model import LitellmModel

model = LitellmModel(model_name, api_base, api_key)
agent = MemoryInvestigationAgent(model, InvestigationConfig(
    max_rounds=12, max_tool_calls=12, max_total_tokens=256000,
    max_context_tokens=64000, max_output_tokens=4096,
))
result = agent.run("/path/session.jsonl", "TASK_ID")
```

`agent.preview(...)` 返回本阶段准备的初始视图，不调用模型；模型也可以替换为
实现相同 `query_json()` 接口的测试对象。构建时范围错误、日志破损或错误来源确认
会抛出输入异常；CLI 将其转换为无原始正文的 `investigation_setup_failed`。

## 最小循环

1. 用 `Journal` 校验 Session 和 Task 边界，通过 `TrajectoryIndexer` 创建索引，
   `TrajectoryTools.from_journal()` 绑定同一个已验证的日志快照。
2. 先给模型简短概览：事件/工具/状态/异常数量、任务状态、来源分类数量和预算，
   以及最多三条已确认用户消息的前 512 个字符及原始引用。长请求可继续范围读取。
   不能确认的原始请求明确列为未确认，不能从 `current_task` 或摘要拼造原话。
3. 每轮复用现有 `LitellmModel.query_json()`，模型在 JSON 决策中自主选择一个工具
   和参数，或提交 `report`。这是独立的结构化工具协议；不会启用 Coding Agent
   的 Bash、下载、MCP 或 finish 工具，也不会改变普通 `query()` 的行为。
4. 允许的模型工具只有 `list_events`、`search_events`、`read_event`、
   `get_user_messages`、`read_user_message`。沿用第二阶段的分页、范围、证据 ID、
   字节哈希与 Task 范围校验。工具观察作为明确标记的证据消息回填，不当作新请求。
5. 验证最终报告的已见事件/证据引用及用户来源，输出调查结果后结束。

两种模式都将完整决策 Schema 和 `decision` 包装示例写入系统提示，避免兼容服务
接受 `response_format` 却不约束输出。JSON Schema 请求使用 MFJS 兼容子集：
nullable type 数组转为 `anyOf`，长度、数量、数值边界保留在提示及完整本地校验中。
模型返回值必须通过完整本地 Schema；省略包装或参数不会由宿主自动补齐。
仅可安全去掉包住整个响应的单个 JSON Markdown 围栏；不从散文中截取 JSON，
拒绝重复键、非 JSON 常量、未知工具及额外字段。

每轮最多一次 LLM 请求，现有 `query_json` 的 `num_retries=0` 和请求超时不变。
调查器对 HTTP 500/502/503/504 默认在整个调查内最多重试一次，短暂等待 0.25 秒；
JSON/Schema 错误或空内容默认最多要求一次全新决策。纠错消息仅携带安全的校验
坐标，不回放未经校验的响应。所有额外请求消耗原有轮数与 Token 预算，不重置工具
次数或证据状态。重复错误仍失败，输出截断保持 incomplete，原始工具读取范围不变。

## 用户消息来源

`origin_hint=unclassified` 仅表示未分类，绝不证明由人类发出。

- 任务最初的 `state` 必须为 `running`，之前没有模型调用或工具调用；原始用户
  消息必须在这个检查点之前，并精确匹配 `Task: current_task`，或项目目录与
  `current_task` 共同确定的首任务包装。只有第一条这样的原件标记为
  `initial_task_request`，并携带 `origin_proof` 的状态证据引用。
- 这是现有日志写入协议的交叉佐证，不是对任意手工构造日志的人类身份认证。
  只有 Task 文本、后续重复包装、未知来源 role=user、摘要或缺少初始检查点的日志，
  都不能仅凭文字或 unclassified 标签自动获得偏好资格。
- 其余真实用户消息若缺少可证明的来源，调用方可在审阅后通过
  `--trusted-user-event-id USER_EVENT_ID`（可重复）或
  `trusted_user_event_ids=[...]` 显式确认。ID 仍须属于当前 Task。
- memory context、完整应用中断提示以及已知格式重试包装属于应用消息，
  `source_class=excluded_application_message`。本循环向模型隐去这些消息正文，
  拒绝针对这些消息的读取，也不允许通过显式确认将其变成新增偏好。
- 未确认消息仍可调查，但被明确标记 `preference_eligible=false`；只能保留来源疑问。

每个 `user_preference` 假设必须引用本次已提供的合格用户事件和证据 ID，并附上
该消息实际已读取内容中的精确 `user_quote`。不可使用未读取的长请求尾部、虚构
引用、其他 Task 的消息、历史记忆或仅有 unclassified 的消息作为偏好证据。
偏好引用的所有事件都必须是合格用户来源；混入工具事件或不合格用户来源也会被拒绝，
与后续 Report Converter 保持一致。此检查证明来源与原文可追溯性；
原话是否真的支持模型的概括，仍需结合报告中的引用审阅。

## 报告与验证

结果包含 `status`、`stop_reason`、`task_overview`、`report`、`usage`、
`evidence_coverage` 和简短 `tool_trace`，不保存整个 LLM 对话或工具正文。

`report` 的内容为：

- `summary`：简短调查结论。
- `potential_memories`：最多八条假设，类型为 `user_preference`、`project_knowledge`
  或 `workflow`，每条携带 `event_ids`、`evidence_ids`、用户原话及验证说明。
- `open_questions`：模型尚未确认的事项，以及宿主补充的来源、工具失败或预算疑问。

宿主计算的 `verification` 为 `reference_only`（只见引用或元数据）、
`partial_evidence`（搜索片段、读取范围有缺口、正文压缩等）或 `evidence_read`
（原始证据字段已完整读取）。同一个证据 ID 的相邻和重叠区间合并，根值和字段投影
分别计数，后续局部读取保留此前覆盖。正式等级还需检查来源、引用和配对。
原轨迹的测试结果只能表述为“原记录显示”。

候选引用原文却缺少调用输入、配对结果或完整字段时，宿主可以发送一次
`evidence_backcheck_feedback`。用户引文未完全落入已读范围时也可补读。
模型可以在原有预算内使用 `read_event` 或 `read_user_message`，然后重新提交报告。
如果没有足够轮数补读并再次提交，合法候选按已有证据判级。仅引用元数据或搜索片段的
假设可以直接保留低置信度。

未见过、跨范围或不支持偏好来源的假设会从报告剔除。校验失败后反馈结构化错误，
对非法引用或补读后仍不合法的报告，在原预算内最多再发出两次报告纠错请求，只允许
重新提交 `report` 或 `report_incomplete`。纠错期间的 HTTP/格式恢复请求也占用这两次额度。
每次新报告都重新完整校验，宿主不猜测、替换或补造 ID，也不回放被拒绝的报告正文。
模型必须根据已有观察重新生成；缺少必要证据时省略无支持的候选并说明疑问。
失败重试耗尽后，其他有效假设可留在报告中，但整体为
`incomplete/report_evidence_validation_failed`，Pipeline 不生成 Raw Memory。
轮数、上下文或总 Token 额度不足时，保留对应的预算停止原因；未发出的纠错不计数。
`evidence_coverage` 保留已见事件与已读证据计数及前 50 个诊断 ID，
同时保留报告引用的所有已读证据 ID 和 `read_ranges`。区间使用左闭右开的字符坐标。
正常提交报告的 `complete` 表示循环正常结束，不声称穷尽了整个 Task。

## 预算和失败状态

| 配置 / CLI 参数 | 默认值 | 行为 |
| --- | ---: | --- |
| `max_rounds` / `--max-rounds` | 12 | 包括最终报告在内的最大 LLM 决策轮数。 |
| `max_tool_calls` / `--max-tool-calls` | 12 | 模型发起的工具尝试数，失败也计数；达到后停止，不再追问模型。 |
| `max_total_tokens` / `--max-total-tokens` | 256000 | 多轮累计输入与输出预算。 |
| `max_context_tokens` / `--max-context-tokens` | 64000 | 单次请求的上下文预算；CLI 还取提供方配置窗口的较小值。 |
| `max_output_tokens` / `--max-output-tokens` | 4096 | 单轮输出预留及 API max_tokens 上限；余额不足时缩小或停止。 |
| `max_tool_response_bytes` / `--max-tool-response-bytes` | 32768 | 进入模型上下文的单条工具观察上限，允许 256–32768 字节。 |
| `timeout_seconds` / `--timeout` | 60 秒 | 单次 LLM 请求超时。 |
| `max_request_retries` / `--max-request-retries` | 1 | 整个调查内瞬时 HTTP 5xx 的重试上限，仅允许 0/1。 |
| `max_decision_repairs` / `--max-decision-repairs` | 1 | 整个调查内格式纠错的额外请求上限，仅允许 0/1。 |

工具原文还受第二阶段 8192 UTF-8 字节读取上限和 32768 字节完整 JSON 上限约束。
本阶段更小的观察上限不会截断成破损 JSON，而是返回小错误，要求模型降低
`limit` / `length` 重试；未投递的正文不计为已见证据。初始概览和确定性来源校验
不计为模型工具调用，但它们的初始消息仍计入输入 Token 预算。

Token 准入复用项目的 UTF-8 估算，包含消息、决策 schema 和额外开销。每轮按
`max(估算输入 + 预留输出, 已报告 Usage)` 计账；缺少 Usage 也扣预留，不按零成本
继续。已报告输入高于估算时会提高后续准入倍率。提供方 Tokenizer 或隐藏开销可能
让一次调用的实际 Usage 高于预估；这会如实计入并立即返回不完整状态，无法在
响应到来前保证未知计数器的精确计费上限。

单次上下文预算包含输入和输出，不是只给输入的额度。每次还预留 1024 Token 安全余量：
64000 窗口配 4096 输出时，估算输入至多 58880；输入增加时循环可缩小该次输出预留，
无法留下最低输出额度时明确返回 incomplete。小窗口同时缩小输出上限至窗口四分之一。
CLI 的预算优先级为配置类默认值 → `settings.memory.agent` → 显式 CLI 参数，之后
按共享模型窗口裁剪；`--dry-run` 展示裁剪后的预算和安全余量且不调用模型。
多轮累计预算 256000 独立计账，累计超过 64000 不代表单次上下文超限。

上下文只增长到准入上限，不调用摘要或压缩。达到轮数、工具次数、总 Token 或
上下文预算、模型输出截断、中断时，返回 `status=incomplete` 和具体原因，不再
为生成一个“完成”结论额外花 Token。模型异常/错误决策为 `error`，异常正文和
密钥不会进入报告。工具错误给模型一个有界错误观察，仍受后续预算限制。

失败诊断同时展示在 CLI JSON 和 Pipeline 的 `extraction_input.investigation` 中：

- `failure_stage`：`model_request`、`response_validation`、`json_parse` 或 `schema_validation`。
- `request_error`：未恢复请求错误的异常类型、HTTP 状态、轮次、耗时、超时标记和脱敏说明。
- `decision_error`：未恢复响应错误的阶段、原因、轮次、response mode、结束原因、内容类型；
  JSON 错误含行列偏移，Schema 错误含已知字段路径、规则和缺失字段，不含原值或未知字段名。
- `request_errors` / `decision_errors`：有界失败历史；最终恢复成功也保留，便于识别真实额外消耗。
- `recovery`：实际发出的重试、纠错次数及本地围栏归一化次数。预算阻止额外请求时不会计为已调用。

报告提交还包含 `report_validation`，并由 Pipeline 写入原有 `memory_pipeline` JSONL
事件的 `extraction_input.investigation`。其中 `failures` 按轮次记录
`rejected_candidate_count`、`errors`；每条错误包含从零开始的 `candidate_index`、
`field`、固定 `reason`，数组字段可附 `indices`。不记录错误 ID 值、原话或候选正文。
顶层 `rejected_candidate_count` 是各失败提交被拒候选数的累计值（同一候选重复提交
会重复计数），`repairs` 是实际额外请求数，`status` 表示最后报告校验结果，
`final_status` / `stop_reason` 表示调查最终状态；恢复成功仍保留失败历史。
`recovery.report_repairs` 同步记录纠错次数，未恢复的证据校验有
`failure_stage=report_evidence_validation`；若后续模型请求/格式失败，则保留更近的失败阶段。

证据错误区分 `missing_event_ids`、`event_not_observed`、`evidence_not_observed`、
`evidence_event_mismatch`、`user_source_not_eligible`、`missing_user_evidence`、
`empty_user_quote`、`user_quote_not_observed` 和 `user_evidence_not_read`。
`source_ref.event_id` 是日志原始记录 ID，不是调查器公开的顶层事件 ID；Evidence ID
还绑定源字段及 `value_pointer`，不能使用事件 ID、Step 或自行拼装的值代替。
用户原话必须精确出现在已提供的片段内，长请求未读尾部及改写后的概括均不能通过。

正常成功且无恢复时不添加错误字段。stdout 仍只输出一个 JSON 对象，第三方提示写 stderr。
可用 `--max-request-retries 0 --max-decision-repairs 0` 禁用额外请求；正式 Pipeline 中对应
`settings.json` 的 `memory.agent` 同名字段，只影响调查预算，不改变 Consolidator 的配置；Legacy 执行模式已退役。

兼容性依据：[Kimi Chat API](https://platform.kimi.com/docs/api/chat)、
[JSON Mode](https://platform.kimi.com/docs/guide/use-json-mode-feature-of-kimi-api)、
[官方 MFJS 子集](https://github.com/MoonshotAI/walle/blob/main/docs/mfjs-spec.md)。
最小合成实测曾在 `openai/kimi-k2.6`、Moonshot 服务的 json_schema/strict 请求中得到
顶层 `action/summary/potential_memories`，合法 JSON 但不符合决策协议；补充完整协议后
同类合成请求通过完整本地 Schema。该检查不包含真实用户任务，不代替真实轨迹回归。

## 文件与测试

新增 `investigator.py`、`investigation_protocol.py`、`user_sources.py`、
`investigation_cli.py`、`scripts/inspect_memory_agent.py`、
`tests/test_memory_investigator.py` 和本文档。`retrieval.py` 仅补充同快照构建及
小概览接口，`__init__.py` 延迟导出调查 API，保留前两阶段轻量导入行为。

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python -m pytest -q \
  tests/test_memory_decision_recovery.py tests/test_memory_investigator.py \
  tests/test_memory_investigation_cli.py tests/test_memory_agent_pipeline.py \
  tests/test_memory_extractor.py tests/test_memory_pipeline.py
```

测试覆盖多任务同 Step 隔离、来源佐证/显式确认/历史注入排除、长命令与长输出、
多轮动态工具选择、分段证据引用、各类预算、缺失或超额 Usage、异常/中断、
无权限工具与伪造引用拒绝、CLI，以及现有 LiteLLM JSON 封装的模拟调用。

本阶段结果：三阶段专项 **161 passed**；完整仓库回归 **921 passed,
158 subtests passed**。`git diff --check` 通过；公共调查 API 可延迟导入而不初始化
模型或 Pipeline。测试使用模拟模型与模拟提供方响应，未请求真实 LLM 提供方。
完整回归中的 macOS `sandbox-exec` 集成测试在允许创建测试沙箱的环境下运行。

Kimi 协议/失败恢复修复后的完整回归：**1092 passed, 158 subtests passed**。
新增回归覆盖顶层报告格式漂移（首轮及一次工具后）、严格 JSON、完整围栏恢复、
本地 Schema 边界、一次纠错、HTTP 5xx 限次重试、预算/中断、错误脱敏、CLI 单对象
JSON，以及 Pipeline 失败不写入和恢复后只合并一次。自动化测试仍全部使用模拟模型；
另以不含真实日志的最小请求完成修复前后两次 Kimi 服务兼容性检查。

报告证据恢复的专项回归位于 `tests/test_memory_report_validation.py`，覆盖有效报告、
原始记录 ID 与公开事件 ID 混用、未知/错配证据、偏好混引工具事件、原话不匹配及
未读尾部、两次限额、轮数/Token/上下文耗尽、中断和 HTTP/格式恢复共用纠错额度。
`test_memory_agent_pipeline.py` 另验证实际 JSONL 诊断、恢复后仅整合一次，以及最终
校验失败不写 Raw/Store/Index。测试均使用模拟模型，不调用真实提供方。
