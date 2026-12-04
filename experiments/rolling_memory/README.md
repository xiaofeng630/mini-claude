# Rolling Memory Extraction

这是与 Memory Agent 对照的独立实验。Python 按 Session 的物理记录顺序发送整条任务轨迹，模型逐段更新候选记忆和问题状态。每次请求包含系统提示、当前状态和本轮原文，校验失败后的重试还会携带错误反馈。实验输出写到标准输出。

## 运行

在仓库根目录使用项目已有的 Python 环境。以下命令默认为离线准备，报告任务边界、原文大小、估算 Token 和归档核对结果。

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python -m experiments.rolling_memory \
  --session ~/.repopilot/projects/TaskFlow-ddee74b6d2d7/sessions/978bba40810f4e6597f60d9230fcfaf5.jsonl \
  --task-id 76c4f2421199422ab55f17ba89e296c3
```

- 离线模拟时追加 `--mode mock --context-tokens 8192 --segment-tokens 2048 --output-tokens 1024`。内置模拟用空更新验证滚动请求，最终阶段复用已通过结构化验证的候选。模拟用于验证流程。
- 正式模型实验时改用 `--mode live`。这会读取 `~/.repopilot/settings.json` 并将原文发送给配置的模型服务。上下文容量默认使用配置值，`--context-tokens` 可覆盖，`--segment-tokens` 可限制单片段估算大小。默认使用 JSON Schema，供应商仅支持 JSON 对象时可指定 `--response-mode json_object`。
- 复现首次真实实验的预算时，追加 `--context-tokens 128000 --segment-tokens 32000 --output-tokens 4096 --thinking-tokens 8192 --safety-margin 1024 --retries 1 --timeout 60 --response-mode json_schema`。
- `--thinking-tokens` 设置上下文中的思考预留。固定 `thinking_budget` 沿用 settings 配置。启用无固定预算的 `reasoning_effort` 时，需手动填写思考预留。`--output-tokens` 和 `--safety-margin` 分别覆盖正文输出和安全余量。可用 `--help` 查看完整选项。
- 退出码 `0` 表示成功，`1` 表示部分完成且 JSON 包含原因，`2` 表示参数错误或无法准备数据。模型错误使用 `--retries` 控制逐段重试次数，缺省额外尝试一次。

## 复用已完成的滚动结果

正常运行在滚动完整结束后追加一次 Final Memory Extraction 请求。可以直接复用保存的 JSON，
只向模型提供最终候选、问题线程和证据引用目录。原 Session 用于本地确认快照、重建发送范围和校验证据。

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python -m experiments.rolling_memory \
  --session ~/.repopilot/projects/TaskFlow-ddee74b6d2d7/sessions/978bba40810f4e6597f60d9230fcfaf5.jsonl \
  --task-id 76c4f2421199422ab55f17ba89e296c3 \
  --from-result ~/Desktop/rolling_memory_result_v2.txt --mode mock
```

- `--mode revalidate` 输出修复前后的证据等级、失败原因分布和各候选的配对明细，调用数为零。
- `--mode live` 对保存状态做一次真实的最终提取，沿用保存结果的预算，显式参数可覆盖它。最终调用使用独立的一次请求预算，`--retries` 只控制滚动片段的重试。
- `final.request` 记录新增请求的用量和耗时，`final.combined_statistics` 汇总滚动与最终阶段。直接重用滚动结果时只计入一次历史滚动成本。

## 口径

- 轨迹保留用户和 Assistant 正文、完整工具参数、工具返回和最后一个任务报告。去除系统消息、供应商推理字段、压缩快照的重复前缀、历史记忆注入、状态和审计。快照中可由 Journal 确认为新增的原始消息也进入轨迹。完整结果优先取 Journal 原文。归档的恢复限定在项目的 `tool-results` 目录，缺少必需归档时准备失败，存在完整日志原文时归档异常记入诊断。
- 分段预算按实际序列化后的消息和响应格式估算，并计入接口封装、安全余量、输出和思考。优先将调用与结果放在同轮，放不下时按原顺序降到单独事件，单个事件过大时按字符范围分页。整个任务没有累计预算上限。状态挤占可用窗口时会报告预算停止位置，并保留所有已经接受的候选和问题。
- 模型只引用按任务轨迹顺序分配的短编号，例如 `E001`。同一证据在所有分页和重试中沿用同一编号。Python 从证据表恢复完整证据 ID 和事件 ID，拒绝未知或未读编号。候选与问题用稳定 ID 更新，候选只有显式提交新证据和理由才能撤回。报告复用既有候选字段，`candidate_validation` 记录来源、原文覆盖、用户原话和工具配对等结构化校验结果。
- 工具结果可由 Python 补配其索引关联的原始调用。两侧原文均须完整送达，验收仍使用共享证据校验。候选中的引用保留模型主动引用，校验明细以 `model_evidence_ids` 和 `auto_associations` 记录两类证据，便于复查。
- 最终提取使用已解决线程修正过时表述，并提炼现象、根因、有效方案和验证。尝试的验证标签在证据不足时会降级。最终报告只收录通过共享证据校验的候选，并去除重复内容。结构校验用于确认来源和覆盖，工程结论的语义准确性仍由模型综合及人工审阅判断。
- 校验错误以字段路径、规则和原因记录，未知字段名会隐藏，日志与反馈均省略被拒响应的正文和值。重试保留原片段和最后接受的滚动状态，并在同一上下文预算内加入反馈。
- 审计中原文坐标为半开字符区间。收到响应的请求计入 `read_ranges`，验收更新后计入 `processed_ranges`。请求失败且无法确认送达时没有覆盖证明。无效响应仍计入调用数和已知用量。API 未报告的 Token 字段记为 `null`，累计用量同时记录对应的已报告调用数。思考数已包含在供应商的 completion 数中，有明细时才计算正文数。
- `original_estimated_tokens` 用共享估算器测量每个原文事件的文本字段。它与带系统提示、分页和滚动状态的端到端输入成本有不同口径。比较真实提取质量和成本时，用同一任务分别运行两个方案，并使用实际 API 用量与证据校验结果。

实验不会更新 Session、正式 Raw Memory 或长期记忆存储。
