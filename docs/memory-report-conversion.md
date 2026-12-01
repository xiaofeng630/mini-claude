# 调查报告到 Raw Memory 的离线转换

第四阶段第一步只提供转换预览，不调用 LLM、不接入 Memory Pipeline、不创建 Store，也不保存或合并长期记忆。

## 使用

输入必须是 `inspect_memory_agent.py` 输出的**完整 JSON 结果**，包括 `session_id`、`task_id`、`snapshot_id`、调查状态、`report` 和 `evidence_coverage`，不能只传内部的 `report` 对象。日志必须与调查使用的 Task 快照一致。

```sh
python scripts/convert_memory_report.py /path/session.jsonl \
  --task TASK_ID --report /path/investigation.json
```

结果只打印到 stdout。需要留存预览时，可由调用者重定向到普通文件；该入口不会写入 Raw Memory Store 或长期记忆目录。

旧日志需要调用者提供可靠边界，且与调查时完全一致：

```sh
python scripts/convert_memory_report.py /path/legacy.jsonl \
  --task external-task --session-id SESSION --start-line 10 --end-line 90 \
  --report /path/investigation.json
```

若调查使用了人工确认的用户消息，转换时同样需要显式传入 `--trusted-user-event-id USER_EVENT_ID`，可以重复指定。不会根据报告标签自动信任用户来源，也不能把历史记忆注入消息确认为新偏好。

Python 入口：

```python
from repopilot.memory.extraction_agent.report_conversion import InvestigationReportConverter

preview = InvestigationReportConverter().convert(
    investigation_result, "/path/session.jsonl", "TASK_ID"
)
data = preview.to_dict()  # 只生成内存中的可序列化预览。
```

## 输出和兼容性

原有 `MemoryCandidate` 只含 `content`、`evidence_ids`、`evidence_status`；原有 `RawMemoryRecord` 也不允许额外字段。本模块不修改它们。

输出的 `raw_memory` 是兼容原 Schema 的 `RawMemoryRecord`，其 `extraction` 使用原有 `ExtractionResult` 和 `MemoryCandidate`。`consolidated_at` 为 null。转换没有新的模型消耗，因此该 ExtractionResult 的 usage、cost、estimated_input_tokens 保留为 null，不冒充调查阶段的 token 统计。

外层保留 Session、Task、snapshot、调查状态、结束原因、问题列表和 `candidate_provenance`。每个合法候选的原始内容、kind、event_ids、evidence_ids、verification、verification_notes 和 user_quote 均保存在 provenance.finding；`candidate_index` 指向转换后的候选。`evidence_mapping` 给出检索证据 ID、原有 canonical event ID、JSONL 原始精确引用和 value_pointer，不复制命令、源码或工具输出正文。需要审计时应保留完整外层结果。

转换后的候选 `evidence_ids` 必须使用原提取器的 canonical rollout event ID，不能直接使用检索层的 `evidence:...` 哈希 ID。映射只在当前 Task 内进行，并验证 snapshot 以及被引用原始日志行的哈希和边界。

| 调查证据 | 转换规则 |
| --- | --- |
| reference_only | 最多为 unverified，即使原始日志中存在成功结果也不升级 |
| partial_evidence | unverified，不把片段或截断引用当完整证据 |
| evidence_read | 仍需证据出现在 read_evidence_ids、引用完整根值，再通过原 `_validate_evidence` |
| 完整工具调用与结果 | 必须两者都被候选引用、正确配对，名称/调用 ID 一致，结果包含执行状态，且不是 finish、预压缩或截断结果，才可能 verified |
| 原始用户偏好 | 重新验证用户来源和原文 quote，通过原用户证据规则后才可能 user_stated |

不会补出候选未引用的调用或结果来凑 verified。非零退出码可以验证一次失败，不能证明成功。原校验器检查证据结构，不能替代语义判断：即使 verified，也不代表自动证明候选的逻辑、永久适用性或记忆价值。

未达到强证据条件、但引用本身合法的候选会明确添加 `[unverified; investigation=...]` 前缀；原候选全文仍保存在 provenance。缺少证据、引用未知/跨任务/不匹配、用户来源无证明、非法候选格式会被跳过。重复内容按空白规范化判断，保留第一条合法候选；不合并证据，也不借后来的重复项升级第一条。

## 状态

| status | 含义 | raw_memory | CLI 退出码 |
| --- | --- | --- | --- |
| converted | 候选转换完成；重复项有明确记录 | 有 | 0 |
| empty | 完整调查明确没有候选 | 有，candidates=[] | 0 |
| partial | 有候选被降级或跳过，其他候选可供审阅 | 有 | 0 |
| rejected | 有候选但全部被拒绝，区别于 empty | null | 2 |
| incomplete / error | 原调查未完成或失败，不当作提取成功 | null | 2 |

格式错误、来源或快照不匹配等转换失败返回安全错误码并退出 2，不回显原始输入或 Provider 诊断。

现有调查导出不含完整证据注册表；投影引用需要在被引用事件的 JSON 结构中按原检索哈希规则解析。默认最多检查 100000 个节点，可用 `--max-evidence-nodes` 调整（上限 1000000）。达到限制时跳过未解析的候选，不猜测引用。`read_evidence_ids` 只导出前 50 个 ID；缺失的阅读覆盖信息也会导致安全降级。

## 测试

```sh
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python -m pytest -q \
  tests/test_memory_report_conversion.py
```

测试使用合成日志和模拟调查模型，验证 Schema 往返、原证据校验、引用映射、等级不升级、重复/空/非法候选、未完成状态、来源隔离、用户消息来源、长输出、资源限制和只读 CLI。
