# Memory Pipeline 提取器与迁移

正式任务结束后的记忆提取统一使用 **Memory Extraction Agent**。不配置 `memory`、
省略 `extractor_mode` 或显式指定 `agent`，均进入相同路径，不再构造 Legacy Extractor。
Coding Agent Loop、上下文压缩、任务结束钩子和长期记忆持久化格式保持不变。

## 配置

现有 `~/.repopilot/settings.json` 的模型字段保持原样；记忆配置可省略，也可写为：

```json
{
  "memory": {
    "extractor_mode": "agent",
    "agent": {
      "max_rounds": 12,
      "max_tool_calls": 12,
      "max_total_tokens": 256000,
      "max_context_tokens": 64000,
      "max_output_tokens": 4096,
      "max_tool_response_bytes": 32768,
      "timeout_seconds": 60,
      "response_mode": "json_schema"
    }
  }
}
```

显式 `extractor_mode=legacy` 返回 `legacy_extractor_retired` 配置错误，提示改为 `agent`
或删除此字段。不会自动改写设置，不会静默回退。未知模式、未知字段和非法预算仍报错。
配置错误由后处理报告记录，不改变已成功完成的 Coding 任务状态。

Python API 仍接受显式 `extractor_mode="agent"`。调查预算通过 `investigation_config`
或 `memory.agent` 配置；旧 `extraction_config` 参数返回
`legacy_extraction_config_retired`，避免将旧预算静默应用到新版调查器。
`ExtractionConfig` 类仍供 Consolidator 继承使用，不能删除。

```python
from pathlib import Path
from repopilot.memory.pipeline import MemoryPipeline
from repopilot.memory.extraction_agent.investigator import InvestigationConfig

result = MemoryPipeline(
    repo=Path("/path/project"), model=model,
    investigation_config=InvestigationConfig(max_rounds=6, max_tool_calls=4),
).process(Path("/path/session.jsonl"), task_id="STRUCTURED_TASK_ID")
```

## 执行与预算

当前 Session/Task → MemoryInvestigationAgent → InvestigationReportConverter →
原 RawMemoryStore → MemoryConsolidator → LongTermMemoryStore → MemoryIndex。
已有 Raw 时跳过调查与转换，复用原候选及其身份。

调查器必须获得日志中可靠的 `task_start` 边界。缺少该边界时，正式 Pipeline 返回
`reliable_task_boundary_required`，不根据任务文本猜测归属，也没有旧执行器兜底。
独立调查工具的显式 `TaskBoundary` 支持保持原样；它不等于 Pipeline 自动迁移旧日志。

调查窗口受主 Agent 的实际模型窗口约束；输出额度最多为该窗口的四分之一。
每次请求满足 `估算输入（含 Prompt/Schema） + 输出预留 + 1024 <= 实际窗口`。
`max_total_tokens=256000` 是多轮累计预算，不是单次上下文窗口。
Consolidator 仍默认输入 48000、输出 6144、超时 120 秒；其预算独立裁剪。
`MEMORY.md` 索引加载上限仍是 2048 Token。调查重试与报告恢复沿用新版现有规则。

## 历史数据与恢复

- Rollout 的解析、来源坐标与工具配对继续由新版 Journal 复用。
- Pipeline 保留旧 Rollout Task ID 与结构化 Task ID 的别名匹配。历史 Raw Record、
  Candidate ID、来源与处理回执不改名、不迁移，不重新提取。
- 多份冲突 Raw 返回 `conflicting_raw_task_aliases`；跨任务不明确的历史身份返回
  `ambiguous_legacy_task_identity`，不猜测、不继续写入。
- 原 Session 的非阻塞文件锁、Raw 原子发布、长期存储回执、Raw 确认和索引恢复保留。
- 调查失败或不完整时不保存 Raw、不调用整合；转换拒绝全部候选时同样停止。
  空候选可保存 summary-only Raw；部分弱证据仍保持 unverified，不能提升强度。
- 已提交但尚未确认/生成索引的操作通过原回执恢复，不重复模型决策或应用操作。

`memory_pipeline` 事件仍使用现有格式，`extractor_mode` 为 `agent`。
`extraction_input.investigation` 和 `.conversion` 保留安全预算、恢复与来源诊断，
不复制用户正文、候选正文或大段工具输出。历史 Legacy 事件仍可读取。

## 保留的共享契约与第二阶段清理

`extractor.py` 保留公共数据类、Raw Schema、配置、错误、JSON、脱敏、证据与费用校验。
旧 Filter、离线分段/组合算法及两个旧检查
CLI 已在第二阶段删除，它们不承担新版公共职责。对应的专用测试和旧 Prompt 已移除，
共享证据测试改为直接构造 Rollout 事件，生产预算不再引用旧过滤配置。
请使用 `scripts/inspect_memory_agent.py` 调查、`scripts/convert_memory_report.py` 转换报告；
轨迹索引/检索工具继续保留，历史任务身份、Raw 和回执的兼容逻辑不变。

定向测试遵循 [测试流程](testing-workflow.md)，重点覆盖默认配置、显式旧模式拒绝、
历史 Raw/回执、故障恢复、证据强度、预算、存储与跨会话加载。

## 可选模型失败快照

`debug.capture_failed_model_requests` 默认为 false。开启后调查和整合失败可写入独立的
0600 本地 JSON，既有事件只增加调试路径，不重复记录 Prompt/响应，也不改变重试与预算。
完整消息可能含源码和隐私数据；启用前阅读 [配置和隐私说明](model-error-debug-snapshots.md)。
