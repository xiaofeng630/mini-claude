# 共享记忆提取契约与 Legacy 退役

正式提取已统一为 [Memory Extraction Agent](memory-investigation-agent.md)，
配置和迁移方式见 [Pipeline 提取器说明](memory-pipeline-extractors.md)。
`repopilot.memory.extractor.MemoryExtractor` 已删除，旧模型请求、输入投影和响应修复流程
不再存在。`extractor.py` 文件继续作为现有消费者的共享契约，保持导入路径不变。

## 保留的公共部分

- `MemoryCandidate`：内容、证据 ID 和证据状态。
- `CandidateRejection`：候选拒绝诊断；历史 Raw 仍须能解码这些记录。
- `ExtractionResult`：摘要、候选、Usage、费用和拒绝记录；`validation_status` 不变。
- `ExtractionConfig`：共享预算和响应配置，ConsolidationConfig 继续继承它。
- `ExtractionError`：安全错误、候选位置、Usage、费用与诊断。
- `_strict_json`、脱敏/敏感信息检测、证据校验、Usage/费用清洗和模型错误分类。

`EXTRACTION_SCHEMA` 与共享数据契约同在 `extractor.py`，Raw Store 与 Consolidator 继续使用，
候选字段、证据状态及持久化格式未变化。新版报告转换调用同一个 `_validate_evidence`：
`user_stated` 要求原始用户证据；`verified` 要求完整且配对的真实工具调用/结果；
截断、来源不明、finish 摘要及无执行状态的结果不能冒充强证据。
引用结构检查不等于判断长期价值，Consolidator 继续负责原有语义决策。

## 第二阶段清理

旧离线过滤、分段、候选组合算法及其检查 CLI 已删除；仅供这些算法使用的历史
Prompt 和专用测试也已移除。共享 Schema、Rollout 事件结构及原证据校验不变。
新版调查使用 `scripts/inspect_memory_agent.py`，报告转换使用
`scripts/convert_memory_report.py`；轨迹索引与检索检查工具继续保留。

共享契约测试保留在 `tests/test_memory_extractor.py`，直接验证证据、Schema、脱敏、
配置、错误与模型 JSON 接口。证据 fixture 直接构造原 RolloutEvent 和截断 ID 集合，
不再依赖旧 Filter，也没有改变生产校验函数。
