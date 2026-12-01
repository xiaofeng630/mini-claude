# Memory Pipeline Integration

正式任务结束后的记忆提取统一使用新版 Memory Extraction Agent。
配置、退役错误和历史兼容范围见 [提取器迁移说明](memory-pipeline-extractors.md)。

## 触发与流程

Agent 正常文本结束或成功终结工具结束时，先持久化 `submitted` 检查点和完成原因
（`text_reply` 或 `terminal_tool`），再调用 `_process_memory()`。自动触发和离线处理都要求
这两项同时成立。失败、中断、截断重试耗尽和失败终结工具均跳过记忆处理。
自动触发还需要持久日志以及支持 `query_json` 的模型。

1. 验证项目归属，以结构化任务边界确定任务；保留 Rollout 历史身份别名匹配。
2. 复用已有 Raw Record；没有 Raw 才执行调查器和报告转换器，并用原 Raw Store 保存。
3. 向原 Consolidator 提供 Raw 和本项目已有长期记忆，包括失效审计条目。
4. 用原 Store 原子应用操作和处理回执，确认 Raw，并生成原 MEMORY.md 索引。

调查器和转换器区分真实用户请求与注入的历史记忆索引。

## 幂等与错误隔离

原 Session 持有非阻塞锁。已有 Raw、已提交回执或已完成报告均沿原规则复用；
提交后 Raw 确认、目录同步或索引失败通过原恢复路径处理，避免重复应用。
Raw 中的历史任务 ID、候选来源与拒绝诊断保持不变。

后处理失败保留 stage/reason 和安全诊断，不更改已完成的 Coding 任务状态。
显式 legacy 配置返回 `legacy_extractor_retired`，附改为 agent/移除模式字段的提示；
没有自动回退。旧日志仍可读取。缺少可靠 `task_start` 的日志无法确定任务边界。
缺少成功完成原因的 `submitted` 日志会返回 `task_completion_unverified`，跳过离线记忆处理。

## 预算与报告

调查预算采用 InvestigationConfig；Consolidator 仍默认输入 48000、输出 6144、
超时 120 秒，并按实际模型窗口扣除输出和 1024 Token 安全余量。
旧 `extraction_config` 参数不再控制调查器，调用时返回清晰迁移错误。

沿用 memory_pipeline 事件，记录 agent 模式、调查和转换诊断、整合决策及恢复结果。
调查消耗继续通过 agent_usage 记录，不把未知费用当作零。
旧 Filter/分段请求诊断不再由正式流程生成，但历史日志可继续读取。

## 测试

`test_memory_pipeline.py` 与 `test_memory_agent_pipeline.py` 使用真实调查器、转换器、
Consolidator、Raw/长期 Store 和 Index，模型完全模拟。共享任务模型与临时 Home fixture
放在 `tests/memory_test_support.py`，不再从旧版测试模块导入。
保留的共享契约、预算、历史 Raw/回执、各阶段故障、两种结束方式和跨会话加载均需回归。
执行方式遵循 [测试流程](testing-workflow.md)，无需因本次退役默认运行完整套件。
