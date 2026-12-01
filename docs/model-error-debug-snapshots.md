# Model Error Debug Snapshot

此功能用于调查 Memory Extraction Agent 和 Consolidator 的真实请求失败。
默认关闭，不修改模型参数、重试策略、Token 预算、报告规则或长期记忆格式。

## 开启与关闭

在现有 `~/.repopilot/settings.json` 中合并下面的字段，保留模型、认证和其他设置：

```json
{
  "debug": {
    "capture_failed_model_requests": true
  }
}
```

**隐私提示：完整 messages 和模型响应可能包含用户源码、文件内容、业务数据和个人信息。**
认证信息会脱敏，但此功能不会删除普通业务/隐私正文。仅在需要排查时开启；
不要把快照提交到 Git、上传或发送给第三方。RepoPilot 不会自动上传这些文件。

改为 `false`，或删除此字段，即关闭后续调查/整合的捕获；仅 JSON 布尔值 `true` 开启，
字符串 `"true"` 等值不会开启。配置在每次调查或整合开始时读取，不回写配置。
关闭不会删除已有快照。Python Pipeline 显式传入 `home` 时使用同一 home 的配置和调试目录。

## 保存位置与范围

文件位于 `~/.repopilot/debug/model-errors/model-error-<UTC时间>-<随机ID>.json`。
目录权限为 0700，JSON 文件权限为 0600；拒绝符号链接目录，先写临时文件再原子发布。
该目录已加入 `.gitignore`，也不位于默认源码目录中。

最多保留最近 **20份**本功能生成的 JSON，跨会话/项目共用此上限。发布时通过文件锁
串行清理最旧快照，只处理本功能自己的文件名，不清理其他文件、Raw Memory、长期记忆或
Session 日志。因此旧 Session 内的调试引用可能因快照轮换失效。

仅以下情况保存，成功请求不保存：

- LiteLLM 请求异常，包括 Timeout、HTTP 400 等；保留原异常，不额外重试。
- 调查决策 JSON/Schema/finish_reason 不合法，包括随后被原有修复机制恢复的失败尝试。
- 调查报告证据校验失败，每次失败使用该轮原始请求/响应，而不是经过过滤的报告。
- Consolidator 的响应格式或语义校验失败，包括其原有结构修复前的失败响应。

预算在请求前拒绝调用、普通的无候选报告、成功调用和用户中断不触发快照。
只捕获实际到达 `litellm.completion` 的请求；自定义模型若完全绕过此适配器，不会伪造
一份“最终请求”。快照写入/配置读取失败仅产生安全警告，不替换原异常或改变控制流程。

## 文件字段

| 字段 | 内容 |
| --- | --- |
| `schema_version`、`captured_at` | 格式版本与 UTC 保存时间 |
| `stage`、`phase` | `memory_extraction_agent` / `memory_consolidator` 及请求、格式、证据验证阶段 |
| `investigation_round` | 调查轮次；Consolidator 为 null |
| `attempt_count` | 此次调查的请求序号，或此次整合的原有尝试序号 |
| `elapsed_seconds` | 实际 LiteLLM 调用耗时，不含快照保存时间 |
| `context` | Session/Task/Snapshot 身份，或关联 Raw Record ID |
| `request_source` | 固定为 `litellm.completion kwargs` |
| `request` | 最终传入 LiteLLM 的完整参数副本，认证信息脱敏 |
| `response`、`response_received` | 原始 SDK 响应及是否收到响应；超时未返回时为 null / false |
| `error` | 异常类型、脱敏消息、错误码和可用的验证诊断；报告验证没有 Python 异常时类型为 null |

`request` 包含实际传入的 model、api_base、messages、response_format、max_tokens、timeout、
num_retries 等参数。有实际 tools、tool_choice 或其他参数时同样保留；当前结构化接口不传
工具声明，所以不会给它虚构 tools/tool_choice 字段。不会仅保存上层 Prompt。

响应保留完整 SDK JSON，包括 `choices[].message.content`、`tool_calls`、`finish_reason`
和可用 usage。不会把前一轮响应当作本轮超时响应。JSON 中的 Unicode 可以以转义形式保存，
反序列化后内容相同；不可 JSON 序列化的自定义对象仅标注类型，无法将其伪装为可复现 JSON。
认证字段、Cookie/Authorization、已知 API Key、常见凭证模式及其转义/URL 编码回显会脱敏。
脱敏后的请求需要自行恢复合法认证信息，不能保证重现服务端状态、网络或供应商环境。

## Session 引用与验证

既有 `memory_pipeline` 事件只新增路径数组，不写完整请求或响应：

- `record.extraction_input.investigation.debug_snapshot_paths`
- `record.consolidation.debug_snapshot_paths`

恢复成功的尝试也会保留此前失败的路径。路径不会放入结构修复反馈，避免影响后续请求
或 Token 预算。独立调查结果及 Consolidator 的 `debug_snapshot_paths` 属性也提供引用。

`tests/test_model_debug.py` 只 mock LiteLLM，覆盖传输、格式、证据验证、修复参数不变、
Session 引用、无响应、脱敏、权限、轮换、符号链接、I/O 失败和默认关闭场景。
测试方式遵循 [测试流程](testing-workflow.md)，不需要真实模型或完整套件。
