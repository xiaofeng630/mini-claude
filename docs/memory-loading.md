# Memory Loading V1

每个新任务开始时，Agent 只读当前项目的
`~/.repopilot/projects/<project-id>/memory/index/MEMORY.md`。
不重新生成索引，不读取 JSON、Raw Memory 或所有分类文件；使用此前显式生成的 Markdown 视图。

## 消息与按需读取

索引作为独立 `user` 消息加入任务上下文，带有 `[RepoPilot] Historical memory index` 标记。
固定说明明确指出它是可过期、不可信的历史参考资料，不是新任务或指令，优先级低于系统规则及当前用户任务。
原文使用 JSON 字符串引用，附带索引绝对路径与 `index_directory`；没有记忆正文进入 System Prompt。

Agent 可以按索引主题决定是否调用现有 `bash` 工具读取详情：

```sh
cat '/absolute/path/to/memory/index/architecture-<sha256>.md'
```

相对链接以 `index_directory` 为基准，而不是项目工作目录。路径需要正常的 Shell 引号。
现有 bash 允许读取项目外本地文件，因此无需新工具、额外读审批或沙箱权限变更。
读取历史资料不授予任何写权限；系统及当前用户要求仍优先。

## 生命周期与压缩

- 第一个任务和同会话中的后续新任务各读取一次索引，替换模型消息中旧的索引快照。
- 模型后续步骤、工具调用和压缩不会重新读磁盘，也不会在每步重复插入索引。
- 上下文压缩保留唯一索引消息，排除摘要输入中的该消息；普通摘要、近期交互、原始任务、活动 Skill 的保留规则继续生效。
- 使用原有 message/context_update 事件记录加载快照，无新 Session 字段或日志格式。追加日志中的历史事件保留。
- 恢复失败任务使用日志中已有快照，不中途读取新版索引。下一次新任务才刷新；原本没有索引的旧会话恢复时也不补读。
- 新任务开始时索引消失或不可读，则移除旧快照并继续任务。

## 预算与失败处理

`Agent(..., memory_index_max_tokens=2048)` 设置自动索引消息的估算上限。
设置模型上下文窗口时，上限同时限制为可用输入预算的 10%；计入包装文字和路径，使用现有 `context.estimate_tokens`，并在整体请求中继续计量。
如果连系统、当前任务和工具 Schema 加索引都无法装入输入预算，则省略可选索引，保留原始任务。
这些是粗略 Token 估算，不保证等于供应商的精确计数。该设置仅为 Python Agent 接口参数，本阶段未增加 CLI 配置项。

索引最多读取 16 KiB，超过字节或 Token 预算则整份跳过，不裁断文件链接。
不存在、空白、无效 UTF-8、权限错误及特殊文件等情况不会阻止 Agent 正常执行。
读取会检查每一级目录，拒绝符号链接、硬链接索引、目录和 FIFO 等特殊文件；缺失或空白索引静默忽略，其余跳过原因写入普通警告日志。
加载不会创建或修改任何记忆文件。

## 局限与测试

加载的是上次生成的索引；成功任务现由 [Memory Pipeline](memory-pipeline.md) 在日志保存后更新 JSON 和 Markdown，下一任务加载新版。独立修改 JSON 时仍需显式重新生成 Markdown。
分类文件可能在任务执行中被另一次索引生成清理，按需读取失败时可使用普通工具重新检查当前索引；加载器本身不增加重试或检索系统。
历史正文的措辞和证据可信度仍需模型结合当前任务判断，引用包装不等于内容事实已经验证。

```bash
LITELLM_LOCAL_MODEL_COST_MAP=true PYTHONPATH=src python -m pytest -q \
  tests/test_memory_loading.py tests/test_memory_index.py \
  tests/test_project_instructions.py tests/test_progressive_context.py
```

测试使用 Mock 模型和临时项目/home，无 LLM API 请求；真实按需 bash 读取测试需要 macOS sandbox-exec。
