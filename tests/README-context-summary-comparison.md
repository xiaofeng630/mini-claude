# 上下文摘要对比实验

`compare_context_summaries.py` 是独立 CLI，不进入 Agent Loop，也不执行工具。它从 JSONL 的指定 `compaction` 事件读取 `archived_messages`，用当前 `src/repopilot/context.py` 的 `summary_source()` 和 `SUMMARY_INSTRUCTION` 重建摘要请求；调用时仅使用相同的两条消息及相同的 `max_tokens`。默认只准备输入，不产生 API 调用。

## 配置

创建一个本地 JSON 文件，例如 `models.json`：

```json
{
  "models": [
    {
      "name": "kimi-code",
      "model": "openai/kimi-k2.7-code",
      "api_base": "https://YOUR-KIMI-OPENAI-COMPATIBLE-ENDPOINT/v1",
      "api_key_env": "KIMI_API_KEY"
    },
    {
      "name": "general-model",
      "model": "openai/YOUR-MODEL-ID",
      "api_base": "https://YOUR-PROVIDER-ENDPOINT/v1",
      "api_key_env": "GENERAL_API_KEY"
    }
  ],
  "context": {}
}
```

模型标识和地址请按实际服务商填写。`api_key_env` 只写变量名；密钥放在环境变量中。若原运行使用自定义上下文设置，可在 `context` 中填写 `ContextSettings` 字段。原始日志的模型配置通常不会随事件保存，`--window` 应与当时 `max_context_tokens` 一致。

## 运行

在仓库根目录使用项目已安装依赖的 Python 环境：

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python tests/compare_context_summaries.py \
  --log /path/to/session.jsonl --step 24 --window 48000 \
  --output-dir /path/to/results
```

检查 `input.json` 中的 `request`、SHA-256 和重建差异后，再运行模型：

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python tests/compare_context_summaries.py \
  --log /path/to/session.jsonl --step 24 --window 48000 \
  --config /path/to/models.json --output-dir /path/to/results \
  --output-tokens 4096 --repeats 3 --run
```

`--temperature` 可统一设置采样温度；默认不发送该参数，与现有 `LitellmModel.summarize()` 一致。不同服务商仍可能使用不同的默认值、tokenizer 和推理机制，不能据此断言参数完全相同。脚本不会自动重试失败调用，失败仍计入该轮并写入异常信息。

## 产物与解释

- `input.json`：重建请求、事件定位、参数、差异和请求哈希。包含原始历史，可能含敏感内容。
- `<model>-<run>.json`：完整 SDK 响应（包括接口返回的 `reasoning_content`、`finish_reason` 和原始 `usage`）及异常、指标。
- `<model>-<run>.md`：该轮摘要正文，便于人工并排阅读。
- `summary.csv`：栏目数量、缺失栏目、字符数、UTF-8 字节数、输入与输出 Token、输出/输入 Token 比例、耗时等。Token 数来自各接口实际 `usage`；缺失时留空。

七个栏目只检测英文标题是否存在。结构完整不等于关键任务状态保存完整；需要人工比较用户目标、已完成工作、错误、待办和下一步行动。`compression_ratio` 是输出 Token / 输入 Token，越小代表压缩越强，不直接代表质量。日志中的原始摘要请求文本和当时精确 `max_tokens` 没有落盘，因此此脚本是按源码重建，不能声称逐字复现。JSONL 的 `archived_messages` 与紧随其后的 `context_update.before_messages` 一致时，`input.json` 会标记 `before_messages_verified=true`。

提供的 VisionFlow 日志在 Step 24 找到一条压缩事件，含 43 条旧消息；用 `--window 48000` 准备输入时验证了归档消息与压缩前快照一致。该日志原调用报告 `prompt_tokens=20428`；脚本的本地保守估算为 `26786`，两者使用不同计数方式，不能据此推断原始请求相同。尚未调用线上模型。
