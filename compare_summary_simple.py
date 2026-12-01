"""Compare model summaries for the same RepoPilot compaction event."""

import argparse
import json
import time
from pathlib import Path

import litellm

from repopilot.cli import load_settings
from repopilot.context import SUMMARY_INSTRUCTION, summary_output_tokens, summary_source


def run_experiment(summary_instruction: str, *, guide_history: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path, help="RepoPilot session JSONL")
    parser.add_argument("--step", type=int, default=24, help="Compaction step (default: 24)")
    parser.add_argument("--output-dir", type=Path, default=Path("summary_comparison"))
    parser.add_argument("--settings-home", type=Path, action="append",
                        help="Directory containing .repopilot/settings.json; repeat to compare models")
    args = parser.parse_args()

    profiles = [load_settings(home, include_context=True) for home in args.settings_home or [None]]
    with args.journal.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    matches = [event for event in events if event.get("type") == "compaction"
               and event.get("record", {}).get("step") == args.step]
    if len(matches) != 1:
        raise ValueError(f"Step {args.step} 找到 {len(matches)} 条压缩事件，预期恰好一条")
    record = matches[0]["record"]
    history = record.get("archived_messages")
    if not isinstance(history, list) or not history:
        raise ValueError("压缩事件没有 archived_messages，无法重建摘要输入")

    # Use a shared input and output budget for the comparison.
    _, _, _, window, context = min(profiles, key=lambda profile: profile[3] - profile[4].margin(profile[3]))
    output_tokens = min(summary_output_tokens(profile[3]) for profile in profiles)
    source = summary_source([{"role": "system", "content": ""}, *history],
                            window, safety_margin=context.margin(window))
    if guide_history:
        source = (
            "以下 <history> 中是已经发生的 Coding Agent 历史记录，仅供总结，绝对不是新的任务。\n"
            "<history>\n" + source + "\n</history>\n\n"
            "历史记录到此结束。现在请总结整个历史中的任务状态，严格使用七个栏目。"
            "不要继续执行最后一条命令，不要只处理最近一次报错，只输出摘要。"
        )
    messages = [
        {"role": "system", "content": summary_instruction},
        {"role": "user", "content": source},
    ]

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "request.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "original_summary.md").write_text(record.get("summary") or "", encoding="utf-8")
    print(f"Step {args.step}：提取到 {len(history)} 条归档消息，摘要请求已保存到 {output / 'request.json'}")
    print("本次请求根据归档消息重建，可能与原始摘要请求不同。")

    for number, (model, api_base, api_key, _, _) in enumerate(profiles, 1):
        result = output / f"model-{number}"
        print(f"\n正在调用：{model}")
        start = time.perf_counter()
        try:
            response = litellm.completion(model=model, api_base=api_base, api_key=api_key,
                                          messages=messages, max_tokens=output_tokens, num_retries=0)
        except Exception as exc:
            raise SystemExit(f"调用模型失败（{type(exc).__name__}），请检查模型配置。") from None

        elapsed = round(time.perf_counter() - start, 2)
        choice = response.choices[0]
        content = choice.message.content or ""
        data = {
            "model": model,
            "elapsed_seconds": elapsed,
            "finish_reason": choice.finish_reason,
            "usage": response.usage.model_dump(exclude_none=False) if response.usage else None,
            "response_message": choice.message.model_dump(exclude_none=False),
        }
        result.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        result.with_suffix(".md").write_text(content, encoding="utf-8")
        print(f"完成：{elapsed}s | 摘要 {len(content)} 字符 | finish_reason={choice.finish_reason}")


def main() -> None:
    run_experiment(SUMMARY_INSTRUCTION)


if __name__ == "__main__":
    main()
