#!/usr/bin/env python3
"""分析 mini-claude JSONL 运行日志（只读，标准库，无第三方依赖）。"""
import argparse
import json
from pathlib import Path


def analyze(path: Path):
    events = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    calls = [e['record'] for e in events if e.get('type') == 'model_call']
    compactions = [e['record'] for e in events if e.get('type') == 'compaction']
    last_state = next((e for e in reversed(events) if e.get('type') == 'state'), {})
    usage_records = [r.get('usage') for r in calls + compactions]
    token_keys = ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cache_read_tokens', 'cache_write_tokens')
    totals = {key: sum(u.get(key) or 0 for u in usage_records if isinstance(u, dict)) for key in token_keys}
    counts = {key: sum(isinstance(u, dict) and u.get(key) is not None for u in usage_records) for key in token_keys}
    print(f'日志: {path}')
    print(f'最终状态: {last_state.get("status", "未知")} | 步数: {last_state.get("steps", "未知")}')
    print(f'模型调用: {len(calls)} | 工具调用: {sum(e.get("type") == "tool_call" for e in events)} | 压缩次数: {len(compactions)}')
    print('Token 使用量（API 已报告数据，包括摘要调用；缺失 usage 不计入）：')
    for key in token_keys:
        print(f'  {key}: {totals[key]:,} （有报告记录 {counts[key]} 条）')
    print(f'模型调用累计耗时: {sum(x.get("duration_seconds", 0) for x in calls):.2f} 秒')
    print(f'压缩调用累计耗时: {sum(x.get("duration_seconds", 0) for x in compactions):.2f} 秒')
    for i, r in enumerate(compactions, 1):
        before = r.get('estimated_tokens_before')
        after = r.get('estimated_tokens_after')
        ratio = f'{(1-after/before)*100:.1f}%' if isinstance(before, (int,float)) and before else '未知'
        print(f'\n压缩 #{i}: step={r.get("step")}, reason={r.get("reason")}')
        print(f'  估算 token: {before:,} -> {after:,} | 压缩率: {ratio}' if isinstance(before,int) and isinstance(after,int) else f'  估算 token: {before} -> {after}')
        print(f'  耗时: {r.get("duration_seconds")} 秒')
        print(f'  历史消息条数（不含 system）: {len(r.get("archived_messages", []))}')
        summary_file = path.parent / f'{path.stem}_compaction_{i}_summary.txt'
        summary_file.write_text(r.get('summary', ''), encoding='utf-8')
        print(f'  摘要文件: {summary_file}')
    if not compactions:
        print('\n注意：本次任务没有触发压缩，不能据此比较压缩质量。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('log', type=Path, help='mini-claude 的 JSONL 日志路径')
    args = parser.parse_args()
    analyze(args.log)
