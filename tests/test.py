from collections import Counter
from repopilot.memory.rollout import build_rollouts

path = "/Users/liuzizhen/Projects/99bbf75822a04c189c3a0e528017adda.jsonl"

rollouts = build_rollouts(path)

print("rool::", rollouts)

for i, rollout in enumerate(rollouts, start=1):
    print(f"\n========== 任务 {i} ==========")
    print("任务内容：", rollout.task)
    print("执行状态：", rollout.status)
    print("事件数量：", len(rollout.events))
    print("异常数量：", len(rollout.issues))
    print("事件类型：", Counter(e.kind for e in rollout.events))

    for event in rollout.events:
        if event.kind in {
            "compaction",
            "microcompaction",
            "context_update",
        }:
            print(
                f"第{event.source_line}行",
                event.kind,
                event.provenance,
            )