# Rollout Builder

`repopilot.memory.rollout` is a read-only, standard-library module for preparing
execution traces. It makes no model calls, writes no files, and is not connected
to the Agent loop. It does not select, extract, consolidate, persist, or retrieve
memories.

```python
from pathlib import Path
from repopilot.memory.rollout import build_rollouts

rollouts = build_rollouts(Path("session.jsonl"))
for rollout in rollouts:
    print(rollout.task_id, rollout.task, rollout.status)
    for event in rollout.events:
        if event.kind in {"message", "tool_call", "tool_result"}:
            print(event.step, event.role, event.content)
    print(rollout.issues)
```

The returned list is ordered by task start. Select an individual task by its
`task_id` or list position; task text is not unique. Repeated identical user tasks
produce separate rollouts. A failed task followed by `Agent.run(resume=...)`
continues the same rollout, retaining both failure and recovery checkpoints.

## Data

- `MemoryRollout`: session ID, task ID/text, latest recorded status, events,
  final summary, error, and structural issues. Unknown task text is `None`;
  an outcome without a final checkpoint is `unknown` or the recorded `running`.
- `RolloutEvent`: stable event ID, original record ID, one-based JSONL line,
  JSON pointer, event kind/role/content, step, tool name/ID, linked call event ID,
  original tool-call record reference, provenance, and source data.
- `RolloutIssue`: structural diagnostic code and original record ID/line.

`provenance` is `message` for an original message record, `snapshot_append` for
an appended message recovered from a context refresh, or `record` for metadata
and standalone tool-call records. Embedded calls inherit their message's
provenance and have their own JSON pointer, such as `/message/tool_calls/0`.
`data` preserves the source payload; non-string message content is also exposed
as JSON text in `content`. Metadata has empty `content` and retains its record in
`data`, so snapshots and summaries can be inspected without treating them as
original conversational evidence.

Event IDs combine session ID, original line, original record ID when present,
and JSON pointer. They are deterministic for an unchanged file and remain stable
when new lines are appended. Rewriting/reordering lines changes these IDs. A
missing session ID falls back to the file stem and is reported in `issues`.

## Reconstruction

1. Parse JSONL in append order, retaining actual line numbers and checking record
   IDs/session IDs/parent links. Do not sort by timestamps.
2. Group checkpoint records through the next `state`. Identify task starts from
   the writer's user-message wrappers (`Project directory: …\nTask: …` and
   `Task: …`). Other user-role messages, including format-retry and interruption
   notices, remain in the current task. Use `state.current_task` as a diagnosed
   fallback when its original task message is absent.
3. Preserve original `message` records. Expand embedded tool calls with distinct
   IDs. A standalone `tool_call` record confirms the existing call rather than
   creating a duplicate; action-only legacy calls remain supported.
4. Within each task, link results through `tool_call_event_id` first, otherwise
   through an unambiguous `tool_call_id`. Missing, conflicting, or ambiguous links
   remain unresolved. Tool results inherit a linked call's name and step. Steps
   come from explicit model-call references; unavailable steps remain `None`.
5. Apply recorded `state` outcomes and retain all intermediate checkpoints as
   metadata. A partial continuation does not inherit a stale terminal outcome.

## Context changes and incomplete evidence

The builder does not use `session_log.replay()` or the reduced current context
as its execution history. Original append-only messages survive output limiting,
microcompaction, and summarization. Their full logged bodies stay in the rollout.
`compaction`, `microcompaction`, `tool_output_limit`, and `context_update` remain
metadata; archived messages and synthetic summaries are not added again.

A task-start instruction refresh or Skill expiry can cause `save()` to put a new
user task only in `context_update`. When the previous context matches the new
snapshot's prefix (allowing existing system/tool-message refreshes), only the
new suffix is emitted, with `snapshot_append` provenance. Transformation
checkpoints never introduce new original messages this way.

If snapshots cannot be reconciled, original messages are absent, a tool body was
already compacted, or the log begins mid-chain, `issues` preserves the evidence
gap. Available snapshots/archives remain inspectable in metadata. The builder
does not fabricate missing messages or open `output_file` paths.

## Limits

- An entire file is processed in memory; this is not a streaming/incremental API.
- Task detection follows today's writer conventions, which contain no explicit
  task ID. An incomplete log may make repeated identical tasks impossible to
  distinguish; missing boundaries are reported rather than invented.
- Unknown event types are retained as metadata. Missing/invalid fields are
  diagnosed where reconstruction requires them. Invalid JSON, non-object rows,
  mixed session IDs, and old single-object session snapshots raise
  `RolloutFormatError` rather than silently yielding a partial trace.
- Structural diagnostics describe evidence availability, not task quality,
  successful practices, failures worth remembering, or memory eligibility.
