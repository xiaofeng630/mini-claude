# Raw Memory Store

`repopilot.memory.raw_store.RawMemoryStore` persists independent extraction
records. It never calls a model, reads session journals, filters memory value,
deduplicates candidates, merges results, or writes consolidated memory files.
The Agent loop and existing extraction APIs are unchanged.

```python
from pathlib import Path
from repopilot.memory.raw_store import RawMemoryStore

store = RawMemoryStore(Path("/path/to/project"))
# rollout supplies the source identity; result is an ExtractionResult.
saved = store.save(rollout.session_id, rollout.task_id, result)
loaded = store.get(rollout.session_id, rollout.task_id)  # None if missing
pending = store.list_unconsolidated()
marked = store.mark_consolidated(rollout.session_id, rollout.task_id)
```

`save` optionally accepts `extracted_at`, a timezone-aware `datetime` supplied by
the caller. It is normalized to UTC; if omitted, the current save time is used.
`mark_consolidated` records the current UTC time without changing the extraction.
It is only a state marker, not an implementation of consolidation.

## Layout and identity

The store reuses `project_storage_path`/`project_storage`, including the resolved
project-path hash and private directory permissions:

```text
~/.repopilot/projects/<project-name-and-hash>/
└── memory/
    └── raw/
        └── <sha256-of-session-and-task>.json
```

The full SHA-256 of the JSON-encoded `[session_id, task_id]` identifies a record.
Session identity prevents collisions when two sessions use the same Task ID;
tuple encoding prevents ambiguous concatenation. Special characters in IDs are
data and never interpreted as paths. Callers supply only the project and optional
test `home`; neither model output nor candidate contents select file paths.

Each `RawMemoryRecord` contains:

| Field | Meaning |
| --- | --- |
| `schema_version` | Storage format version, currently 1 |
| `record_id` | Stable hash used in the filename |
| `session_id`, `task_id` | Original task identity |
| `extracted_at` | UTC extraction timestamp, defaulting to save time |
| `extraction` | Full `ExtractionResult`, using the existing candidate/usage types |
| `consolidated_at` | UTC marker, or `null` when pending |

`record.consolidated` is derived from `consolidated_at`. Summary, candidate order,
content, evidence IDs/statuses, API usage/cost and rejected-candidate diagnostics
are preserved. Rejected proposals stay in `extraction.rejected_candidates`, never
in the accepted list. Empty candidates are valid and still retain the summary.
Returned objects are detached snapshots; mutating their lists does not update
the stored file.

## Duplicate saves and reads

The first saved extraction is retained. Saving the same session/task with an
equal `ExtractionResult` returns the existing record, including its original
timestamps and consolidation marker. Different extraction data raises
`RawMemoryConflictError`; there is no implicit overwrite or candidate merging.
This comparison is structural idempotency, not semantic memory deduplication.

Reads do not create directories. `get` returns `None` for a missing record;
marking a missing record raises `FileNotFoundError`. `list_unconsolidated` returns
pending records ordered by extraction time, then record ID. It ignores temporary
files, but reports corrupt JSON records or invalid JSON filenames explicitly.
Repeated sequential marking returns the original consolidation timestamp.

## Validation and atomic writes

The record envelope and extraction fields are structurally validated, reusing
the existing extraction Schema for summary/candidates. Reads also validate the
filename/identity, version, UTC timestamps, numeric metadata and strict JSON
(including duplicate keys and non-finite numbers). Invalid data raises
`RawMemoryFormatError` without echoing private contents. The store does not
re-evaluate memory value, evidence entailment, or whether IDs exist in the source
rollout; those remain Extractor responsibilities.

New records use a mode-0600 temporary file in the same directory. The file is
flushed and fsynced before atomic, create-only publication with `os.link`.
Concurrent identical saves converge on one record; differing saves conflict.
Status updates use a flushed temporary file and `os.replace`, so readers see a
complete old or new JSON record. The directory is fsynced after publication.
Temporary files are cleaned up on ordinary exceptions. A process crash can leave
an ignored `.raw-*.tmp` file; it never becomes a partial JSON record.

As with other filesystem operations, an error after publication (for example,
directory fsync failure) can occur after the record is visible; inspect/retry the
same identity rather than assume nothing was saved. Concurrent status markers
may retain the last published timestamp; they cannot reset the consolidated
state or overwrite extraction contents. This is local filesystem storage, not a
distributed transaction/locking service.

Storage directories and record files reject symbolic links. No old memory files,
session JSONL records, checkpoints or Git history are loaded or cleaned up.
Tests pass an isolated `home`; no real user storage or LLM API is used.

```bash
LITELLM_LOCAL_MODEL_COST_MAP=true PYTHONPATH=src python -m pytest -q \
  tests/test_raw_memory_store.py tests/test_memory_extractor.py \
  tests/test_memory_rollout.py tests/test_storage.py
```
