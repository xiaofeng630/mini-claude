# Long-Term Memory Store V1

`repopilot.memory.long_term_store.LongTermMemoryStore` applies a supplied
`ConsolidationResult` to one project's local JSON snapshot. It reuses the
Consolidator's data classes, structural operation/confidence validators, the
Raw Store, and existing project storage paths. It makes no model calls and has
no Agent loop integration, Markdown memory export or semantic retrieval.

```python
from pathlib import Path
from repopilot.memory.long_term_store import LongTermMemoryStore

store = LongTermMemoryStore(Path("/path/to/project"))
active = store.list_active()                 # list[LongTermMemory]
memory = store.get("memory-id")              # also returns invalidated memories
preview = store.preview(consolidation_result)  # read-only before/after snapshots
applied = store.apply(consolidation_result)
recovered = store.recover_pending()          # retry Raw acknowledgements only
```

Constructing, querying or previewing the store does not create directories.
`home=...` can be injected for isolated tests. Apply/recovery take a standard
library POSIX `fcntl.flock` writer lock; V1 targets the project's macOS/Linux
environment. Reads see atomic snapshots; apply rechecks versions under the lock.

## Layout and data

```text
~/.repopilot/projects/<project-name-and-hash>/memory/
├── raw/<raw-record-id>.json
├── long_term.json
└── .long-term.lock
```

The snapshot contains:

- `schema_version`: currently 1.
- `updated_at`: UTC commit time, unchanged on idempotent retries.
- `memories`: existing `LongTermMemory` records with `memory_id`, `content`,
  `status`, `version`, `evidence_status` and all historical `sources`.
- `processed_candidates`: durable processing receipts keyed by candidate ID.
  Each receipt includes an operation fingerprint, operation type, resulting
  memory ID (possibly null for SKIP), and the exact original `MemorySource`.

Memory and receipt changes always share **one** atomic snapshot write. Model
output cannot choose a storage path. ADD IDs are program-generated SHA-256
identifiers based on the sorted source candidate IDs. Existing IDs never change.
Directories are mode 0700 and new snapshot files are mode 0600; symlink paths
and linked/non-regular lock files are rejected.

## Validation and execution

1. Detach/validate the full result, including Schema, operation properties and
   source shapes. JSON exports from `inspect_consolidation.py` are supported by
   `consolidation_result_from_dict(data)`; computed result properties are checked
   rather than trusted.
2. Resolve each **new** candidate's source from this project's actual Raw Store.
   Candidate indices must exist. Compare submitted sources with canonical Raw
   sources plus all old target sources: no missing, additional or altered evidence
   is accepted. Historical memory provenance is checked against durable receipts.
3. Reuse Consolidator operation validation against the current snapshot. MERGE,
   UPDATE and INVALIDATE need active targets and exact `expected_version`; SKIP
   also checks its target version if one is supplied. Confidence cannot be
   upgraded beyond retained evidence. A target/candidate can only occur once per
   batch. Any failed operation rejects the entire batch before publication.
4. ADD creates a version-1 active memory; MERGE/UPDATE write the full proposed
   body and increment its version; INVALIDATE preserves the original body and
   evidence status, adds audit sources, marks invalidated and increments its
   version. SKIP leaves memory contents unchanged but persists its receipt.
5. Write the complete snapshot to a same-directory temporary file, flush/fsync,
   then `os.replace` and fsync the directory. The old snapshot remains intact on
   pre-replacement failures; readers never see a partial JSON record. Ordinary
   failures clean up the temporary file; orphan crash temporaries are ignored.
6. Only after durable publication, acknowledge eligible Raw Records. Their entire
   accepted candidate array must have receipts. Omitted candidates are not
   silently counted as SKIP. A record with partly handled candidates stays
   unmarked until the remainder is explicitly processed.

The store retains evidence, not a full archive of every previous memory body.
Raw Records retain the original extraction data. There is no new semantic value,
duplicate or conflict classification here; textual meaning/entailment still
depends on the Consolidator. Structural validation cannot prove a claim true.

## Idempotency and crash recovery

An identical committed operation is recognized **before** checking its now-stale
target version, so replay does not increment versions or create another memory.
Operation reasons, provider Usage and evaluation time do not change processing
identity; candidate/source ordering is normalized for fingerprints. Changes to
the actual action, target, expected version, content, status or provenance
conflict with an existing decision. Partly overlapping candidate groups also
conflict rather than being partially applied. Use new candidate evidence for a
new decision; this API does not rewrite committed receipts.

If memory publication succeeds but Raw marking fails or the process crashes,
the snapshot's receipts are sufficient to recover: retry `apply` with the same
result, or call `recover_pending()` without the original result. No model call
or memory reapplication is needed. Several Raw files can be acknowledged
independently; a crash midway through acknowledgements resumes the remainder.

`MemoryStoreResult` reports applied/replayed counts, memory IDs in input operation
order, `marked_raw_record_ids`, `unmarked_raw_record_ids`, and `raw_mark_errors`.
Marked IDs include already-confirmed acknowledgements. Partly handled records
are unmarked without an error. Raw write/missing/changed errors are explicit
pending work **after a successful memory commit**; do not assume they mean a
rollback or regenerate a replacement proposal.

An error after `os.replace` (e.g. directory fsync failure) can leave a complete
snapshot visible, while durability is uncertain. No Raw marking is attempted on
that failing path. Retry/recovery re-syncs the snapshot and directory before
marking. Never infer that no memory was committed merely from an I/O exception.
Corrupt snapshots are reported, never reset or silently overwritten.

An empty operation list provides no source identities to acknowledge. It makes
no new memory/receipt changes and does not mark unknown or empty-candidate Raw
Records. This deliberately avoids claiming completion without a durable decision.

## Read-only debugging

The independent script accepts either a plain `ConsolidationResult` JSON or the
JSON report from `inspect_consolidation.py`. It does not call an LLM, apply any
proposal, or mark Raw Records.

```bash
# Real project snapshot + canonical Raw Records: show proposed file changes only.
python scripts/inspect_memory_store.py consolidation_result.json \
  --repo /path/to/project --output memory_preview.json

# A report containing multiple cases: choose one, using actual project state.
python scripts/inspect_memory_store.py consolidation_results.json \
  --scenario ADD --repo /path/to/project

# Use the report's fictional baseline and input; no project storage is accessed.
python scripts/inspect_memory_store.py consolidation_results.json \
  --scenario UPDATE --use-report-input --output simulated_update.json
```

Reports include per-memory `changes` plus full before/after snapshots, including
receipt changes. Top-level `applied` is always false; preview counts describe
operations that **would** be applied. In report-input mode, baseline receipts
are synthetic bookkeeping for the supplied old memories; this is not a production
import API. Do not write the simulation snapshot into actual storage. Only an
explicit `--output` writes a debug report, with exclusive creation.

Tests use temporary project homes and no real model API:

```bash
LITELLM_LOCAL_MODEL_COST_MAP=true PYTHONPATH=src python -m pytest -q \
  tests/test_long_term_memory_store.py tests/test_inspect_memory_store.py \
  tests/test_raw_memory_store.py tests/test_memory_consolidator.py
```
