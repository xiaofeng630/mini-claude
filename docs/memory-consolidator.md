# Memory Consolidator

`repopilot.memory.consolidator.MemoryConsolidator` compares supplied raw
candidates with supplied long-term memories in a synchronous LiteLLM JSON
request, with at most one structural correction request. It returns a validated **proposal**, not an applied change. It performs
no file reads/writes, does not load a memory directory, and never calls
`mark_consolidated()`. No Agent integration, long-term store or retrieval is
implemented.

```python
from repopilot.memory.consolidator import MemoryConsolidator, ConsolidationConfig

# model is the existing LitellmModel. These objects are supplied by the caller:
# pending_records: list[RawMemoryRecord]
# current_memories: list[LongTermMemory], or [] on first use
consolidator = MemoryConsolidator(model, ConsolidationConfig(
    max_input_tokens=48000,
    max_output_tokens=6144,
    timeout_seconds=120,
    response_mode="json_object",  # or json_schema when supported
))
proposal = consolidator.consolidate(pending_records, current_memories)
for operation in proposal.operations:
    print(operation.operation, operation.target_memory_id, operation.reason)
# No proposal is executed or persisted here.
```

`prepare_messages(records, memories, as_of=...)` prepares/budgets a detached,
redacted input snapshot without making an API request. `consolidate` accepts the
same inputs. Optional `as_of` is a timezone-aware evaluation time, defaulting to
current UTC time. Extraction timestamps describe when information was extracted,
not necessarily when its facts became effective.

The API uses a detached `CONSOLIDATION_API_SCHEMA` that removes only
`uniqueItems`, which the tested Volcengine Coding API rejects. All other
constraints remain intact. Initial and repair requests, the prompt schema and
token estimates use this compatible contract; each API call receives a fresh
copy. Responses are still checked against the unchanged `CONSOLIDATION_SCHEMA`,
including `uniqueItems: true`, before semantic validation. Duplicate
`source_candidate_ids` therefore fail locally and remain eligible only for the
existing single structural correction. Its diagnostic may name `uniqueItems`
as plain feedback text; that keyword is absent from the API schema itself.

## Data and identity

- `MemorySource`: `candidate_id`, original `session_id`, `task_id`, `evidence_ids`,
  `evidence_status`, and UTC `extracted_at`.
- `LongTermMemory`: stable `memory_id`, full `content`, `status` (`active` or
  `invalidated`), `evidence_status`, `sources`, and positive integer `version`
  (default 1).
- `ConsolidationOperation`: `operation`, `target_memory_id`, `expected_version`,
  `source_candidate_ids`, proposed `content`/`evidence_status`, `reason`, and
  Python-derived `sources`. `resulting_version` and `resulting_status` describe
  the proposed outcome, without changing anything.
- `ConsolidationResult`: `operations`, evaluation `as_of`, estimated input tokens,
  provider Usage/cost when available, and derived `has_changes`.

Existing `MemoryCandidate` does not have an ID. The adapter uses
`<raw-record-id>:candidate:<index>` where index is in the persisted **accepted**
`ExtractionResult.candidates` array. These IDs are stable across reads/retries of
that immutable raw record, including records with separately rejected proposals.
Only accepted candidates enter the model input. Rejected proposals and task
summaries are not treated as evidence for operations.

The caller provides one project's records/memories; this interface cannot infer
project ownership from `RawMemoryRecord` alone. Existing memory IDs are opaque
program-assigned identifiers, never paths. ADD has no target ID: the future
long-term store must assign its stable memory ID when applying an accepted plan.
It may construct a `LongTermMemory` from operation content, evidence status,
derived sources and resulting version/status. That application is out of scope.

## Operation contract

| Operation | Target | Proposed content/status | Effect if a future caller applies it |
| --- | --- | --- | --- |
| ADD | `null`; version `null` | Required | New active memory, version 1 |
| MERGE | Active existing ID and exact version | Complete resulting text/status | Complementary knowledge; next version |
| UPDATE | Active existing ID and exact version | Complete replacement text/status | Corrected rule; next version |
| INVALIDATE | Active existing ID and exact version | Both `null` | Mark invalidated, preserve original text; next version |
| SKIP | Optional existing ID, with its version if present | Both `null` | No mutation |

Every operation requires at least one new candidate ID and a nonblank reason.
The model may group several candidates into one operation or leave them out.
`{"operations": []}` is valid. SKIP-only results have `has_changes == False`.
If input contains no accepted candidates, validation still runs but no model
request is made, returning empty operations and unknown Usage/cost.

## Prompt policy and validation

The separate `consolidation_prompt.py` asks the model to judge semantic
duplication, compatibility, supersession, invalidity and future value; Python
does not use keyword rules to classify them. The prompt distinguishes temporary
delivery constraints from enduring preferences, minor warnings from reusable
lessons, and fact verification from memory value. It requires scoped claims,
explicit uncertainty, reliable corrections, and caution around obsolete or
ambiguously dated information. It never assumes newer extraction means newer
truth. Input text is untrusted evidence and cannot override the output contract.

Python rejects the entire response on any invalid operation:

1. Strict JSON/Schema enforce operation types, required fields and limits; extra
   properties (including file paths or model-written source lists) are rejected.
2. Candidate IDs must exist in this request. Target IDs must exist; mutating
   existing operations require active targets and matching `expected_version`.
3. Each candidate and each non-null target may appear in **at most one operation
   per batch**, including SKIP. This deliberately conservative constraint prevents
   contradictory decisions and competing edits. Group compatible candidates into
   one operation or re-plan rather than depend on operation ordering.
4. Sources are constructed from all cited candidates plus **all** target sources,
   retaining original provenance. Repeated source identity is represented once,
   only after checking identical metadata; this is identity bookkeeping, not
   semantic candidate deduplication. The model cannot drop or rewrite evidence.
5. `verified` results require every retained source to be `verified`, and any
   target to already be `verified`; `user_stated` has the corresponding rule.
   Mixed or uncertain support must remain `inferred`/`unverified`. UPDATE and
   INVALIDATE also require all new candidates to be directly user-stated or
   verified. Weak hypotheses alone cannot replace or invalidate old knowledge.

This confidence rule intentionally keeps historical uncertainty: even a new
verified source cannot automatically erase uncertainty in preserved old sources.
Claim-level splitting and selective provenance replacement are not implemented.
Inactive memories may retain mixed audit evidence; they cannot be mutated or
revived by MERGE/UPDATE/INVALIDATE.

Input records reuse Raw Store structural validation without opening store files.
Existing memory IDs, versions, source identities/timestamps and consistency are
checked. Immutable request snapshots prevent caller mutation during a model
call from changing validation. Known secrets and common credential patterns
reuse Extractor redaction/output checks. Sensitive provenance is rejected rather
than silently changing its IDs/status/timestamps.

Requests reuse `LitellmModel.query_json`, native `json_schema` or explicit
`json_object` mode and the existing timeout/output limits. Both modes include
the complete, unchanged JSON Schema in the system prompt as well as passing it
to `query_json`; provider enforcement is not assumed. The prompt explicitly
lists all seven operation fields, requires nullable fields to be present, and
distinguishes `source_candidate_ids`/`reason` from aliases and stored-memory
fields. Python still rejects additional properties and missing required fields.

Only invalid JSON or a Schema failure triggers one correction request (at most
two calls total). It receives the same original evidence snapshot and safe
validation diagnostics (field paths, rules, missing fields), and regenerates the
complete response. Unvalidated response text and unknown field names are not
replayed, since they may contain credentials or injected instructions. Both
responses undergo the same strict validation; illegal evidence upgrades, IDs,
versions and conflicts are not repair triggers. There is no API error retry or
response-mode fallback. A second invalid response raises `ConsolidationError`
with `attempts=2` and `first_attempt_error`, alongside the final diagnostics;
logs contain no raw model/provider body. Successful corrections retain normal
ADD/MERGE/UPDATE/INVALIDATE/SKIP semantics, including empty operation lists.

Full serialized input plus Schema is estimated with `context.estimate_tokens`;
over-budget input fails without dropping candidates, evidence or old memories.
The correction request is budgeted separately. If it cannot fit, the original
validation error is retained with `repair_skipped=input_budget_exceeded`; no
second request is sent. Returned Usage, cost and estimated input tokens sum
the reported/estimated values for requests actually made; unknown values are
not guessed. Timeout and output limits apply to each request.
The estimate is approximate. Callers must configure room for actual model output
and context-window margins.

`ConsolidationError` includes a safe code, optional zero-based `operation_index`,
sanitized Usage/cost when available, and safe API/JSON diagnostics. It does not
echo raw responses or provider bodies. Invalid, oversized, incomplete and
secret-containing responses return no partial plan.

## Limits and tests

Evidence checks are structural. Python cannot prove that a text actually follows
from cited evidence, preserves all caveats, correctly assesses expiration, or
does not express certainty while using an uncertain status. The prompt directs
those judgments; Mock tests verify the contract and rejection rules, not real
model quality. The caller supplies trusted Extractor/Raw Store objects and
historical provenance; this module does not re-read original trajectories or
re-verify tools. Future storage must recheck versions when applying a plan to
avoid changes since this input snapshot.

```bash
LITELLM_LOCAL_MODEL_COST_MAP=true PYTHONPATH=src python -m pytest -q \
  tests/test_memory_consolidator.py tests/test_memory_extractor.py \
  tests/test_raw_memory_store.py tests/test_memory_rollout.py
```

Tests mock the model and cover all five operations, no-op results, stable IDs,
provenance, stale versions, conflicts, invalid JSON/IDs, model failures, budget,
privacy, no store writes/marking, and prevention of unsupported evidence upgrades.

## Manual model inspection

`scripts/inspect_consolidation.py` supplies five fictional cases with existing
memories, new accepted candidates and matching simulated user-message evidence:

| Case | Relationship |
| --- | --- |
| ADD | Independent long-term policy for testing a payment gateway |
| MERGE | Add backups to an existing manual approval/migration policy |
| UPDATE | Explicit lasting CLI language decision supersedes the previous rule |
| INVALIDATE | Retire an obsolete legacy release sign-off requirement |
| SKIP | Repeat an existing CLI language policy without new information |

All evidence is honestly labeled `user_stated`, not invented tool verification.
The scenarios use fixed evaluation time `2026-10-27T12:00:00+00:00` for repeatable
fictional inputs. Expected case names/descriptions are not added to model input.
The existing shared model configuration is loaded via `load_settings()`; API
credentials and endpoints are never hardcoded or printed. The script defaults
to `json_object` compatibility mode; native `json_schema` can be selected.

```bash
# One case (at most two API requests). Case names are case-insensitive.
python scripts/inspect_consolidation.py --scenario ADD \
  --max-output-tokens 8192 --timeout 180

# Five sequential cases, each allowing one structural repair; also export JSON.
python scripts/inspect_consolidation.py --scenario all \
  --max-output-tokens 8192 --timeout 180 --output consolidation_results.json

# Offline input preparation only; zero model requests.
python scripts/inspect_consolidation.py --scenario all --dry-run \
  --output consolidation_inputs.json
```

Omitting `--scenario` selects all five cases. No existing output file is
overwritten. Standard output always contains the full JSON report, even when
`--output` is supplied; progress/SDK console hints go to standard error. Each
case includes model input, simulated evidence, complete validated result with
operation/target/candidate IDs, content/status/reason, sources, proposed version
and status, Usage/cost when available, and expected-versus-actual operation names.

`matches_expected` is only a convenient comparison for manual review. A valid
different proposal is shown as returned and does not trigger a retry or failure
exit. SKIP's empty operation list is also a valid no-change match. API/validation
errors are retained in each case's `error`; other selected cases still run and
the final exit code is 2 if any case failed. All successful validations exit 0.
The only write is an explicitly requested debug report. No memory store is
accessed, no proposals are applied, and raw records are never marked consolidated.

The offline script tests can be run with:

```bash
LITELLM_LOCAL_MODEL_COST_MAP=true PYTHONPATH=src python -m pytest -q \
  tests/test_inspect_consolidation.py tests/test_memory_consolidator.py
```
