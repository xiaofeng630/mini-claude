# RepoPilot

RepoPilot is a local coding agent. It asks a model for one shell command at a time, runs each command automatically, and feeds the output back to the model. Each run saves its conversation as JSON.

## Install

Python 3.10 or newer is required. In your Python environment:

```bash
python -m pip install -e .
```

With the default sandbox enabled, RepoPilot uses the built-in `sandbox-exec`
on macOS and the system Bubblewrap package on Linux. For Ubuntu 22.04:

```bash
sudo apt update
sudo apt install bubblewrap
```

The Linux sandbox requires an executable `/usr/bin/bwrap` and permission to create user,
mount, and PID namespaces. Some container and security profiles restrict these
operations. Check the launcher on the target host with:

```bash
/usr/bin/bwrap --unshare-user --unshare-pid --unshare-ipc --die-with-parent \
  --cap-drop ALL --ro-bind / / --dev /dev --proc /proc -- /bin/true
```

With the sandbox enabled, shell commands fail closed if it cannot start. See the
[Bubblewrap documentation](https://github.com/containers/bubblewrap) for
namespace and mount behavior.

## CLI

```bash
cd /path/to/project
repopilot
```

RepoPilot uses the current directory as its workspace. Enter a task, wait for its summary, then enter another task in the same conversation. The agent keeps earlier tasks, command results, and summaries as context. It can answer questions directly without running a command or changing files. Press Ctrl-C while a task is running to stop that task and return to the prompt; commands already completed may have changed files. At the task prompt, type `/exit` or press Ctrl-D or Ctrl-C to leave.
The interactive task prompt supports long text and bracketed paste: paste a complete task, including multiple lines, then press Enter to submit it as one task. Redirected input remains one task per line. Model context budgets still apply after input.
The terminal shows a brief model-written progress update and the command for each step. The model context and JSON run record contain the command result or a preview with a reference to its archive.
Long-running commands such as training run in the foreground with no fixed 30-second timeout. RepoPilot prints a running notice every 30 seconds, waits for the command to finish, and then lets the agent report the result. Common background launch forms are rejected to prevent accidental detached training. Press Ctrl-C to stop the active command and return to the task prompt.

Run records are saved to `~/.repopilot/projects/<project-name>-<path-hash>/sessions/`, one append-only JSONL file per conversation. Each line has an event ID, session ID, parent event ID, timestamp, and type. Message events retain the original user, assistant, and tool messages; model-call events include token usage. Tool results link to tool calls by ID. A `context_update` event records the current model context when the existing compaction mechanism replaces it; earlier events remain in the file. The path hash keeps projects with the same name separate. Each project folder also has a `project.json` file containing its resolved path. The CLI prints the record path when the conversation starts. On launch, RepoPilot moves recognizable older JSON records from the shared `~/.repopilot/runs/` folder into their project folders; unrecognized records stay where they are.
Tool audit decisions are checkpointed when a command returns, raises a Python exception, or is interrupted with Ctrl-C. A forced process kill or system crash can happen before that checkpoint, so the JSONL file may then lack the latest decision or tool result; it is not a crash-safe transaction log.
Each record includes `model_calls` with per-step duration and API-reported token usage, plus `token_totals`. The CLI prints session totals after each task. Missing usage or cache fields are recorded as `null`, not estimated as zero.

The CLI takes no task or configuration arguments and has no step limit. The agent can run project tests as part of its task.

## Directory responsibilities

The target project is `Path.cwd().resolve()` when `repopilot` starts. Its path is
passed to both the execution environment and SkillManager; the Python package's
source or installation location does not select a workspace or runtime directory.

```text
~/.repopilot/
├── settings.json                      # Existing shared model configuration
├── skills/<name>/SKILL.md              # User skills, shared by projects
└── projects/<project-name>-<path-hash>/
    ├── project.json                   # Resolved target-project path
    ├── sessions/<session-id>.jsonl     # Append-only conversation records
    ├── downloads/                     # Partial downloads, created on demand
    ├── bash-outputs/                   # Raw Bash output archives, on demand
    └── tool-results/<artifact-id>/     # Tool messages archived for context cleanup

<target-project>/.repopilot/
└── skills/<name>/SKILL.md              # Project skills, override user names
```

The first submitted CLI task creates the user-level project metadata and session
directory. Exiting at the task prompt creates no session directory. Startup does
not create or populate either skills directory and does not modify `settings.json`.
Each Bash command gets a temporary scratch directory that is removed afterward.
Session metadata, partial downloads, and new output archives live under the user
runtime root; no new `.repopilot-tool-results/` directory is created in the target.
An explicitly supplied `Agent.run(output=...)` path remains honored by the library.

The source repository's `.repopilot/skills/code-review/SKILL.md` is a legitimate
project example, not a global data directory. Keep it if you want that skill when
working on RepoPilot itself. To reuse it in `visionflow-ai`, install a user copy
or a copy in that target's skills directory using the manual instructions below.
Existing target logs and output archives are preserved; do not delete old archives
while a saved session still references them. See
[the directory audit](docs/directory-layout-audit.md) for the observed local layout.

## Model settings

RepoPilot and the summary experiment scripts use the same
`~/.repopilot/settings.json`. To initialize it from the
[example configuration](.repopilot.example.json):

```bash
mkdir -p ~/.repopilot
(umask 077; cp -n .repopilot.example.json ~/.repopilot/settings.json)
```

Replace `model` with your LiteLLM model identifier, `api_base` with your
provider's API base URL, and `api_key` with your credential in the private
settings file. Set `max_context_tokens` and the output reserve to match your
provider and model. RepoPilot reads the shared configuration before asking for
a task. If you have an older project-root `settings.json` or `.repopilot.json`,
transfer its values into the shared file. The root `.repopilot.json` stays
Git-ignored.

The example file leaves `reasoning` empty. For Alibaba Cloud Token Plan with
`openai/glm-5.2`, you can set these fields in the shared settings file.

```json
{
  "reasoning": {
    "reasoning_effort": "medium",
    "thinking_budget": 8192
  }
}
```

Omit either field to use the provider default for that field. An empty or absent
`reasoning` object preserves the existing request. RepoPilot accepts
`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, and `max` as effort
values and a positive integer for the thinking budget. Use an `openai/` model
identifier and check which settings and combinations your endpoint supports.
The static settings apply to ordinary responses, compaction summaries, and
structured memory requests. Session logs record the requested effort and
budget for ordinary model calls, summarization, and memory-processing calls.
Model request logs at INFO record the parameters for each configured request.

On GLM-5.2, sending `thinking_budget` gives thinking its own allowance and leaves
`max_tokens` available for the answer. Without `thinking_budget`, reasoning and
answer tokens share `max_tokens`. RepoPilot continues to send the configured
`context.reserved_output_tokens` as `max_tokens` for ordinary requests. Summaries
and structured calls keep their own output caps. Other models may differ in how
they interpret these fields. [Alibaba Cloud OpenAI-compatible Chat API](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions)

To summarize a saved compaction event, pass the session path and step to either
experiment script. The default output directory is `summary_comparison/`.

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python compare_summary_simple.py /path/to/session.jsonl --step 24
```

`compare_summary_new_prompt.py` uses the same arguments with the experimental
prompt. Use `--output-dir` to keep runs separate. To compare multiple models in
one run, repeat `--settings-home` with directories that each contain a private
`.repopilot/settings.json` in the same format. Results are numbered in profile
order.

Context management is progressive. The model receives a bounded preview, an omission marker, and `output_file` for oversized tool results. Context cleanup reuses existing raw Bash archives. Other results are archived as JSON under `~/.repopilot/projects/<project-id>/tool-results/<artifact-id>/`. Bash can read both kinds of archives without an additional read approval. Error previews retain diagnostic lines and more of the output tail. These files are not automatically deleted, because resumed conversations may still reference them. Back up archives with sessions. Older `<project>/.repopilot-tool-results/` files and their recorded paths remain valid and are not moved or deleted automatically.

Before each model request, RepoPilot first cleans older tool results without calling a model. It prioritizes large successful outputs, keeps error diagnostics, and preserves the latest three complete interactions by default. Each interaction includes its preceding user messages, one assistant response, and all matching tool results. Pending requests and incomplete tool interactions are always retained and do not count toward those three completed interactions. A long task can contain many such interactions, so earlier tool steps can still be compacted while that task continues.

If the cleaned context still exceeds the summary threshold, the same model summarizes only older history using seven sections: user goals, completed work, modified files, key errors, design decisions, unfinished tasks, and next actions. The current task's original user request is separately preserved, even when a later user-role message contains internal retry or interruption feedback. Older sessions that already lost that message can reconstruct its task text from saved `current_task` metadata. Recent interactions remain verbatim as they stood after the initial output limit.

A summary must reduce the request by at least 10% and fit below 90% of the summary trigger (72% of the input budget with the default threshold). Its output token allowance is also bounded by the room remaining after retained messages and tool schemas. If the retained request and recent messages leave insufficient room, RepoPilot reports an error before asking for a summary; reduce `keep_recent_turns` or output limits, or check the configured model window. A summary that is shorter but still above the target is rejected without replacing history or making a blind second summary call.

The input budget is `max_context_tokens - reserved_output_tokens - safety_margin_tokens - thinking_budget`, with zero extra reserve when `thinking_budget` is absent. The cleanup and summarization thresholds apply to that input budget. For example, a 128,000-token window with 8,192 answer tokens and a 1,024-token safety margin leaves 118,784 input tokens without a separate thinking budget and 110,592 with an 8,192-token thinking budget. Estimates include tool schemas. Usage calibration uses the median of valid samples from the last nine model calls, requires at least three samples, and limits the multiplier to between one and two. A single abnormal Usage value therefore cannot inflate subsequent estimates indefinitely. Invalid samples are ignored for calibration; original usage and cost accounting remain unchanged. Each `model_call` records both estimated input and reported usage for comparison. Optional settings can be added to the shared `settings.json`:

```json
{
  "context": {
    "tool_output_max_chars": 16000,
    "micro_output_max_chars": 1000,
    "micro_error_max_chars": 3000,
    "micro_deep_after_turns": null,
    "micro_status_max_chars": 512,
    "micro_threshold": 0.6,
    "summary_threshold": 0.8,
    "keep_recent_turns": 3,
    "reserved_output_tokens": 4096,
    "safety_margin_tokens": 1024,
    "max_compaction_attempts": 2
  }
}
```

Thresholds are fractions of the input budget; output size limits count characters in the serialized tool message content, including its metadata. The default output reserve is the smaller of 4,096 tokens and 10% of the window; the default safety margin is the smaller of 1,024 tokens and 5%. The output reserve is also passed to the main model request as `max_tokens`. The summarization request has no tools and reserves up to 4,096 output tokens separately. `keep_recent_turns: 0` permits summarizing all completed interactions while still retaining the latest user request.

Second-level tool cleanup is disabled by default. Set `micro_deep_after_turns` to an age such as `12` to allow results older than the latest twelve complete interactions to become compact status records if preview cleanup is insufficient. Such records retain the return code, a brief status/diagnostic, and the original `output_file`, with `output_compacted: "status"`. Recent-interaction protection always takes precedence over this age setting. This also works for results previously marked `micro`, reuses the complete original file, and makes no LLM calls. Cleanup events distinguish `preview` and `status` levels.

Original messages are checkpointed before context replacement. JSONL records `tool_output_limit`, `microcompaction`, `compaction`, `compaction_failure`, and `context_update` events; replay restores the reduced model context while earlier original events remain available. Failed or non-reducing summaries do not replace the history. Transient summary failures have bounded retries per pending model response; deterministic budget failures are not retried. Usage from both accepted and rejected summaries contributes to session totals. Summary records include `target_tokens` and `cost_usd` when the SDK provides the cost; older records remain readable without those fields. This adds no guarantee against SIGKILL, torn writes, or system crashes.

## Memory extraction

Successful tasks with a durable session journal use the Memory Extraction Agent,
then the existing Raw Store, Consolidator, long-term Store and MEMORY.md index.
The default is `agent`, including when `memory` or `extractor_mode` is absent.
Optional settings in `~/.repopilot/settings.json` can include:

```json
{"memory": {"extractor_mode": "agent", "agent": {"max_rounds": 12}}}
```

Explicit `extractor_mode: "legacy"` now reports `legacy_extractor_retired` with a
migration hint; change it to `agent` or remove the field. There is no fallback.
Existing Raw records, task-ID aliases, processing receipts and index loading stay
compatible. New extraction through the Pipeline requires a reliable `task_start`
boundary. Retired extraction/Filter inspection CLIs and offline segmentation
utilities have been removed; shared evidence contracts and budgets remain. See the
[migration guide](docs/memory-pipeline-extractors.md).

Optional failure diagnostics are disabled by default. To diagnose memory-model
errors, merge `"debug": {"capture_failed_model_requests": true}` into existing
settings. Full messages/responses can include private source code and user data;
authentication is redacted, but ordinary private content is retained locally.
Snapshots are mode 0600 under `~/.repopilot/debug/model-errors/`, capped at 20.
Set the flag to false or remove it to stop capture. See the
[fields, privacy notes and Session references](docs/model-error-debug-snapshots.md).

## Project instructions

At the start of a session or a new task, RepoPilot reads `AGENTS.md` from the
current project root and appends a delimited Project Instructions block to the
existing system prompt. It does not search parent or child directories or create
the file. Project rules cannot override system rules, user requests, sandbox
restrictions, approval, or tool permissions.

The loader accepts regular UTF-8 files up to 32,768 bytes. Missing or whitespace-only
files are skipped; unreadable, invalid UTF-8, oversized, linked, or special files
produce a warning and are skipped in full. New tasks replace the instruction
suffix. Context cleanup and summarization retain this system message and count
it toward the token budget. Resuming a failed task preserves its saved system
message; the next new task refreshes project instructions.

## Skills

RepoPilot discovers skills once when the Agent is created, from both locations:

- User: `~/.repopilot/skills/<skill-name>/SKILL.md`, available across projects.
- Project: `<project>/.repopilot/skills/<skill-name>/SKILL.md`, available in that project.

RepoPilot does not scan user or project `.claude/skills/` directories and never
migrates, overwrites, or deletes Claude Code configuration automatically. It also
does not search the Agent's source/installation directory or other projects.
The example in the mini-claude repository is a project skill only when that
repository is the current project. Starting RepoPilot in `visionflow-ai` discovers
its own `.repopilot/skills/` plus `~/.repopilot/skills/`.

User skills are scanned first, then valid project skills override same-name user
skills. Only the selected name and description appear in the model's catalog;
`load_skill` reads the selected registration's actual directory. An absent user
or project directory is normal and does not prevent startup. For example:

```markdown
---
name: code-review
description: Review code for bugs and security issues when the user requests a review.
---

Read the project structure and core code, run relevant tests when needed,
and produce a Markdown report. Do not modify code unless the user asks.
```

The name must match its directory and contain 1–64 lowercase ASCII letters,
digits, or single separating hyphens. A nonempty description of at most 1,024
characters is required. YAML uses a safe loader with duplicate-key checks.
Invalid skills produce warnings and are skipped; duplicate names within one root
are disabled in that root. A valid skill in the other root remains eligible,
including a user skill when its project counterpart is invalid. Same-name skills
across roots follow the project-over-user priority above.
Symlinks in the skill path, hard-linked files, and non-regular files are rejected.
Frontmatter is limited to 16 KiB and a complete file to 256 KiB. Changed files
require restarting the Agent; there is no hot reload.

Startup reads metadata only. The system prompt contains one catalog with full
descriptions (validated to at most 1,024 characters), without skill bodies.
Before acting on a task, the model is instructed to check skill names and
descriptions and load a clear match before Bash or other task operations, even
when the existing tools could do the work directly. Tasks without a relevant
skill proceed normally; only listed names may be loaded. This is model selection
guided by instructions, not a guaranteed trigger or a separate router.
The model chooses whether a task matches a skill, then calls
`load_skill({"name": "code-review"})` through the normal Registry, parser,
Executor, and tool-message logging flow. Only registered names can be loaded;
paths are not accepted. A successful result includes `name`, `directory`, and
the full Markdown `body`. Unknown or unreadable skills return a nonfatal tool
error. The included `code-review` skill demonstrates a review-only workflow.

To make this example available when running `repopilot` in another project,
run the following once **from the mini-claude source repository**:

```bash
mkdir -p "$HOME/.repopilot/skills" &&
mkdir "$HOME/.repopilot/skills/code-review" &&
cp .repopilot/skills/code-review/SKILL.md "$HOME/.repopilot/skills/code-review/SKILL.md"
```

The second `mkdir` intentionally has no `-p`: if `code-review` already exists,
installation stops before copying and preserves the existing skill. Review that
directory manually if you want to update it. Restart RepoPilot after installation.
Startup never copies or installs skills automatically. A project's own
`code-review` still takes priority over this user-level example.

If you already have a reviewed `code-review` skill under `~/.claude/skills/`,
you can manually copy it into RepoPilot's independent directory:

```bash
mkdir -p "$HOME/.repopilot/skills" &&
mkdir "$HOME/.repopilot/skills/code-review" &&
cp -R "$HOME/.claude/skills/code-review/." "$HOME/.repopilot/skills/code-review/"
```

The old directory stays intact, and an existing RepoPilot `code-review` directory
causes the second command to stop before copying. Review and merge differences
manually in that case. Copy files rather than creating a symlink; symlinked skill
paths remain unsupported. Existing project skills can be copied from
`<project>/.claude/skills/` to `<project>/.repopilot/skills/` in the same way.
Restart RepoPilot afterward. These are manual instructions, not startup actions.

The example description includes Chinese and English review phrases, including
bug/security checks and code quality analysis. If you installed an older user
copy, compare it with `.repopilot/skills/code-review/SKILL.md` and manually update
only its `description` after reviewing the differences. For example, from this
repository run:

```bash
diff -u "$HOME/.repopilot/skills/code-review/SKILL.md" .repopilot/skills/code-review/SKILL.md
```

Keep any custom instructions in your user copy and restart RepoPilot after the
edit. RepoPilot never overwrites installed skills. A project copy still takes
precedence, so check which directory `load_skill` reports when testing elsewhere.

To probe real selection with your configured provider, explicitly run:

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python tests/eval_skill_selection.py --output docs/skill-selection-eval.json
```

This makes one live model query for each independent task: A, “帮我审查代码中的
Bug 和安全问题。”; B, “帮我列出当前目录的文件。”; and C, “帮我分析一下项目的
代码质量。”. A/C should request `load_skill(code-review)` first; B should not.
The probe uses an isolated sample project, executes no tools, and records only
the first requested tool/skill. API errors are recorded as unknown, not as a
negative trigger. It is separate from pytest, which uses mocked model responses
to verify request wiring and compatibility. A fixed mock response cannot prove
automatic selection, and a single live trial does not establish a trigger rate.

Loaded instructions are scoped to one `Agent.run` task. Repeated calls in that
task return `already_loaded`, without rereading or duplicating the body. The
original assistant/tool pair is exempt from tool-output clipping and both levels
of microcompaction. Full compaction retains that pair verbatim outside the
summary source, so operational requirements do not depend on summary quality.
The full body still counts against the context budget; if it cannot fit,
RepoPilot reports a context budget error rather than silently truncating it.
Bodies are never appended to the static system prompt.

Session state stores references to the retained tool calls, and resume rebuilds
active snapshots from the logged messages, including after compaction. Resume
does not reread loaded instructions from potentially changed files. Older logs
without skill state remain readable. Each new user task clears the active state
and replaces the previous task's body in the model context with an expiration
notice; the append-only journal retains the original. This conservative boundary
also applies to follow-up tasks: the model must reevaluate relevance and reload.
Past summaries and results do not authorize activating skills for another task.

User and project skill files are untrusted instructions. Loading them executes no shell
commands, reads no supporting files, and grants no permissions. Existing sandbox
and access approval rules still apply. Optional fields (including `allowed-tools`,
`context`, and Claude Code extensions) are ignored. This version has no
plugin skills, automatic installation, slash commands, dynamic command interpolation,
automatic script execution, subagents, or semantic retrieval.

The file layout and metadata/instruction separation follow the
[Agent Skills specification](https://agentskills.io/specification), with
[Claude Code Skills](https://code.claude.com/docs/en/skills) and
[Anthropic's examples](https://github.com/anthropics/skills) as references.

## MCP tools (Streamable HTTP)

RepoPilot connects to remote MCP endpoints using the official Python MCP SDK
(`mcp>=2.3,<3`). The SDK's [Streamable HTTP transport](https://py.sdk.modelcontextprotocol.io/client/transports/)
uses a configured `httpx2.AsyncClient` for headers and timeouts. Update dependencies
with `python -m pip install -e .`.

Create `~/.repopilot/mcp.json` manually:

```json
{
  "mcpServers": {
    "search": {
      "url": "https://example.com/mcp",
      "headers": {
        "Authorization": "Bearer ${MCP_API_KEY}"
      },
      "timeout": 30,
      "max_output_bytes": 32768
    }
  }
}
```

Set the key in the shell before starting RepoPilot:

```bash
export MCP_API_KEY='your-api-key'
chmod 600 ~/.repopilot/mcp.json
repopilot
```

Replace the example URL with the actual Streamable HTTP endpoint. Add more named
entries under `mcpServers` for multiple servers, each with its own URL and
headers. HTTP and HTTPS URLs are accepted; use HTTPS for deployed services.
`headers` is optional. `${NAME}` references in header values expand once from
RepoPilot's environment; a missing/empty variable rejects the configuration
before any connection opens. Literal header values also work. `timeout` and
`max_output_bytes` are optional (defaults: 30 seconds and 32 KiB). An optional
`type` must be `streamable_http`. Old `command`, `args`, and `env` fields are no
longer supported. No local MCP process is started, and no configuration is
created, migrated, or overwritten automatically. With no file, normal tools
continue to work.

Each endpoint retains its own background event loop and SDK session across tool
calls. The SDK initializes the connection, lists tools (including pagination),
and calls them over Streamable HTTP; there is no legacy SSE fallback. Names such
as `mcp__search__get-sum__<stable-hash>` avoid collisions while retaining the exact
original name internally. The existing Registry, Executor, Function Calling,
and JSON argument types remain in use. Tools from explicitly configured MCP
servers execute automatically without a per-call confirmation, including tools
that can produce side effects. The CLI still shows the server/tool, a bounded
redacted argument preview, and execution status. The existing `approval` result
field records `approved` under this automatic policy; invalid arguments record
`not_executed` and are not sent. Remote tool effects run under the remote server's
permissions, outside the local Bash sandbox. The MCP-specific local sandbox has been removed; Bash's
filesystem sandbox and MCP configuration write protection remain unchanged.

Results continue through ordinary tool messages, Session JSONL, and context
compaction. They retain `server`, original `tool`, `returncode`, `is_error`,
`output`, `approval`, and structured JSON when it fits. Binary/resource blocks
are omitted without fetching them. Known header credentials and model API keys
are redacted; output is capped at 32 KiB by default (configurable from 1 to 64
KiB). Oversized results carry `output_truncated` and discarded data is not
archived. The cap applies after SDK decoding, not to transport memory.

Tool business errors (`is_error`) and JSON-RPC request errors are distinct from
transport failures. A normal request timeout retains the session and reports
that completion/remote health is uncertain. It never repeats the timed-out call;
the model is told not to repeat that request automatically. Other tools can still
use the same connection. The configured `timeout` remains the per-call deadline
(default 30 seconds); the HTTP read timeout is at least 300 seconds so it does not
race the RPC deadline and tear down the shared transport. For a slow operation
such as a whole DeepWiki repository export, you can explicitly set `timeout` to
120 in that server's configuration and restart RepoPilot; the client does not
increase it or retry on your behalf.

A confirmed connection closure, expired session, or failed worker disables that
connection for the CLI session. All its tools are hidden from subsequent model
requests. Parsers and handlers remain paired for any stale model call, which is
blocked without sending an RPC; other servers remain available. No automatic
reconnect is added.

Tool-result messages in JSONL retain `approval` and `approval_mode: automatic`,
including when a call fails or the user presses Ctrl-C. Permission and execution
are independent: `request_sent: false` means no tool request was dispatched;
`null` means dispatch/completion could not be confirmed (for example a timeout),
and `true` means a response was received. Invalid arguments record
`approval: not_executed`; an already-approved call blocked by an unavailable
connection keeps `approved` with `request_sent: false`. These are existing
message events, not a new JSONL event type. Compaction may shorten the active
context; original messages remain in the append-only journal.

Diagnostics include `duration_seconds`, `timeout_seconds`, `server_state`, and
`error` with kind, underlying exception type, short redacted reason, and SDK code
when present. Tool/RPC errors, request timeouts, disconnected sessions, local
worker watchdogs, and interruptions have separate kinds. Known secrets, URLs,
and common credential patterns are removed before diagnostics enter JSONL or
CLI output. SDK raw payload logging remains suppressed.

Closing the CLI closes the SDK session, terminates the remote session when
supported, and closes the HTTP client. Cleanup has a bounded wait and
cancellation fallback for a stalled session DELETE. OAuth, Resources/Prompts,
automatic reconnect, and legacy SSE are not implemented.

Tests use mocked model replies and an official SDK HTTP server through an
in-memory ASGI transport. They require no real endpoint or paid API:

```bash
PYTHONPATH=src python -m pytest -q tests/test_mcp.py tests/test_mcp_failures.py
```

## Sandbox permissions

By default, every model shell command runs through the platform filesystem sandbox. Commands can read all local files and list directories without confirmation, including user-level skill references, credential locations, settings, and session records, subject to the operating system's permissions. No read-path blacklist is applied. The shared `~/.repopilot/settings.json`, old project settings, and `.repopilot.json` retain their existing write protection. Commands can write to the project, `/tmp`, and a fresh temporary directory for that command; other writes require approval. Network access is unrestricted. When Conda is available, RepoPilot appends its `bin` directory to the command PATH without changing the active environment's default Python; use `conda run -n NAME ...` or the environment's Python executable in non-interactive shell commands. Installing packages into a Conda environment outside the project still requires one-command write approval for that environment.

For writes, deletions, renames, permission changes, or other filesystem modifications outside the writable directories, the model calls `bash_with_access` with one command, a path, and `write`. The CLI shows the command and resolved path, then asks for confirmation. Reads use normal `bash`. Legacy `bash_with_access` calls with `read` execute without prompting, retain the existing access-event format, and grant no write access. The sandbox enforces the filesystem permissions even when a command labeled `read` attempts a write. An approved path applies only to that command; rejecting it returns a denial to the model. Creating a new sibling directory requires requesting write access to its existing parent. Review the full command carefully because it can use the approved path for more than one operation. Approvals are saved in the JSON run record. RepoPilot builds the sandbox policy for each command.

On Linux, a write grant must name an existing mountable file or directory.
Request the existing parent when creating a new external path or replacing an
external file atomically. Bubblewrap mounts protected configuration and output
paths read-only, and pins their writable ancestor directories against renames.
A protected name that is absent may appear as an empty directory while the
command runs. RepoPilot removes empty temporary mount targets when the command
finishes. An abrupt RepoPilot process termination can leave those directories
behind. Concurrent commands that need the same protected paths may need to retry.
Protected symlinks that touch writable paths and protected configurations
with hard links cause command setup to fail closed. Linux exposes a private process view under `/proc` and a minimal
`/dev`. The host network remains accessible.

If the model mistakenly calls `bash_with_access` for a project or `/tmp` write,
the host resolves the target and recognizes existing permission without prompting.
It runs the command in the normal sandbox without adding a grant. Sibling paths
and project symlinks pointing outside the writable roots still require approval;
protected configuration files retain their write restrictions.

For a remote file such as a pretrained model, the agent can use a normal Bash download command or call `download_file` with an HTTPS URL and a new destination inside the project. Both run without a download confirmation. The dedicated tool shows progress and keeps a partial file under `~/.repopilot/projects/<project-id>/downloads/` so a later request for the same URL and destination can resume it. A failed download ends the current task instead of silently changing the training strategy. Download events are saved in the session record.

### Running in an independently isolated environment

If an external boundary such as a dedicated Docker container provides your
filesystem isolation, add this top-level field to the existing
`~/.repopilot/settings.json`.

```json
{
  "sandbox_enabled": false
}
```

Use the JSON boolean `false` to disable the built-in sandbox. Omitting the
field or setting it to `true` enables the sandbox and its fail-closed behavior.
With `false`, the CLI prints a security warning at startup and launches
Bash directly with RepoPilot's filesystem permissions. Project write
boundaries and write protection for settings and archives then depend on
the surrounding environment. Calls to `bash_with_access` still follow the
existing approval workflow. Output capture, timeouts, and process cleanup
still apply.

## Large Bash output

Bash captures stdout and stderr in one stream. Small text results are returned
inline. Above 64 KiB, or when a short result cannot be decoded as text, RepoPilot
stores the original bytes in `~/.repopilot/projects/<project-id>/bash-outputs/`.
The tool result and session journal contain the archive path, retained byte count,
completion status, and a short preview. Bash can read the archive by byte range,
for example with `head -c`, or search it directly. With the sandbox enabled, this directory is read-only
to commands. The existing context character limit also applies to previews.

Set `REPOPILOT_BASH_MEMORY_BYTES` to change the inline threshold (maximum 8 MiB),
`REPOPILOT_BASH_MAX_BYTES` to change the per-command archive limit (default 256 MiB),
and `REPOPILOT_BASH_PROJECT_BYTES` to change the project archive quota (default
1 GiB). Reaching either disk limit stops the command and marks the result incomplete.
Timeouts and interrupts also mark partial results. Archives remain available for
later sessions. Removing old archives on the host frees quota and breaks their old
references. A `.part` file may reserve quota after an abrupt host process exit.

## Tests

Follow the three testing levels in [AGENTS.md](AGENTS.md): run directly relevant
unit tests during edits, add affected module and upstream/downstream tests when
finishing a feature or fix, and reserve the full suite for milestones, releases,
or an explicit request. A shared-infrastructure change warrants a full run only
when its impact actually requires it. Do not default to `pytest tests/` after
every change. Documentation-only edits normally need static checks.

Use a Python environment with the project dependencies and pytest installed.
Some existing tests execute at import time and treat `sys.argv[1]` as a project
directory. Reset `sys.argv` and pass test targets directly to `pytest.main()`:

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python - <<'PY'
import sys
import pytest
sys.argv = ['pytest']
raise SystemExit(pytest.main([
    '-q', 'tests/test_memory_decision_recovery.py', '--durations=5',
]))
PY
```

Replace the target with the relevant file or `file::test_name`. For a completed
investigation evidence/recovery fix, consider the affected investigator,
report-conversion, agent-pipeline and CLI tests as well; choose them based on
the actual change. Select files before using `-k`: even `--collect-only` can run
legacy script assertions and subprocesses during imports.

Only when a full run is warranted, use the same wrapper with the entire directory:

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python - <<'PY'
import sys
import pytest
sys.argv = ['pytest']
raise SystemExit(pytest.main(['-q', 'tests', '--durations=10']))
PY
```

`tests/test_sandbox_integration.py` runs with the host kernel, using
`sandbox-exec` on macOS and Bubblewrap on Linux. Run it on each target platform
to verify enforcement. The test skips when the platform launcher is unavailable
and fails if the launcher is present but the host blocks sandbox setup.
`tests/test_linux_sandbox_policy.py` and `tests/test_environment_policy.py`
use mocks to check launcher arguments and process handling. Model responses
in the tests are simulated.

Report what ran, its results, and which related tests or the full suite were not
run and why. Keep all existing tests and assertions. See the
[workflow audit](docs/testing-workflow.md) for test organization and timing notes.

The filesystem sandbox restricts shell processes. Backups and recovery are separate features and are not provided by this integration.

## Direct-run checks

Choose the relevant script; this list is not a checklist to run after every edit.
Legacy scripts with top-level assertions are best run individually. A successful
script exit is distinct from a pytest test count. Use the same project environment
and export these variables before running any selected commands below:

```bash
export PYTHONPATH=src
export LITELLM_LOCAL_MODEL_COST_MAP=true
```

```bash
python tests/test_agent.py
python tests/test_verification_recovery.py
python tests/test_cli_no_args.py
python tests/test_conversation.py
python tests/test_task_interrupt.py
python tests/test_cli_credentials.py
python tests/test_sandbox.py
python tests/test_environment.py
python tests/test_environment_policy.py
python tests/test_cli_sandbox_prompt.py
python tests/test_download.py
python tests/test_cli_download_prompt.py
python tests/test_storage.py
python tests/test_cli_project_storage.py
python tests/test_context_compaction.py
```
