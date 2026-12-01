# RepoPilot directory audit

This report records the layout and tests at the time of the directory audit.
The subsequent read-policy change allows all local reads without approval;
the archive-only read exception and read-denial assertions below are historical.
See the README sandbox permissions for the current policy.

## Observed layout

The audit read existing directory entries and session metadata. It did not move,
overwrite, delete, or create data in the real user or visionflow-ai directories.
Model configuration values and conversation contents are not included here.

| Location | Observed contents | Conclusion |
| --- | --- | --- |
| `/Users/liuzizhen/.repopilot/` | `settings.json`, `projects/`, `.DS_Store`; no `skills/` | Correct user runtime root; shared skills need manual installation. |
| `/Users/liuzizhen/.repopilot/projects/visionflow-ai-dcfe7d774858/sessions/` | Six JSONL sessions; all six identify `/Users/liuzizhen/Projects/visionflow-ai` as their project | Existing CLI sessions are already stored by the correct target path. |
| `/Users/liuzizhen/Projects/mini-claude/.repopilot/` | Exactly one file: `skills/code-review/SKILL.md` | Legitimate source-project example. Keep it; it is not a runtime-data leftover. |
| `/Users/liuzizhen/Projects/visionflow-ai/.repopilot/` | Absent | Normal when no target-project skill has been installed. |
| `/Users/liuzizhen/Projects/visionflow-ai/.claude/skills/code-review/SKILL.md` | Existing skill | Intentionally ignored by RepoPilot; manual copy is required to use it. |
| `/Users/liuzizhen/Projects/visionflow-ai/.repopilot-tool-results/` | Seven archive files, totaling 1,860,529 bytes | Older output archives. Preserve them for existing session references. |
| `/Users/liuzizhen/Projects/visionflow-ai/logs/visionflow.log` | Existing 38,197-byte file, not a single JSON object | Not the current CLI's default JSONL output. Ownership was not assumed; leave it intact. |

At inspection time, discovery in the real visionflow-ai directory returned no
skills, with no diagnostics. It checked only the user's `.repopilot/skills/` and
visionflow-ai's `.repopilot/skills/`. It did not use the source example or the
target's `.claude/skills/` copy.

## Code conclusions and changes

- The CLI uses its startup working directory, resolved to an absolute path.
- Skills already use the correct user and target-project roots, with project
  names overriding user names. No discovery or selection changes were needed.
- Project IDs already combine the directory name and a hash of its resolved
  path. This formula and existing session locations are unchanged.
- Downloads already keep partial files under user-level project runtime storage.
- One runtime location did not follow the target design: archived large tool
  results were written into the target's `.repopilot-tool-results/` directory.
  New archives now use `~/.repopilot/projects/<project-id>/tool-results/`.
- The sandbox permits reads of only the current project's archive subtree within
  the user runtime root. Settings, sessions, other projects, and symlinked archive
  roots remain protected. This preserves follow-up reads after compaction.
- Agent Loop, SkillManager, CLI execution, session event schema, compaction
  algorithms, and saved `output_file` references were not rewritten.

## Verification

- Ran the CLI with its real working directory set to
  `/Users/liuzizhen/Projects/visionflow-ai`, using a temporary user home and a
  mocked model. It selected project ID `visionflow-ai-dcfe7d774858`, wrote its JSONL
  under the temporary user's `projects/.../sessions/`, and loaded a skill from
  that temporary user's skills directory. The real target/user configuration,
  archives, logs, and six existing sessions were unchanged. The machine-readable
  result is [directory-layout-check.json](directory-layout-check.json).
- The real target currently has no new-format project skill. Tests create
  isolated `visionflow-ai` and other project fixtures to verify project skill
  discovery, project-over-user priority, shared user skills, and exclusion of
  source, `.claude`, and runtime-project skills.
- Tests also verify that new tool archives use user storage, old archives stay
  intact, current archives are sandbox-readable, and settings/sessions/other
  projects and symlinked archive roots remain protected.
- Full regression: **121 passed, 110 subtests passed**. Model replies in this
  verification were mocked; no live model API was used.

## Manual actions

No directory must be deleted. Do not remove the source example as cleanup: it is
valid project configuration. Existing archives should stay at their recorded
locations while sessions may still need them; moving them alone would break old
absolute `output_file` references. No automatic archive migration was added.

To make the reviewed source example available in all projects, optionally run:

```bash
mkdir -p "$HOME/.repopilot/skills" &&
mkdir "$HOME/.repopilot/skills/code-review" &&
cp /Users/liuzizhen/Projects/mini-claude/.repopilot/skills/code-review/SKILL.md \
   "$HOME/.repopilot/skills/code-review/SKILL.md"
```

To keep the existing visionflow-ai skill project-local instead, optionally run:

```bash
mkdir -p /Users/liuzizhen/Projects/visionflow-ai/.repopilot/skills &&
mkdir /Users/liuzizhen/Projects/visionflow-ai/.repopilot/skills/code-review &&
cp -R /Users/liuzizhen/Projects/visionflow-ai/.claude/skills/code-review/. \
      /Users/liuzizhen/Projects/visionflow-ai/.repopilot/skills/code-review/
```

Review the source skill first. In both commands an existing destination skill
directory stops the operation before copying; merge manually in that case. The
Claude Code source remains intact. Restart RepoPilot after installation. A
project-local copy takes priority over an installed user copy.
