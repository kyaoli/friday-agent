# Friday Agent

English · [简体中文](README.zh.md)

Friday is a Linux terminal agent that can read a project, run tests and edit files. If a command is interrupted, you can inspect what ran, continue the task, or verify the recorded model requests offline. Sessions and tool records live on your machine. Model requests go to the OpenAI-compatible endpoint you choose.

![Friday reading two files and running the test suite in a read-only Bubblewrap shell](assets/terminal.png)

*Captured in the real TUI with scripted model responses and live local tools.*

<details>
<summary>Follow the same session: approval, search and offline replay</summary>

Friday asks before reading a reference file outside the project.

![Review the external path before granting read access](assets/approval.png)

Type `/resume temp` to find the session by title.

![A matching session in the completion menu](assets/search.png)

`/replay` checks six recorded requests and four tool results without contacting the model.

![Offline replay showing verified True](assets/replay.png)

</details>

## Quick start

From the repository root, use Python 3.11+, uv and Linux with Landlock ABI 3 or later. To try the runtime without an API key, skip to [offline tests](#offline-tests).

**Upgrading from project-local storage?** Quit Friday before setup. If `~/.friday` does not exist, move your old private data directory there, move Friday’s configuration to `~/.friday/.env` and set `FRIDAY_DATA_DIR=~/.friday`. If both directories exist, back them up before deciding which to use.

```bash
uv sync --locked
mkdir -p -m 700 ~/.friday
cp -n .env.example ~/.friday/.env
chmod 600 ~/.friday/.env
```

Set `FRIDAY_API_KEY` in `~/.friday/.env`. To switch providers, set `FRIDAY_BASE_URL` and `FRIDAY_MODEL` to a Chat Completions endpoint and a model that supports tool calls. Friday reads the launch directory’s `.env` only when the home file is absent. Exported variables take precedence.

```bash
uv run friday --workspace . --mode read-only
```

Ask **“Trace a message from terminal input to the model request. Which functions handle it?”** Use **Ctrl+O** to inspect tool arguments and output, including file paths. Use `/trace` for step and tool status. Press `/` to browse commands.

## How a turn works

![The turn engine uses recorded context, calls the model and checks tool permissions. Results feed back into context through SQLite.](assets/architecture.svg)

- **Execution and recovery.** The [engine](src/friday_agent/engine.py) commits the assistant response and all requested calls to the [SQLite event log](src/friday_agent/store.py) before dispatch. A crash after execution but before recording a result leaves an `unknown` outcome. Check the workspace before repeating the action.
- **Offline replay.** [Replay](src/friday_agent/replay.py) rebuilds requests from recorded events and compares them with the originals. No key, model call or command execution is needed. This checks the record, not the current contents of your files.
- **Context and memory.** [Compaction](src/friday_agent/context.py) shortens long conversations while keeping the originals searchable. Set `FRIDAY_OBSERVER=1` to let the Observer extract preferences and tasks and the Reflector consolidate observations. These additional model calls are off by default.
- **Tools and delegation.** [Workers](src/friday_agent/delegation/) can edit files, run commands, use skills and call MCP tools while the parent works. Each has a separate ledger and inherits the parent turn’s [permissions and approvals](src/friday_agent/policy.py).

To inspect a session after exiting, replace `ID` with the ID from `list`:

```bash
uv run friday list
uv run friday trace ID
uv run friday replay ID --check
```

## Working with agents

Try “Have one worker implement JSON export and another named tests write the tests. Wire up the CLI yourself, then run the tests and check the exported file.”

Use `/agents` to see the team, `/agent tests` to inspect that worker’s transcript and Esc to return. `/stop tests` interrupts that branch without undoing writes. Ask the parent to give tests a follow-up. Workers share the workspace: read before editing and re-read and merge on `WRITE_CONFLICT`. Shell commands and external editors bypass file-tool locks. Assign overlapping edits to one owner.

`spawn_subagent` returns immediately. The default `fresh` starts with a standalone task; `fork` includes completed conversation history, excluding the current turn. `send_message` delivers at the next request boundary and wakes idle workers. `wait_agent` releases execution capacity while waiting. Completion notices go back to the parent. After restarting, continue the parent to collect pending results; inspect state before repeating an operation with an unknown outcome. Worker histories support separate replay and do not feed long-term memory.

Defaults: three active workers (`FRIDAY_SUBAGENT_CONCURRENCY`), depth one (`FRIDAY_SUBAGENT_DEPTH`, 1–8) and 120 shared worker steps per root turn (`FRIDAY_SUBAGENT_STEPS`, also caps activations). Each activation gets up to 30 tool-enabled steps plus a final answer and 15 minutes, bounded by the remaining time in the 20-minute root turn.

## Conversations and workspaces

| Task | Command |
| --- | --- |
| Check the directory, source and permissions | `/workspace` |
| Start a fresh conversation in the same directory | `/new` |
| Find and reopen history without running a task | `/sessions`, `/resume TITLE_OR_ID` or `/switch TITLE_OR_ID` |
| Continue an interrupted task in the current conversation | `/continue` |
| Inspect execution, usage or replay | `/trace`, `/stats`, `/replay` |
| Condense history or extract memories | `/compact`, `/observe` |
| Change the palette | `/theme light`, `/theme dark`, `/theme auto` |

Friday selects a workspace once at launch: `--workspace` overrides the exported `FRIDAY_WORKSPACE`, then the file setting, then `~/workspace/friday`. Relative paths start at the launch directory. Missing directories are created. Keep the workspace separate from private session data (`FRIDAY_DATA_DIR`, default `~/.friday`).

To work elsewhere, launch `uv run friday --workspace /path/to/project`. Opening history leaves the folder unchanged. Friday warns if the last workspace differs or is unknown and asks before continuing an interrupted task there. The next turn in a different folder records the new `AGENTS.md` rules, so old requests remain replayable. Files and skills are shared across chats; external read grants are not. Copy any files you still need from legacy `~/.friday/workspaces/<session ID>/` directories.

<details>
<summary>Titles, scrolling and clipboard</summary>

Type `/resume scrolling` to search titles. Press Enter for a unique match or use ↑/↓ to choose between matches. Short IDs distinguish identical titles. Full IDs still work.

After the first successful reply, Friday makes one short request to the current model to name the conversation from that exchange. The TUI does this in the background. Existing conversations, failed title requests and sessions with `FRIDAY_AUTO_TITLE=0` use local titles based on the opening prompt.

Scroll through the conversation with the mouse wheel, even over the input box. Press PgDn to follow new messages again. ↑/↓ recall previous prompts. Drag over the transcript and release to copy via OSC 52. If your terminal blocks clipboard writes, press F4 for native selection, drag and use your terminal’s copy shortcut, then press F4 again to restore scrolling.

</details>

## Permissions

Start in `read-only` to explore. Switch with `Shift+Tab` or `/mode workspace-write` to edit. In restricted modes, `--approval ask` prompts when required and `--approval never` denies actions that require consent.

### Full access

Only use this with trusted tasks, code and MCP servers. Switching via `Shift+Tab` or `/mode full-access` asks once and defaults to Deny. Explicitly launching `uv run friday --mode full-access` counts as consent, including in scripts.

When the footer shows `sandbox none` and `approval off`, Friday runs shell commands without confinement, allows file tools to read and write outside the workspace, and skips per-call approvals for enabled tools, including MCP. This includes reading secrets, deleting files and changing remote resources, even with `--approval never`. OS account permissions still apply. Shell supervision, cancellation and timeouts remain active (120 seconds by default, up to 300).

This mode applies across regular chats in the current process, including `/new`. Switch to `/mode workspace-write` or `/mode read-only` to restore confinement and the configured approval policy. Workers inherit the effective mode of the parent turn. Continuing an interrupted task in a different workspace still requires confirmation.

### Shell isolation and dependency installation

In the default `workspace-write` mode, ask Friday to run `uv sync --locked` in a project with a lockfile. If uv is installed under your home directory, review and approve its executable. The TUI footer shows the backend; `/stats` shows why automatic selection fell back.

- `FRIDAY_SANDBOX=auto` (default) tests a real Bubblewrap launch, write and chmod in a temporary directory, then probes Landlock if necessary. Restricted tasks fail closed if neither works. Friday never retries your command under another backend.
- `uv run friday --sandbox bubblewrap` requires `/usr/bin/bwrap` with user namespaces, FD mounts and `--disable-userns`, plus `/usr/bin/python3`. Landlock and seccomp still run inside the mount namespace. Writable workspaces support chmod and timestamp updates. uv uses `.friday/uv-cache` under the workspace and won't download Python automatically. Foreground shell calls default to 120 seconds, up to 300.
- `--sandbox landlock` blocks chmod and timestamp updates even in the workspace. Approving the uv executable cannot lift that restriction. This backend and read-only shells default to 10 seconds, up to 30.

CLI flags override configuration. `--sandbox none` does not disable confinement in restricted modes. Restricted shells still have network access. Keep secrets, host service sockets and hard links to sensitive files out of writable directories.

<details>
<summary>External files, Git worktrees and one-command writes</summary>

If `docs` links to an external directory, Friday shows its resolved path before listing it. Press `y` to grant read access for this session or `n` to deny it. Directory grants cover descendants. Reading one file can be approved separately. Other sessions do not inherit grants, and exiting Friday clears them. Friday's private data cannot be granted this way.

For example, `cd project && ls docs/` resolves the link from `project`, and both `cd project && git log` and `git -C project log` check that project’s worktree metadata. Git may report “not a git repository” if the sandbox cannot read that metadata.

In restricted modes, Friday suggests dependencies such as Git worktree metadata, virtual environment interpreters and external development tools for review. Check the read-only paths and executables before approving. For paths constructed inside scripts, the agent can declare `read_paths` in `run_shell`. A read grant never authorizes writes or replays a failed command.

For an external cache, `run_shell` can request existing, disjoint directories via `write_paths` with a `justification`. In `workspace-write`, review the real directories and command: approval permits reading, modifying and deleting their contents for that command and its children only. Use paths without symlinks. Read-only and unattended sessions cannot grant this access.

</details>

## Skills, MCP and scheduled tasks

Place skills in `.friday/skills/<name>/SKILL.md` or `.friday/skills/@<owner>/<name>/SKILL.md` in the workspace. Include YAML `name` and `description` fields. Friday rescans on the next turn. Set `FRIDAY_MCP_CONFIG` to a trusted MCP server configuration file.

Use the same workspace when registering and running a job. This example schedules one read-only check after 60 seconds. Replace `ID` with a session ID. The scheduler must be running when you want it to process due jobs.

```bash
uv run friday --workspace . --mode read-only cron add ID "Summarize recent changes" --delay 60
uv run friday --workspace . --mode read-only cron serve
```

`cron add --help` also describes UTC cron expressions. Jobs bind to the workspace path and directory identity. Other projects’ jobs stay pending. If either registration or execution is read-only, the job is read-only; otherwise it can write within the workspace at most. Jobs cannot approve prompts. For unbound legacy jobs or replaced directories, inspect `cron list`, then use `cron delete JOB_ID` and register again in the intended folder.

## Offline tests

```bash
uv sync --locked
FRIDAY_DATA_DIR=$(mktemp -d) uv run --locked pytest -q -rs
```

The tests use scripted models, real local processes and isolated data. After dependency installation they need no model credentials. Mounted-shell tests require working Bubblewrap; one LongMemEval check requires the local dataset. `-rs` explains skips.

For crash recovery alone, run `uv run --locked pytest -v tests/test_crash_recovery.py`. The tests send SIGKILL to an isolated worker, reopen its database and replay the session offline. An `insert:` case stops inside a transaction; a `commit:` case stops after the entire batch commits. Shell commands append to a file so duplicate writes are visible. If a command took effect but its result never committed, Friday must mark it unknown. The scripted model checks the file before requesting only the missing work.

### Evaluation

To prepare the public LoCoMo and LongMemEval-S inputs, run the first command once with network access. It downloads missing files and verifies the pinned datasets in `.friday/eval_cache/`. The second command previews the selection and batches **offline**, without scoring or model calls.

```bash
uv run --locked python -c 'from eval import locomo_data, longmemeval_data; locomo_data.read_dataset(download=True); longmemeval_data.read_dataset(download=True)'
uv run --locked python -m eval.run_memory_eval --plan
```

[Live runtime checks](eval/run_e2e_eval.py) and [memory evaluation](eval/run_memory_eval.py) use paid requests, a shared call budget and the fixed model `deepseek-flash`. Use the matching `FRIDAY_API_KEY`, `FRIDAY_BASE_URL` and `FRIDAY_MODEL` settings. The legacy `DEEPSEEK_API_KEY` and `DEEPSEEK_BASE_URL` pair is also supported. CLI evaluation disables automatic titles. Check `--help` and choose fresh private output paths before starting a run.

A full seven-case run reserves calls for later cases from the remaining shared budget (65 calls per ledger). Unused calls roll forward. Compare `call_plan` with `usage.calls` for planned and actual calls. Task success and session replay are scored separately.

To inspect tool behavior offline, run `uv run --locked python -m eval.e2e.trajectory /path/to/sessions.sqlite3` on a finished run. It verifies replay and prints counts without message text. `immediate` includes already queued calls; `next_decision` skips those and groups the next action by the preceding tool status. Each unsuccessful result counts once, even when several share a follow-up. A repeated call can be a valid check after a change.

### Paired coding evaluation

Compare Friday with the official nanobot-ai 0.4.2 AgentLoop on 40 [Exercism Python](https://github.com/exercism/python/tree/1cc1ba5719672d8cf2342c7b3e3cb5030f40d863/exercises/practice) problems. Both arms see the public tests. The isolated grader restores the original tests and checks the solution, not the agent’s self-report. End-to-end success also requires a real final answer.

Requires Linux with Bubblewrap and /usr/bin/python3 (3.12). Set RUN to a **new private directory outside the checkout**. The paired run is separate from the seven checks: it makes paid requests, with at most 10 model calls and 300 s per task per arm, 800 calls total. The last command only regrades saved runs offline.

```bash
sdk="$PWD/.friday/eval_cache/nanobot-sdk"
uv pip install --python /usr/bin/python3 --target "$sdk" nanobot-ai==0.4.2
PYTHONPATH="$sdk" TIKTOKEN_CACHE_DIR="$sdk/tiktoken_cache" /usr/bin/python3 -P -S -B -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'
FRIDAY_DATA_DIR=$(mktemp -d) uv run --locked pytest -q
uv run --locked python -m eval.run_e2e_eval --paired "${RUN:?}"
uv run --locked python -m eval.e2e.verify_pairs "${RUN:?}"
```

### Paired engineering tasks

Use the same SDK setup and a **different, new private directory** for 20 additional tasks: eight historical package bugs, four migration audits using CPython documentation and source, four parallel analyses of FiveThirtyEight data, and four local dispatches interrupted after a durable write. Only the bug reports are upstream tasks. The other scenarios use custom prompts. Artifact checks are scored separately from completion, overlapping child work and restart evidence.

The first command checks that the hidden regressions distinguish each original package from its upstream fix. Source preparation needs network access on a cold cache. The second command is **paid**: 300 seconds and 20 requests per task per arm, including all child and restart calls, up to 800 in one round. The last command is offline.

```bash
uv run --locked python -m eval.e2e.issues
uv run --locked python -m eval.run_e2e_eval --engineering "${ENGINEERING_RUN:?}"
uv run --locked python -m eval.e2e.verify_pairs "${ENGINEERING_RUN:?}"
```

## Limits and interrupted turns

Bash uses `pipefail` so a failing upstream command affects pipeline status. Large results return a preview and a `read_spill` handle. Beyond 8 MiB Friday stops the command and retains only the first 8 MiB. Read-only mode prevents temporary file creation; try `.venv/bin/python -B -m pytest -s -p no:cacheprovider --collect-only`. Use `workspace-write` for `uv run` when it needs a cache.

For large files, ask for the relevant lines. `read_file` accepts inclusive, 1-based `start_line` and `end_line` (up to 64 KiB returned from files up to 8 MiB). Tool output above `FRIDAY_SPILL_CHARS` (default 16,384 characters) is saved in the session. `read_spill` reads 4,096 characters by default, up to 8,192 per call.

Ask Friday to compare two files or directory trees in the workspace. `compare_paths` reports added, removed, changed and unchanged files from baseline to target by byte content. It ignores metadata and empty directories. Links, credential paths, unreadable files and oversized comparisons produce errors instead of partial results. Each side is limited to 2,048 entries and 8 MiB, with 64 KiB of output.

A normal turn has up to 20 tool-enabled steps. Friday warns the model during the last three. If all 20 are used, one final request without tools asks the model to answer from the available evidence and flag remaining gaps.

A normal turn has a 20-minute deadline. Each tool approval can wait up to two minutes within that limit. With two minutes left, Friday stops waiting for approvals and dispatching new tools, then requests an answer from existing results. In-flight tools and model requests may still reach the hard deadline. Inspect `/trace` before using `/continue`.
