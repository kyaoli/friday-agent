# Friday Agent

English · [简体中文](README.zh.md)

Friday is a personal AI assistant for the Linux terminal. Ask it to explore a codebase, run commands or edit files, then pick up the conversation later. Friday keeps session history and tool records on your machine and sends model requests to the OpenAI-compatible endpoint you choose.

## Start with a read-only workspace

Use Python 3.11 or newer, uv and a Linux kernel with Landlock ABI 3 or later.

```bash
uv sync --locked
cp .env.example .env
```

Set `FRIDAY_API_KEY` in `.env`. To change providers, set `FRIDAY_BASE_URL` and `FRIDAY_MODEL` to a Chat Completions endpoint and a model that supports tool calls.

```bash
uv run friday --workspace . --mode read-only
```

Try asking: “Trace a message from the terminal to the model response. Which functions handle it, and in which files?” Type `/` to filter commands or `/trace` to see which files Friday actually read.

## Working in the terminal

| Task | Commands |
| --- | --- |
| Find and reopen a conversation | `/sessions`, `/switch ID` |
| Continue an interrupted turn | `/resume ID` |
| Inspect tool calls and usage | `/trace`, `/stats` |
| Condense the conversation or extract memories | `/compact`, `/observe` |
| Change the palette | `/theme light`, `/theme dark`, `/theme auto` |

Use `/mode workspace-write` when you're ready to edit files. Omit `--workspace` at launch to give the session a private directory. The default `--approval ask` prompts for actions that need confirmation. For unattended work, `--approval never` denies those actions.

## What happens after an interruption?

Friday commits the model response and all requested tool calls to SQLite before dispatch. If the process exits after a command runs but before its result is saved, Friday marks the outcome as unknown on recovery and asks the model to inspect the workspace before retrying.

Find the session ID with `uv run friday list`, then run `uv run friday replay ID --check` to reconstruct and verify recorded model requests offline. Replay needs no API key and runs no tools.

## Memory and extensions

- **Long conversations:** Friday stores large outputs separately and reads slices on demand. The original transcript stays searchable after compaction.
- **Cross-session memory:** Set `FRIDAY_OBSERVER=1` to capture preferences and outstanding tasks automatically. Set `FRIDAY_DATA_DIR` to a fixed location to share history across launch directories. The default is `.friday/`.
- **Tools and delegation:** Point `FRIDAY_MCP_CONFIG` at an MCP configuration file or add a skill directory containing `SKILL.md` under `.friday/skills/` in your workspace. Read-only subagents can inspect the same workspace in parallel.
- **Scheduling:** See `uv run friday cron add --help` for delays and UTC schedules. Run `uv run friday cron serve` to process due jobs.
