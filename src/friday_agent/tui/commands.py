"""Commands and completion share the same definitions."""

import asyncio
from dataclasses import dataclass, replace

from prompt_toolkit.completion import Completer, Completion
from rich.text import Text

from ..cli import MODES, NO_INTERRUPTED_TASK
from ..projections import stats, trajectory
from ..replay import read_session_events, replay
from ..runtime import ResumeUnavailable
from .sessions import matches, resolve
from .state import Block


@dataclass(frozen=True)
class CommandDef:
    name: str
    args: str
    description: str


AGENT_COMMANDS = ("/agents", "/agent", "/stop")


COMMANDS = (
    CommandDef("help", "", "Show commands and keyboard shortcuts"),
    CommandDef("new", "", "Start a session in this workspace"),
    CommandDef("workspace", "", "Show workspace path, source and permissions"),
    CommandDef("sessions", "", "List local sessions"),
    CommandDef("resume", "TITLE|ID", "Find a conversation by title or ID"),
    CommandDef("switch", "TITLE|ID", "Alias for /resume"),
    CommandDef("continue", "", "Continue the interrupted task in this session"),
    CommandDef("agents", "", "Show the agent tree and current work"),
    CommandDef("agent", "NAME", "Inspect a child transcript · Esc to return"),
    CommandDef("stop", "NAME", "Interrupt a running child"),
    CommandDef("theme", "[light|dark|auto|toggle]", "Show or change the terminal palette"),
    CommandDef("mode", "[MODE]", "Show or change tool permissions"),
    CommandDef("compact", "", "Compact session context"),
    CommandDef("observe", "", "Observe session memory"),
    CommandDef("trace", "", "Inspect turns, steps and tools"),
    CommandDef("stats", "", "Show session usage"),
    CommandDef("replay", "", "Verify the recorded requests offline"),
    CommandDef("older", "", "Load older transcript blocks"),
    CommandDef("clear", "", "Clear the visible transcript"),
    CommandDef("quit", "", "Exit Friday"),
)


DEFINITIONS = {"/" + item.name: item for item in COMMANDS}


class SlashCompleter(Completer):
    def __init__(self, controller):
        self.controller = controller

    def arguments(self, cmd):
        if cmd in ("/agent", "/stop"):
            return [a["name"] for a in self.controller.agents if a["agent_id"] != self.controller.state.sid]
        if cmd == "/mode":
            return MODES
        if cmd == "/theme":
            return ("light", "dark", "auto", "toggle")
        if cmd in ("/switch", "/resume"):
            return self.controller.sessions
        return ()

    def get_completions(self, document, complete_event):
        line = document.text_before_cursor
        if not line.startswith("/") or "\n" in line or document.text_after_cursor:
            return
        cmd, space, arg = line.partition(" ")
        prefix = arg if space else cmd[1:]
        choices = self.arguments(cmd) if space else DEFINITIONS
        busy = self.controller.operation == "Turn" and self.controller.task
        if not space and (busy or self.controller.inspecting):
            choices = AGENT_COMMANDS
        if space and cmd in ("/resume", "/switch"):
            width = self.controller.application.output.get_size().columns
            for sid in matches(choices, arg):
                session = choices[sid]
                label = sid[:10] + "…" if width < 64 or not session.preview else sid
                hint = session.preview or "Empty session"
                if session.title:
                    title = Text(session.title)
                    title.truncate(min(32, max(10, width - 18)), overflow="ellipsis")
                    label = title.plain
                    detail = session.preview
                    if detail.startswith(session.title.rstrip("…")):
                        detail = session.created_at[:10]
                    hint = sid[:10] + "  " + detail
                yield Completion(sid, -len(arg), display=label, display_meta=hint)
            return
        ranked = []
        for choice in choices:
            value = choice.lstrip("/").casefold()
            query = prefix.casefold()
            if value.startswith(query):
                rank = 0
            elif query in value:
                rank = 1
            else:
                chars = iter(value)
                if not all(c in chars for c in query):
                    continue
                rank = 2
            ranked.append((rank, choice))
        for _, choice in sorted(ranked, key=lambda pair: pair[0]):
            item = DEFINITIONS.get(choice)
            hint = (item.args + " " + item.description).strip() if item else ""
            yield Completion(choice, -len(arg if space else cmd), display_meta=hint)


def table(title, columns, rows):
    return Block("panel", title, columns=columns, rows=tuple(tuple(map(str, row)) for row in rows))


def inspection(path, sid, cmd):
    events = read_session_events(path, sid)
    if cmd == "stats":
        return table("Session statistics", ("Metric", "Value"), [("session", sid), *stats(events).items()])
    if cmd == "replay":
        result = replay(events)
        keys = ("verified", "event_count", "recorded_requests_checked", "tool_results_replayed", "projection_sha256")
        return table("Offline replay", ("Check", "Result"), [(k, result[k]) for k in keys])
    rows = []
    for turn in trajectory(events)["turns"]:
        rows.append((f"Turn {turn['turn']}", turn["status"]))
        for step in turn["steps"]:
            rows.append((f"  Step {step['step']}", step["status"]))
            rows.extend(("    " + tool["name"], tool["status"]) for tool in step["tools"])
    return table("Execution trace", ("Span", "Status"), rows)


async def execute(ui, line):
    cmd, _, arg = line[1:].partition(" ")
    arg = arg.strip()
    definition = next((item for item in COMMANDS if item.name == cmd), None)
    if not definition or (arg and not definition.args):
        raise ValueError("Unknown command or argument. See /help.")
    rt = ui.rt
    if cmd == "help":
        rows = [("/" + item.name + " " + item.args, item.description) for item in COMMANDS]
        rows += [("F3", "Switch theme (Ctrl+T in an empty editor)"), ("Shift+Tab", "Cycle permission mode"),
                 ("Drag", "Copy selected transcript text via OSC 52"), ("F4", "Toggle native selection"),
                 ("Ctrl+↑ / ↓", "Scroll one line"), ("Alt+Enter", "Insert newline"), ("PgUp / PgDn", "Scroll"),
                 ("Ctrl+O", "Toggle tool details"), ("F2", "Toggle header"), ("Ctrl+C", "Cancel or clear draft")]
        ui.add(table("Commands", ("Command", "Action"), rows))
    elif cmd == "new":
        await ui.select(rt.store.create_session()["id"])
    elif cmd == "workspace":
        ui.add(table("Workspace", ("Setting", "Value"), [
            ("Path", rt.workspace), ("Source", rt.workspace_source), ("Mode", ui.effective_mode),
        ]))
    elif cmd == "sessions":
        sessions = await ui.load_sessions()
        ui.add(table("Sessions", ("Title", "Session", "Created"),
                     [(s.title or s.preview or "Empty session", s.id, s.created_at[:10]) for s in sessions]))
    elif cmd in ("resume", "switch"):
        if not arg:
            raise ValueError(f"Usage: /{cmd} TITLE|ID")
        if arg not in ui.sessions:
            await ui.load_sessions()
        await ui.select(resolve(ui.sessions, arg))
    elif cmd == "continue":
        try:
            await ui.turn(None)
        except ResumeUnavailable:
            ui.notice(NO_INTERRUPTED_TASK)
    elif "/" + cmd in AGENT_COMMANDS:
        sid = ui.state.sid
        if ui.child:
            raise ValueError("Open the parent session to manage agents.")
        ui.set_agents(rt.agents.list(sid))
        if cmd == "agents":
            rows = [(a["name"], a["parent"] or "—", a["status"], f"{a['elapsed']:.0f}s", a["activity"])
                    for a in ui.agents]
            ui.add(table("Agents · snapshot", ("Name", "Parent", "State", "Time", "Activity"), rows))
        else:
            child = next((a for a in ui.agents if a["name"] == arg and a["agent_id"] != sid), None)
            if not child:
                raise ValueError("Choose a child by name. See /agents.")
            if cmd == "agent":
                await ui.inspect_agent(arg, child["agent_id"])
            else:
                ui.notice(await rt.agents.interrupt(sid, arg))
    elif cmd == "theme":
        if arg:
            ui.change_theme(arg)
        else:
            ui.add(Block("note", "Terminal theme", f"{ui.theme_choice} · {ui.palette.name}"))
    elif cmd == "mode":
        if arg and arg not in MODES:
            raise ValueError("Choose " + ", ".join(MODES))
        if arg:
            await ui.set_mode(arg)
        ui.add(Block("note", "Permission mode", ui.effective_mode))
    elif cmd == "observe":
        result = await rt.observe(ui.state.sid)
        ui.add(Block("note", "Observation", f"Observed batches · {result['observed_batches']}"))
    elif cmd == "compact":
        result = await rt.compact_async(ui.state.sid)
        await ui.refresh()
        ui.add(Block("note", "Context compaction", f"Summarized through sequence {result['data']['through_seq']}"
                     if result else "Already compact"))
    elif cmd in ("stats", "trace", "replay"):
        generation = ui.generation
        block = await asyncio.to_thread(inspection, rt.store.path, ui.state.sid, cmd)
        if generation == ui.generation:
            if cmd == "stats":
                settings = (("mode", ui.effective_mode), ("sandbox", ui.sandbox_label),
                            ("approval", ui.approval_label), ("model", rt.model))
                if ui.sandbox_label == "landlock" and rt.sandbox_warning:
                    settings += (("sandbox fallback", rt.sandbox_warning),)
                block = replace(block, rows=block.rows[:1] + settings + block.rows[1:])
            ui.add(block)
    elif cmd == "clear":
        ui.state.clear()
    elif cmd == "older":
        await ui.load_older()
    elif cmd == "quit":
        ui.exit()

