"""Commands and completion share the same definitions."""

import asyncio
from dataclasses import dataclass, replace

from prompt_toolkit.completion import Completer, Completion

from ..cli import MODES
from ..projections import stats, trajectory
from ..replay import read_session_events, replay
from .state import Block


@dataclass(frozen=True)
class CommandDef:
    name: str
    args: str
    description: str


COMMANDS = (
    CommandDef("help", "", "Show commands and keyboard shortcuts"),
    CommandDef("new", "", "Start a session"),
    CommandDef("sessions", "", "List local sessions"),
    CommandDef("switch", "ID", "Open a session"),
    CommandDef("resume", "[ID]", "Continue an unfinished turn"),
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
        if cmd == "/mode":
            return MODES
        if cmd == "/theme":
            return ("light", "dark", "auto", "toggle")
        if cmd in ("/switch", "/resume"):
            return self.controller.session_ids
        return ()

    def get_completions(self, document, complete_event):
        line = document.text_before_cursor
        if not line.startswith("/") or "\n" in line or document.text_after_cursor:
            return
        cmd, space, arg = line.partition(" ")
        prefix = arg if space else cmd[1:]
        choices = self.arguments(cmd) if space else DEFINITIONS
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
                 ("Ctrl+↑ / ↓", "Scroll one line"), ("Alt+Enter", "Insert newline"), ("PgUp / PgDn", "Scroll"),
                 ("Ctrl+O", "Toggle tool details"), ("F2", "Toggle header"), ("Ctrl+C", "Cancel or clear draft")]
        ui.add(table("Commands", ("Command", "Action"), rows))
    elif cmd == "new":
        await ui.select(rt.store.create_session()["id"])
    elif cmd == "sessions":
        sessions = await asyncio.to_thread(rt.store.list_sessions)
        ui.session_ids = [s["id"] for s in sessions]
        ui.add(table("Sessions", ("Session", "Created"), [(s["id"], s["created_at"]) for s in sessions]))
    elif cmd in ("switch", "resume"):
        if arg:
            await ui.select(arg)
        elif cmd == "switch":
            raise ValueError("Usage: /switch ID")
        if cmd == "resume":
            await ui.turn(None)
    elif cmd == "theme":
        if arg:
            ui.change_theme(arg)
        else:
            ui.add(Block("note", "Terminal theme", f"{ui.theme_choice} · {ui.palette.name}"))
    elif cmd == "mode":
        if arg and arg not in MODES:
            raise ValueError("Choose " + ", ".join(MODES))
        if arg:
            ui.set_mode(arg)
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
                settings = (("mode", ui.effective_mode), ("sandbox", rt.sandbox),
                            ("approval", rt.policy.approval), ("model", rt.model))
                block = replace(block, rows=block.rows[:1] + settings + block.rows[1:])
            ui.add(block)
    elif cmd == "clear":
        ui.state.clear()
    elif cmd == "older":
        await ui.load_older()
    elif cmd == "quit":
        ui.exit()

