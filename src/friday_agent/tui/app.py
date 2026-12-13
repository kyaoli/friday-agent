"""Own the terminal application, one foreground operation and its approval focus."""

import asyncio
from dataclasses import dataclass, replace
import json
import os
from time import monotonic

from prompt_toolkit.history import FileHistory

from ..cli import FULL_ACCESS_PROMPT, MODES
from ..projections import stats
from ..replay import read_session_events
from ..runtime import ConfigurationError
from ..sandbox import effective_sandbox
from . import commands, theme
from .layout import build
from .sessions import name_session, sessions
from .state import Block, Transcript


@dataclass
class Approval:
    name: str
    arguments: str
    reason: str
    future: asyncio.Future
    allow: bool = False


def history_file(root):
    path = root / "chat.history"
    fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)
    return FileHistory(str(path))


class TuiController:
    def __init__(self, *, input=None, output=None, theme=None):
        self.theme_flag = theme
        self.feedback = ""
        self.feedback_until = 0
        self.input = input
        self.output = output
        self.application = None
        self.task = None
        self.approval = None
        self.approval_lock = asyncio.Lock()
        self.generation = 0
        self.sessions = {}
        self.title_tasks = set()
        self.header = True
        self.select_text = False
        self.expanded = False
        self.scroll = None
        self.modal_scroll = 0
        self.closing = False
        self.started = 0
        self.operation = ""
        self.inspecting = None
        self.agent_command = None

    @property
    def effective_mode(self):
        return "read-only" if self.child else self.mode

    @property
    def sandbox_label(self):
        if self.child:
            return "history"
        try:
            return effective_sandbox(self.mode, self.rt.sandbox_for(self.mode))
        except ConfigurationError:
            return "unavailable"

    @property
    def approval_label(self):
        return "off" if self.effective_mode == "full-access" else self.rt.policy.approval

    def notice(self, message):
        self.feedback = message
        self.feedback_until = monotonic() + 2.5
        self.invalidate()
        asyncio.get_running_loop().call_later(2.5, self.invalidate)

    def change_theme(self, choice):
        if choice == "toggle":
            choice = "dark" if self.palette == theme.LIGHT else "light"
        if choice not in theme.CHOICES:
            raise ValueError("Choose auto, light, dark or toggle.")
        try:
            theme.save(self.rt.root, choice)
        except OSError as exc:
            self.notice(f"Could not save theme · {exc.strerror}")
            return
        self.theme_choice = choice
        self.palette = theme.resolve(choice)
        self.notice("Theme → " + choice)

    async def set_mode(self, value):
        if self.child:
            self.notice("Child history · change mode in the parent")
            return
        if value == "full-access" and self.mode != value:
            if not await self.confirm(*FULL_ACCESS_PROMPT):
                self.notice("Mode unchanged")
                return
        self.mode = value
        self.notice("Mode → " + value)

    def cycle_mode(self):
        if self.task:
            self.notice("Mode is locked while busy")
        else:
            value = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
            self.start_operation("/mode", self.set_mode(value))

    def invalidate(self):
        if self.application:
            self.application.invalidate()

    def add(self, block):
        self.state.append(block)
        self.invalidate()

    def snapshot(self, sid):
        events = read_session_events(self.rt.store.path, sid)
        return events, stats(events)

    async def load_sessions(self):
        self.sessions = await asyncio.to_thread(sessions, self.rt.store)
        return self.sessions.values()

    async def name(self, sid):
        title = await name_session(self.rt, sid)
        if title:
            self.sessions[sid] = replace(self.sessions[sid], title=title)
            self.invalidate()

    async def select(self, sid):
        generation = self.generation = self.generation + 1
        events, totals = await asyncio.to_thread(self.snapshot, sid)
        await self.load_sessions()
        if generation != self.generation:
            return
        self.child = self.rt.store.memory_mode(sid) == "read_only"
        self.set_agents([] if self.child else self.rt.agents.list(sid))
        self.state = Transcript(sid)
        self.state.reconcile(events)
        if warning := self.rt.workspace_warning(sid, events):
            self.state.append(Block("note", "Workspace changed", warning))
        self.totals = totals
        self.scroll = None
        self.invalidate()

    def set_agents(self, rows):
        self.agents = rows
        self.agents_updated = monotonic()

    async def inspect_agent(self, name, sid):
        events = await asyncio.to_thread(read_session_events, self.rt.store.path, sid)
        snapshot = Transcript(sid, max(1, len(events)))
        snapshot.reconcile(events)
        if not snapshot.blocks:
            snapshot.append(Block("note", name, "No recorded steps yet."))
        self.inspecting = snapshot
        self.inspection_name = name
        self.parent_scroll, self.scroll = self.scroll, None
        self.invalidate()

    def dismiss_inspection(self):
        if self.inspecting:
            self.inspecting = None
            self.scroll = self.parent_scroll
            self.invalidate()

    async def refresh(self):
        generation = self.generation
        events, totals = await asyncio.to_thread(self.snapshot, self.state.sid)
        if not self.sessions[self.state.sid].title:
            await self.load_sessions()
        if generation == self.generation:
            self.state.reconcile(events)
            self.state.draft = ""
            self.totals = totals
            self.invalidate()

    async def load_older(self):
        generation = self.generation
        state = self.state
        events = await asyncio.to_thread(read_session_events, self.rt.store.path, state.sid)
        if generation == self.generation:
            older = Transcript(state.sid, state.limit + 100)
            older.reconcile(events)
            self.state = older
            self.scroll = 0
            self.invalidate()

    async def confirm(self, name, arguments, reason):
        async with self.approval_lock:
            if self.closing or not self.application or not self.application.is_running:
                return False
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            pending = Approval(name, arguments, reason, asyncio.get_running_loop().create_future())
            self.approval = pending
            self.modal_scroll = 0
            self.application.layout.focus(self.modal)
            self.invalidate()
            try:
                return await pending.future
            finally:
                if self.approval is pending:
                    self.approval = None
                    self.application.layout.focus(self.editor)
                    self.invalidate()

    def decide(self, pending, allow):
        if pending is self.approval and pending and not pending.future.done():
            pending.future.set_result(allow)

    async def turn(self, prompt):
        async def emit(frame):
            if frame["type"] == "agents":
                self.set_agents(frame["agents"])
            else:
                self.state.feed(frame)
            self.invalidate()

        had_title = bool(self.sessions[self.state.sid].title)
        self.operation = "Turn"
        self.state.activity = "Thinking"
        try:
            status = await self.rt.run_turn(self.state.sid, prompt, mode=self.effective_mode, emit=emit)
        finally:
            await self.refresh()
        if status == "completed" and not had_title:
            task = asyncio.create_task(self.name(self.state.sid))
            self.title_tasks.add(task)
            task.add_done_callback(self.title_tasks.discard)

    def submit(self):
        line = self.editor.text.strip()
        if not line or self.closing or self.agent_command:
            return
        name = line.split()[0] if line.startswith("/") else "Turn"
        if self.task and (self.operation != "Turn" or name not in commands.AGENT_COMMANDS):
            return
        if self.inspecting and name not in commands.AGENT_COMMANDS:
            self.notice("Press Esc to return to the parent session")
            return
        if self.state.sid.startswith("sub_") and name in ("Turn", "/continue", "/compact", "/observe"):
            self.notice("Agent history only · continue in the parent session")
            return
        self.dismiss_inspection()
        self.editor.buffer.reset(append_to_history=not line.startswith("/"))
        if self.task:
            self.agent_command = asyncio.create_task(self.perform(line))
            self.agent_command.add_done_callback(self.finished)
        else:
            self.start_operation(name, self.perform(line))

    def start_operation(self, name, operation):
        self.started = monotonic()
        self.operation = name
        self.task = asyncio.create_task(operation)
        self.task.add_done_callback(self.finished)
        self.tick(self.task)
        self.invalidate()

    def tick(self, task):
        if self.task is task and not task.done() and not self.closing:
            self.invalidate()
            asyncio.get_running_loop().call_later(0.05, self.tick, task)

    async def perform(self, line):
        if line.startswith("/"):
            await commands.execute(self, line)
        else:
            await self.turn(line)

    def finished(self, task):
        if self.task is task:
            self.task = None
        if self.agent_command is task:
            self.agent_command = None
        if not task.cancelled() and (error := task.exception()) is not None:
            self.add(Block("note", "Request failed", str(error)))
        self.invalidate()

    def cancel(self):
        if self.task:
            if not self.task.done() and not self.task.cancelling():
                self.task.cancel()
        else:
            self.editor.buffer.reset()

    def exit(self):
        self.closing = True
        if self.application.is_running:
            self.application.exit()

    async def run(self, rt, sid, mode):
        self.rt, self.mode = rt, mode
        self.theme_choice = theme.preference(rt.root, self.theme_flag)
        self.palette = theme.resolve(self.theme_choice)
        if self.theme_flag is not None:
            theme.save(rt.root, self.theme_choice)
        await self.select(sid or rt.store.create_session()["id"])
        self.application = build(self, history_file(rt.root))
        try:
            await self.application.run_async()
        except EOFError:
            pass
        finally:
            self.closing = True
            task = self.task
            if task:
                self.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if self.agent_command:
                await asyncio.gather(self.agent_command, return_exceptions=True)
            await asyncio.gather(*self.title_tasks)
        return 0

