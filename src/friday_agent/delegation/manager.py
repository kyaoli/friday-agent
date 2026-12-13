"""A team lives under its root session lease; only a session owner writes its ledger."""

import asyncio
from contextlib import asynccontextmanager, closing
import json
from time import monotonic
from uuid import uuid4

from . import child_session_id, mailbox
from .context import completed_history
from .tools import validate
from .types import Agent


class AgentManager:
    def __init__(self, runtime, concurrency, depth, budget):
        self.runtime = runtime
        self.slots = asyncio.Semaphore(concurrency)
        self.depth = depth
        self.budget = budget
        self.teams = {}

    @asynccontextmanager
    async def scope(self, engine, sid, emit):
        team = Team(self, engine.policy, sid, emit, engine.team_step_limit)
        self.teams[sid] = team
        engine.team = team
        engine.agent = team.root
        try:
            team.restore()
            yield
        finally:
            try:
                await team.stop(team.root)
            finally:
                engine.team = None
                del self.teams[sid]

    def list(self, sid):
        if sid in self.teams:
            return self.teams[sid].listing()
        team = Team(self, None, sid, None)
        team.restore(repair=False)
        team.root.status = "idle"
        return team.listing()

    async def interrupt(self, sid, name):
        team = self.teams.get(sid)
        if not team or name not in team.members or name == "root":
            return "No such active worker."
        return await team.stop(team.members[name])


class Team:
    def __init__(self, manager, policy, sid, emit, step_limit=None):
        self.manager = manager
        self.runtime = manager.runtime
        self.store = self.runtime.store
        self.policy = policy
        self.emit = emit
        self.root = Agent(sid, "root", status="running", started=monotonic())
        self.members = {"root": self.root}
        self.steps_left = step_limit
        self.remaining = manager.budget
        self.activations = 0
        self.stopping = set()
        self.root.activation = uuid4().hex

    def take_step(self, agent):
        """Admit model steps synchronously, reserving a delivery step and a reply for the lead."""
        reserve = 2 if agent.depth else 0
        if agent.depth and self.remaining <= 0:
            return -1
        if self.steps_left is not None and self.steps_left <= reserve:
            return -1
        if agent.depth:
            self.remaining -= 1
        if self.steps_left is None:
            return None
        self.steps_left -= 1
        return self.steps_left - reserve

    def listing(self):
        return [a.info() for a in self.members.values()]

    def restore(self, repair=True):
        for sid, data, seq, kind, last in mailbox.children(self.store, self.root.sid):
            a = Agent(sid, data["name"], data["parent"], data["depth"],
                      steps=data["steps"], timeout=data["timeout"])
            self.members[a.name] = a
            a.activation = last["activation_id"]
            a.elapsed = last.get("elapsed", 0)
            state = kind.split("/")[1]
            a.status = {"completed": "idle", "started": "running", "spawned": "queued"}.get(state, state)
            if repair and state in {"started", "spawned"}:
                with self.store.exclusive(sid):
                    self.store.repair(sid)
                    self.finish(a, self.store.events(sid)[seq:], "interrupted")

    async def refresh(self):
        if self.emit:
            try:
                await self.emit({"type": "agents", "agents": self.listing()})
            except Exception:
                pass  # A detached terminal does not cancel a team.

    def descendants(self, agent):
        for child in list(self.members.values()):
            if child.parent == agent.name:
                yield child
                yield from self.descendants(child)

    def busy(self, agent):
        return any(a.status in {"queued", "running", "waiting"} for a in self.descendants(agent))

    async def acquire(self, a):
        if a.depth:
            a.status = "queued"
            await self.manager.slots.acquire()
            a.held = True
        a.status = "running"

    def release(self, a):
        if a.held:
            self.manager.slots.release()
            a.held = False

    async def wait(self, a, target=None, seconds=60, *, join=False):
        self.release(a)
        a.status = "waiting"
        await self.refresh()
        try:
            async with asyncio.timeout(seconds):
                while True:
                    a.wake.clear()
                    if not join and mailbox.pending(self.store, a.sid):
                        return "Inbox updated."
                    if target and target.status not in {"running", "waiting", "queued"}:
                        return json.dumps(target.info())
                    if not target and (join or not a.depth) and not self.busy(a):
                        return "No active descendants."
                    await a.wake.wait()
        except TimeoutError:
            return "Wait expired; tasks were not cancelled."
        finally:
            if not asyncio.current_task().cancelling():
                await self.acquire(a)
                await self.refresh()

    async def stop(self, a, close=False):
        group = [a, *self.descendants(a)]
        tasks = [c.task for c in group if c.task and not c.task.done()]
        self.stopping.update(c.name for c in group)
        try:
            for task in tasks:
                if not task.cancelling():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for c in reversed(group):
                if not c.depth:
                    continue
                if c.status == "queued":  # Cancelled before the coroutine entered.
                    self.finish(c, [], "cancelled")
                if close and c.status != "closed":
                    self.store.append_many(c.sid, [("agent/closed", {"activation_id": c.activation})])
                    c.status = "closed"
            if tasks or close:
                await self.refresh()
            return f"{a.name}: {a.status}"
        finally:
            self.stopping.difference_update(c.name for c in group)

    def launch(self, a, prompt, history=None):
        if self.remaining <= 0 or self.activations >= self.manager.budget:
            raise ValueError("Team worker step budget exhausted.")
        self.activations += 1
        a.started = monotonic()
        a.status = "queued"
        a.activity = ""
        a.activation = uuid4().hex
        self.store.append_many(a.sid, [("agent/started", {"activation_id": a.activation})])
        a.task = asyncio.create_task(self.run(a, prompt, history), name=a.name)

    async def run(self, a, prompt, history):
        async def observe(frame):
            if frame["type"] == "event":
                event = frame["event"]
                if event["type"] in {"step/start", "tool/call"}:
                    a.activity = event["data"].get("name", "thinking")
                    await self.refresh()

        start = len(self.store.events(a.sid))
        status = "failed"
        try:
            await self.acquire(a)
            with self.runtime.claim(a.sid, prompt, team=self, worker=a) as engine:
                engine.history = history
                status = await engine.run(a.sid, prompt, observe)
        except asyncio.CancelledError:
            status = "cancelled"
        except Exception:
            with self.store.exclusive(a.sid):
                self.store.repair(a.sid)
        finally:
            self.release(a)
            self.finish(a, self.store.events(a.sid)[start:], status)
            # A message can arrive during the last answer or MCP teardown, after the
            # final request was frozen. Give it a new activation, never drop it.
            if (a.status == "idle" and self.remaining and self.activations < self.manager.budget
                    and a.name not in self.stopping
                    and mailbox.pending(self.store, a.sid)):
                self.launch(a, "Continue with the new inbox instruction.")
            await self.refresh()

    def finish(self, a, tail, status):
        end = next((e for e in reversed(tail) if e["type"] == "turn/end"), None)
        if end:
            status = end["data"]["status"]
        kind = status if status in {"completed", "cancelled"} else "failed"
        content = f"Worker {status}. Inspect workspace before repeating any unfinished operation."
        if kind == "completed":
            content = next(e["data"]["message"]["content"] for e in reversed(tail)
                           if e["type"] == "assistant/message")
        parent = self.members[a.parent]
        notice = mailbox.envelope(a, parent, kind, content)
        a.elapsed = monotonic() - a.started if a.started else 0
        self.store.append_many(a.sid, [
            (f"agent/{kind}", {"activation_id": a.activation, "status": status, "elapsed": a.elapsed}),
            ("agent/message_sent", notice),
        ])
        a.status = "idle" if kind == "completed" else kind
        a.started = 0
        a.activity = ""
        for member in self.members.values():
            member.wake.set()

    def spawn(self, sender, turn, step, call, p):
        sid = child_session_id(sender.sid, turn.number, step, call["call_id"])
        if sender.depth >= self.manager.depth or call.get("child_session_id") != sid:
            raise ValueError("Invalid delegation binding or depth.")
        name = p.get("name", sid[:12])
        if name in self.members:
            raise ValueError("Name already taken. Send a message to continue an existing worker.")
        if self.activations >= self.manager.budget or self.remaining <= 0:
            raise ValueError("Team worker budget exhausted.")
        a = Agent(sid, name, sender.name, sender.depth + 1,
                  steps=p.get("max_steps", 30), timeout=p.get("timeout_seconds", 900))
        mode = p.get("context", "fresh")
        data = {"name": name, "parent": sender.name, "depth": a.depth,
                "root_session_id": self.root.sid, "parent_session_id": sender.sid,
                "context": mode, "steps": a.steps, "timeout": a.timeout, "activation_id": ""}
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.store.create_session_in(db, sid=sid, memory_mode="read_only")
            self.store.append_in(db, sid, [("agent/spawned", data)])
        self.members[name] = a
        self.launch(a, p["task"], completed_history(turn.events) if mode == "fork" else None)
        return json.dumps(a.info())

    async def execute(self, sender, name, p, turn, step, call):
        validate(name, p)
        if sender.name in self.stopping:
            raise ValueError("Agent is stopping.")
        target = self.members.get(p.get("target"))
        if "target" in p and (not target or target is sender or target.name in self.stopping):
            raise ValueError("Choose another available member of this team.")
        if name == "list_agents":
            return json.dumps({"agents": self.listing(), "worker_steps_left": self.remaining})
        if name == "wait_agent":
            return await self.wait(sender, target, p.get("timeout_seconds", 60))
        if name == "spawn_subagent":
            result = self.spawn(sender, turn, step, call, p)
        elif name == "send_message":
            if target.status == "closed":
                raise ValueError("Agent closed.")
            if target.status in {"idle", "failed", "cancelled"}:
                self.launch(target, "Continue with the new inbox instruction.")
            message = mailbox.envelope(sender, target, "message", p["message"])
            await turn.append([("agent/message_sent", message)])
            target.wake.set()
            result = f"Queued for {target.name}."
        else:
            if target not in self.descendants(sender):
                raise ValueError("Only descendants can be stopped.")
            return await self.stop(target, close=name == "close_agent")
        await self.refresh()
        return result
