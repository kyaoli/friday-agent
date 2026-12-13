"""Bounded, read-only child turns, executed while the parent holds its own lease."""

import asyncio
import json
import sqlite3
from uuid import NAMESPACE_URL, uuid5

from .policy import Policy
from .spill import READ_SPILL_SCHEMA, SpillStore
from .tools import WorkspaceTools, _tool

DEFAULT_SUBAGENT_CONCURRENCY = 3
MAX_STEPS = 6
MAX_SECONDS = 120
CHILD_TOOLS = ("read_file", "list_dir", "read_spill")
SPAWN_SCHEMA = _tool(
    "spawn_subagent",
    "Delegate a self-contained question to an isolated read-only child. Include all context it needs. "
    "For independent questions declare multiple children together in a single step to run them concurrently. "
    "It can read this workspace. Returns its session ID, status and final answer.",
    {
        "task": {"type": "string", "minLength": 1, "maxLength": 8000},
        "tools": {"type": "array", "items": {"type": "string", "enum": list(CHILD_TOOLS)},
                  "uniqueItems": True, "description": "Optional subset of read-only child tools."},
        "max_steps": {"type": "integer", "minimum": 1, "maximum": MAX_STEPS,
                      "description": "Tool-enabled steps (default 4), followed by a final answer without tools."},
        "timeout_seconds": {"type": "number", "minimum": 0.05, "maximum": MAX_SECONDS},
    }, ["task"],
)


def child_session_id(parent_id: str, turn: int, step: int, call_id: str) -> str:
    """The immutable declaration already points to the child when a worker dies."""
    identity = json.dumps([parent_id, turn, step, call_id], ensure_ascii=True)
    return "sub_" + uuid5(NAMESPACE_URL, identity).hex


def _parse(params):
    if not isinstance(params, dict) or set(params) - {"task", "tools", "max_steps", "timeout_seconds"}:
        raise ValueError("Unsupported subagent argument.")
    task = params.get("task")
    if not isinstance(task, str) or not task.strip() or len(task) > 8000:
        raise ValueError("Subagent task must contain 1 to 8000 characters.")
    steps, timeout = params.get("max_steps", 4), params.get("timeout_seconds", 60)
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"max_steps must be an integer from 1 to {MAX_STEPS}.")
    if type(timeout) not in (int, float) or not 0.05 <= timeout <= MAX_SECONDS:
        raise ValueError(f"timeout_seconds must be from 0.05 to {MAX_SECONDS}.")
    names = params.get("tools", list(CHILD_TOOLS))
    if not isinstance(names, list) or len(names) > len(CHILD_TOOLS) or any(n not in CHILD_TOOLS for n in names):
        raise ValueError("Only read-only child tools may be requested.")
    if len(set(names)) != len(names):
        raise ValueError("Choose each child tool once.")
    return task, steps, timeout, frozenset(names)


class ChildTools:
    def __init__(self, workspace, spill, allowed):
        self.workspace = workspace
        self.spill = spill
        self.allowed = allowed
        self.schemas = [s for s in [*workspace.schemas, READ_SPILL_SCHEMA]
                        if s["function"]["name"] in allowed]

    def risk(self, name):
        return "read_only" if name in self.allowed else "blocked"

    async def execute(self, name, arguments):
        if name not in self.allowed:
            return "error", "Tool is outside the child's read-only grant."
        if name == "read_spill":
            try:
                params = json.loads(arguments)
                if not isinstance(params, dict):
                    raise ValueError
                return "completed", self.spill.read(**params)
            except (ValueError, TypeError, RecursionError, OSError):
                return "error", "Invalid child spill handle or slice."
        return await self.workspace.execute(name, arguments)


def _ungated_child(call):
    return call["name"] == "spawn_subagent" and call["risk"] == "delegation" and call.get("child_session_id")


def child_batch_end(calls, start):
    """Only workspace reads can be interleaved: a spill read may address an earlier result seq."""
    end = start + 1
    if _ungated_child(calls[start]):
        for index in range(end, len(calls)):
            call = calls[index]
            if _ungated_child(call):
                end = index + 1
            elif call["risk"] != "read_only" or call["name"] not in ("read_file", "list_dir"):
                break
    return end


async def gather_children(turn, step, calls, execute):
    # Only the children fan out. Intervening workspace reads share one coroutine
    # and execute in declaration order; trailing reads stay on the single-call path.
    lanes = [[i] for i, call in enumerate(calls) if call["name"] == "spawn_subagent"]
    reads = [i for i, call in enumerate(calls) if call["name"] != "spawn_subagent"]
    if reads:
        lanes.append(reads)
    results = [None] * len(calls)

    async def run_lane(indices):
        for index in indices:
            results[index] = await execute(turn, step, calls[index], grouped=True)

    # Wait for all leases to close. Cancelling the parent still cancels the gather.
    outcomes = await asyncio.gather(*(run_lane(indices) for indices in lanes), return_exceptions=True)
    for indices, error in zip(lanes, outcomes, strict=True):
        index = indices[0]
        if isinstance(error, asyncio.CancelledError) and calls[index]["name"] == "spawn_subagent":
            # A child stream cancelled itself. Its siblings and parent can still settle.
            results[index] = ("tool/result", {
                "step": step, "call_id": calls[index]["call_id"], "status": "cancelled",
                "started_at": None, "tool_ms": None, "content": "Child execution was cancelled. Its outcome is unknown.",
            })
        elif isinstance(error, BaseException):
            raise error
    return results


async def spawn_subagent(runtime, turn, step, call, params, *, workspace=None):
    """Return through the original tool/result boundary; never append to an unlocked parent."""
    from .engine import Engine

    try:
        task, tool_steps, timeout, allowed = _parse(params)
    except ValueError as exc:
        return "error", str(exc)
    sid = child_session_id(turn.sid, turn.number, step, call["call_id"])
    if turn.sid.startswith("sub_") or call.get("child_session_id") != sid:
        return "error", "Invalid delegation binding."
    parent = workspace.root if workspace is not None else runtime.workspace_for(turn.sid)
    workspace = WorkspaceTools(parent, mode="read-only", create=False)
    store = runtime.store
    try:
        store.create_session(sid=sid, memory_mode="read_only")
    except sqlite3.IntegrityError:
        return "error", "Child already exists. Its earlier outcome is unknown."
    tools = ChildTools(workspace, SpillStore(runtime.root, sid), allowed)
    answer = None
    with store.exclusive(sid):
        engine = Engine(store, runtime._provider(), tools, max_steps=tool_steps + 1,
                        compact_tokens=runtime.compact_tokens, spill_chars=runtime.spill_chars,
                        policy=Policy("read-only", "never"))
        try:
            async with asyncio.timeout(timeout):
                status = await engine.run(sid, task)
        except TimeoutError:
            status = "timeout"
        if status == "completed":
            answer = next(e["data"]["message"]["content"] for e in reversed(store.events(sid))
                          if e["type"] == "assistant/message")
    return ("completed" if status == "completed" else "error"), json.dumps(
        {"child_session_id": sid, "status": status, "answer": answer}, ensure_ascii=False,
    )
