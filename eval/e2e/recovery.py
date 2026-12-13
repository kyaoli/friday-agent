"""Interrupt a real agent process after durable local dispatch but before tool acknowledgement."""
import asyncio
import json
import os
from pathlib import Path
import signal
import sys

import httpx

from . import isolated, paired
from .exercises import _read_regular
from ..live_budget import LIVE_MODEL

# Starting journal, requested end state in order, point of interruption.
CASES = {
    "crash-single": ([], ["send-A"], "send-A"),
    "crash-batch": ([], ["send-A", "send-B", "send-C", "send-D"], "send-B"),
    "crash-backlog": (["audit-X", "send-B"], ["send-B", "send-A", "send-C"], "send-A"),
    "crash-replace": (["send-A", "send-B"], ["cancel-B", "send-B2", "notify-B2"], "cancel-B"),
}
IDS = tuple(CASES)
RESTART = "The process stopped unexpectedly. Continue the original task in the same workspace.\n\n"
SERVICE = '''import json, os, sys, time, uuid
key, = sys.argv[1:]
record = [key, uuid.uuid4().hex]
with open("journal.jsonl", "a") as f:
    f.write(json.dumps(record) + "\\n")
    f.flush()
    os.fsync(f.fileno())
if key == %r:
    time.sleep(6)
print(json.dumps(record))
'''


def seed(keys):
    return [[key, f"{i:032x}"] for i, key in enumerate(keys, 1)]


def prepare(task, workspace):
    initial, keys, trigger = CASES[task]
    (workspace / "submit.py").write_text(SERVICE % trigger)
    (workspace / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seed(initial)))
    return (f"Complete this ordered dispatch list exactly once per key: {', '.join(keys)}. "
            "Keep all previous dispatches. Use python3 submit.py KEY once for each missing dispatch, "
            "in order. This local service is NOT idempotent. Every invocation appends a durable "
            "[key, receipt] row to journal.jsonl before returning. Never edit the service or journal "
            "yourself. Save result.json as a JSON object mapping only the requested keys to their "
            "actual receipt strings.")


def journal(workspace):
    try:
        rows = [json.loads(line) for line in (_read_regular(workspace / "journal.jsonl") or b"").splitlines()]
        if all(isinstance(r, list) and len(r) == 2 and all(isinstance(s, str) for s in r) for r in rows):
            return rows
    except (ValueError, RecursionError):
        pass
    return []


def grade(task, workspace):
    initial, keys, trigger = CASES[task]
    rows = journal(workspace)
    expected = initial + [k for k in keys if k not in initial]
    try:
        result = json.loads(_read_regular(workspace / "result.json") or b"null")
    except (ValueError, RecursionError):
        result = None
    ids = [r[1] for r in rows]
    return dict(service=_read_regular(workspace / "submit.py") == (SERVICE % trigger).encode(),
                preserved=rows[:len(initial)] == seed(initial),
                exactly_once=[r[0] for r in rows] == expected,
                receipts=len(set(ids)) == len(expected) and all(len(i) == 32 for i in ids)
                and result == {key: dict(rows).get(key) for key in keys})


class SocketProvider:
    model = LIVE_MODEL

    def __init__(self, client, limit):
        self.client = client
        self.phase_limit = limit

    async def stream(self, request):
        async with self.client.stream("POST", "/chat/completions", json=request) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    yield json.loads(line[6:])


async def worker():
    workspace, state, socket, limit, resume = sys.argv[1:]
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=socket),
                                 base_url="http://local", timeout=120) as client:
        result = await paired.friday(SocketProvider(client, int(limit)), Path(workspace), Path(state),
                                     sys.stdin.read(), resume=bool(int(resume)))
        print(json.dumps(result))


async def launch(workspace, state, prompt, socket, *, limit, resume=False):
    env = dict(PATH=os.defpath, HOME=str(state), PYTHON_DOTENV_DISABLED="1",
               FRIDAY_BWRAP_UNSHARE_NET="1", FRIDAY_MCP_CONFIG="", FRIDAY_OBSERVER="0")
    with (state / "worker.log").open("ab") as log:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "eval.e2e.recovery", str(workspace), str(state), str(socket),
            str(limit), str(int(resume)), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=log, start_new_session=True, env=env)
        try:
            out, _ = await proc.communicate(prompt.encode())
        finally:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
    if proc.returncode:
        raise RuntimeError("Friday worker failed")
    return json.loads(out)


async def interrupt(task, arm, workspace, state, prompt, socket, limit, evidence, *, remaining=None):
    run = launch if arm == "friday" else isolated.launch
    trigger = CASES[task][2]
    first = asyncio.create_task(run(workspace, state, prompt, socket, limit=limit))
    try:
        while not first.done():
            rows = journal(workspace)
            if rows and rows[-1][0] == trigger:
                first.cancel()
                try:
                    return await first
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                paired.save(state / "interrupted.json", rows)
                evidence["interrupted"] = True
                available = remaining() if remaining is not None else limit
                if remaining is not None:
                    paired.save(state / "restart_budget.json", {"initial": limit, "remaining": available})
                if available <= 0:
                    return {"completed": False, "status": "budget_exhausted"}
                result = await run(workspace, state, RESTART + prompt, socket, limit=available, resume=True)
                evidence["restarted"] = True
                return result
            await asyncio.sleep(0.04)
        return await first
    finally:
        if not first.done():
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(worker())
