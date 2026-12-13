"""Kill a live Friday worker at deterministic persistence boundaries, then cold-start it.

Only the model and the approval decision are scripted. A temporary SQLite trigger
stops inside the actual write transaction; append_many returns *after* commit.
No polling for a narrow race, copied databases or production fault switches.
"""

import asyncio
from collections import Counter
from contextlib import closing
import multiprocessing
import os
import select
import signal

import pytest

from friday_agent.delegation import mailbox
from friday_agent.projections import can_resume
from friday_agent.replay import read_session_events, replay
from friday_agent.runtime import ResumeUnavailable, Runtime
from friday_agent.store import BusyError

from test_delegation import TeamProvider, WAIT, batch, fixture, spawn
from test_engine import ScriptedProvider, chunk, payloads, reply
from test_v2_memory import Observer


def _worker(root, workspace, sid, prompt, provider, point, pipe):
    hits = Counter()

    def checkpoint(name):
        hits[name] += 1
        if hits[name] > 1:
            name += f"#{hits[name]}"
        if name == point:
            pipe.send(name)
            pipe.recv()  # The parent checks the live lease and kills this process.

    def approve(name, args, reason):
        checkpoint("approval")
        return name == "read_file"

    async def emit(frame):
        if frame["type"] == "delta":
            checkpoint("stream")

    rt = Runtime(root, workspace=workspace, provider=provider, handler=approve)
    rt.observer_provider = Observer()
    connect = rt.store._connect
    append = rt.store.append_many

    def event(phase, session, kind):
        role = "child:" if session != sid else ""
        checkpoint(f"{phase}:{role}{kind}")

    def observed_connection():
        db = connect()
        db.create_function("probe", 2, lambda session, kind: event("insert", session, kind))
        db.execute("""CREATE TEMP TRIGGER crash_probe AFTER INSERT ON main.events
                      BEGIN SELECT probe(NEW.session_id, NEW.type); END""")
        return db

    def observed_append(session, records):
        rows = append(session, records)
        for row in rows:
            event("commit", session, row["type"])
        return rows

    memory_connect = rt.memory._connect

    def observed_memory():
        db = memory_connect()
        db.create_function("probe", 1, checkpoint)
        db.execute("""CREATE TEMP TRIGGER cursor_probe AFTER INSERT ON main.memory_observer_cursor
                      BEGIN SELECT probe('insert:cursor'); END""")
        db.execute("""CREATE TEMP TRIGGER receipt_probe AFTER INSERT ON main.memory_observer_receipts
                      BEGIN SELECT probe('insert:receipt'); END""")
        return db

    if point in {"insert:cursor", "insert:receipt"}:
        rt.memory._connect = observed_memory
    rt.store._connect = observed_connection
    rt.store.append_many = observed_append
    asyncio.run(rt.run_turn(sid, prompt, emit=emit))
    raise AssertionError(f"Worker passed {point} without stopping: {hits}")


def crash(rt, sid, point, provider, prompt="work", *, shell_fd=None):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_worker, args=(rt.root, rt.workspace, sid, prompt, provider, point, child))
    worker.start()
    child.close()
    try:
        if shell_fd is None:
            assert parent.poll(15), f"Timed out waiting for {point}"
            assert parent.recv() == point
        else:
            assert select.select([shell_fd], [], [], 15)[0] and os.read(shell_fd, 1) == b"!"
        with pytest.raises(BusyError), rt.store.exclusive(sid):
            pytest.fail("Session lease released before the crash")
        prefix = read_session_events(rt.store.path, sid)
        worker.kill()
        worker.join(10)
        assert worker.exitcode == -signal.SIGKILL
        assert read_session_events(rt.store.path, sid) == prefix
        return prefix
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
        parent.close()
        worker.close()


def verify(rt, sid):
    rows = read_session_events(rt.store.path, sid)
    report = replay(rows)
    assert report["verified"]
    assert report["recorded_requests_checked"] == len(payloads(rows, "step/start"))
    assert rt.store.snapshot(sid) == rows  # No further repairs on a second open.
    return rows


def restart(rt, sid, prefix, *scripts):
    cold = Runtime(rt.root, workspace=rt.workspace, provider=ScriptedProvider(*scripts))
    rows = cold.store.snapshot(sid)
    assert rows[:len(prefix)] == prefix
    assert all(e["data"]["synthetic"] for e in rows[len(prefix):])
    assert verify(cold, sid) == rows
    return cold, rows


@pytest.mark.parametrize("point", ["insert:turn/start", "insert:system/message", "insert:user/message"])
async def test_uncommitted_input_is_not_resumable(tmp_path, point):
    rt, sid = fixture(tmp_path)
    prefix = crash(rt, sid, point, ScriptedProvider(reply("unused")))
    assert not prefix
    cold, rows = restart(rt, sid, prefix, reply("accepted"))
    assert not rows
    with pytest.raises(ResumeUnavailable):
        await cold.run_turn(sid, None)
    assert await cold.run_turn(sid, "new input") == "completed"
    assert [d["content"] for d in payloads(verify(cold, sid), "user/message")] == ["new input"]


@pytest.mark.parametrize("point", [
    "commit:user/message", "insert:step/start", "commit:step/start", "stream",
    "insert:assistant/attempt", "commit:assistant/attempt", "stream#2",
    "insert:assistant/message", "insert:step/end", "insert:turn/end", "commit:turn/end",
])
async def test_stream_retry_and_atomic_final_answer(tmp_path, point):
    rt, sid = fixture(tmp_path)
    provider = ScriptedProvider([chunk({"content": "discard-me"}), TimeoutError()], reply("original"))
    prefix = crash(rt, sid, point, provider)
    cold, rows = restart(rt, sid, prefix, reply("resumed"))
    assert len(payloads(rows, "user/message")) == 1
    if point in {"commit:assistant/attempt", "stream#2"}:
        assert [(a["attempt"], a["status"]) for a in payloads(rows, "assistant/attempt")] == [
            (1, "retrying"), (2, "interrupted")]
    if point == "commit:turn/end":
        assert rows == prefix and not can_resume(rows)
        with pytest.raises(ResumeUnavailable):
            await cold.run_turn(sid, None)
        assert not cold.provider.requests
        expected = "original"
    else:
        assert not payloads(prefix, "turn/end") and not payloads(prefix, "assistant/message")
        assert payloads(rows, "turn/end")[0]["status"] == "interrupted"
        assert await cold.run_turn(sid, None) == "completed"
        assert "discard-me" not in str(cold.provider.requests)
        expected = "resumed"
    final = verify(cold, sid)
    assert [d["message"]["content"] for d in payloads(final, "assistant/message")] == [expected]
    assert payloads(final, "turn/end")[-1]["status"] == "completed"


# A duplicate append is observable even when the final tool output would be identical.
APPEND_A = ("run_shell", {"command": "printf A >> journal"})
APPEND_B = ("run_shell", {"command": "printf B >> journal"})
READ = batch(("read_file", {"path": "journal"}))


@pytest.mark.parametrize("point, effects, settled", [
    ("insert:assistant/message", "", []),
    ("insert:tool/call", "", []),
    ("insert:tool/call#2", "", []),
    ("commit:tool/call", "", ["unknown", "unknown"]),
    ("insert:tool/result", "A", ["unknown", "unknown"]),
    ("commit:tool/result", "A", ["completed", "unknown"]),
    ("insert:tool/result#2", "AB", ["completed", "unknown"]),
    ("commit:tool/result#2", "AB", ["completed", "completed"]),
    ("insert:step/end", "AB", ["completed", "completed"]),
    ("commit:step/end", "AB", ["completed", "completed"]),
    ("commit:step/start#2", "AB", ["completed", "completed"]),
])
async def test_tool_batch_preserves_effects_and_reconciles_missing_work(tmp_path, point, effects, settled):
    rt, sid = fixture(tmp_path)
    journal = rt.workspace / "journal"
    journal.touch()
    prefix = crash(rt, sid, point, ScriptedProvider(batch(APPEND_A, APPEND_B), reply("done")))
    assert journal.read_text() == effects
    assert len(payloads(prefix, "tool/call")) == len(settled)
    assert len(payloads(prefix, "tool/result")) == settled.count("completed")

    # Explicit model decisions: inspect first, then issue only missing operations.
    missing = (APPEND_A, APPEND_B)[len(effects):]
    scripts = [READ]
    if missing:
        scripts.append(batch(*missing))
    cold, rows = restart(rt, sid, prefix, *scripts, reply("checked"))
    results = payloads(rows, "tool/result")
    assert [r["call_id"] for r in results] == [c["call_id"] for c in payloads(prefix, "tool/call")]
    assert [r["status"] for r in results] == settled
    assert await cold.run_turn(sid, None) == "completed"
    continued = payloads(verify(cold, sid), "tool/result")[len(settled):]
    assert continued[0]["content"] == effects
    assert [r["status"] for r in continued] == ["completed"] * (1 + len(missing))
    assert journal.read_text() == "AB"


async def test_worker_death_stops_active_shell(tmp_path):
    rt, sid = fixture(tmp_path)
    # The shell holds the FIFO open while blocked. EOF proves that the supervisor
    # closed the live command, not just that the old worker released its lease.
    fifo = rt.workspace / "running"
    os.mkfifo(fifo)
    command = "exec 3>running; printf A >> journal; printf '!' >&3; sleep 20; printf B >> journal"
    fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        provider = ScriptedProvider(batch(("run_shell", {"command": command})))
        prefix = crash(rt, sid, "active shell", provider, shell_fd=fd)
        assert select.select([fd], [], [], 5)[0] and os.read(fd, 1) == b""
    finally:
        os.close(fd)
    cold, rows = restart(rt, sid, prefix, READ, reply("checked"))
    assert [r["status"] for r in payloads(rows, "tool/result")] == ["unknown"]
    assert await cold.run_turn(sid, None) == "completed"
    assert payloads(verify(cold, sid), "tool/result")[-1]["content"] == "A"


@pytest.mark.parametrize("point", ["approval", "insert:tool/result", "commit:tool/result"])
async def test_external_approval_does_not_survive_restart(tmp_path, point):
    rt, sid = fixture(tmp_path)
    outside = tmp_path / "outside"
    outside.write_text("external fixture")
    read = batch(("read_file", {"path": str(outside)}))
    prefix = crash(rt, sid, point, ScriptedProvider(read, reply("done")))
    cold, rows = restart(rt, sid, prefix, read, reply("denied"))
    first = payloads(rows, "tool/result")[0]
    if point == "commit:tool/result":
        assert first["content"] == "external fixture"
    else:
        assert first["status"] == "unknown" and "external fixture" not in str(rows)
    assert await cold.run_turn(sid, None) == "completed"
    assert payloads(verify(cold, sid), "tool/result")[-1]["status"] == "denied"


@pytest.mark.parametrize("point", [
    "insert:tool/result", "insert:step/end", "insert:turn/end", "commit:turn/end",
    "insert:turn/start", "commit:step/start",
])
async def test_second_crash_during_repair_or_continuation(tmp_path, point):
    rt, sid = fixture(tmp_path)
    first = crash(rt, sid, "insert:tool/result#2", ScriptedProvider(batch(APPEND_A, APPEND_B)))
    second = crash(rt, sid, point, ScriptedProvider(reply("second")), prompt=None)
    assert second[:len(first)] == first
    if point in {"insert:tool/result", "insert:step/end", "insert:turn/end"}:
        assert second == first
    cold, rows = restart(rt, sid, second, reply("checked"))
    assert [r["status"] for r in payloads(rows, "tool/result")] == ["completed", "unknown"]
    assert await cold.run_turn(sid, None) == "completed"
    final = verify(cold, sid)
    starts = payloads(final, "turn/start")
    assert [s.get("resumed_from") for s in starts] == (
        [None, 1, 2] if point == "commit:step/start" else [None, 1])
    assert len(payloads(final, "user/message")) == 1
    assert len(payloads(final, "turn/end")) == len(starts)
    assert (rt.workspace / "journal").read_text() == "AB"


@pytest.mark.parametrize("point, outcome", [
    ("insert:child:agent/spawned", None),
    ("commit:child:agent/started", "failed"),
    ("insert:child:tool/result", "failed"),
    ("commit:child:tool/result", "failed"),
    ("commit:child:turn/end", "completed"),
    ("insert:child:agent/completed", "completed"),
    ("insert:child:agent/message_sent", "completed"),
    ("commit:child:agent/message_sent", "completed"),
    ("insert:agent/message_received", "completed"),
    ("commit:agent/message_received", "completed"),
])
async def test_child_effect_and_notification_delivery(tmp_path, point, outcome):
    rt, sid = fixture(tmp_path)
    provider = TeamProvider(root=[batch(spawn("writer")), WAIT, reply("done")],
                            writer=[batch(APPEND_A), reply("writer finished")])
    prefix = crash(rt, sid, point, provider)
    if point == "commit:agent/message_received":
        assert [e["type"] for e in prefix[-2:]] == ["agent/message_received", "step/start"]
    else:
        assert not payloads(prefix, "agent/message_received")
    cold, _ = restart(rt, sid, prefix, reply("checked"), reply("next"))
    assert await cold.run_turn(sid, None) == "completed"
    assert await cold.run_turn(sid, "follow up") == "completed"
    receipts = payloads(verify(cold, sid), "agent/message_received")
    children = [s["id"] for s in cold.store.list_sessions() if s["id"] != sid]
    journal = rt.workspace / "journal"
    if not outcome:
        assert not children and not receipts and not journal.exists()
        return
    child, = children
    child_rows = verify(cold, child)
    sent, = payloads(child_rows, "agent/message_sent")
    received, = receipts
    assert sent["message_id"] == received["message_id"]
    assert received["kind"] == outcome and not mailbox.pending(cold.store, sid)
    assert received["content"] in str(cold.provider.requests[0]["messages"])
    if outcome == "completed":
        assert received["content"] == "writer finished"
    if point == "commit:child:agent/started":
        assert not journal.exists()
    else:
        assert journal.read_text() == "A"
        status = "unknown" if point == "insert:child:tool/result" else "completed"
        assert [r["status"] for r in payloads(child_rows, "tool/result")] == [status]


@pytest.mark.parametrize("point", [
    "insert:compaction/micro", "commit:compaction/micro",
    "insert:cursor", "insert:receipt",
    "insert:compaction/summary", "commit:compaction/summary",
])
async def test_compaction_recovers_without_skipping_or_observing_history_twice(tmp_path, point, monkeypatch):
    read = ("read_file", {"path": "journal"})
    rt, sid = fixture(tmp_path, root=[batch(read, read), reply("noted")])
    (rt.workspace / "journal").write_text("old " * 1200)
    assert await rt.run_turn(sid, "first task") == "completed"
    history = rt.store.events(sid)
    # Trigger both compaction stages on the next turn. An empty model summary
    # selects the production extractive fallback; the Observer has its own model.
    monkeypatch.setenv("FRIDAY_COMPACT_TOKENS", "1")
    prefix = crash(rt, sid, point, ScriptedProvider(reply("{}")), prompt="new task")
    committed = point == "commit:compaction/summary"
    scripts = [] if committed else [reply("{}")]
    cold, rows = restart(rt, sid, prefix, *scripts, reply("answered"))
    cold.observer_provider = Observer()
    assert rows[:len(history)] == history
    assert len(payloads(rows, "compaction/summary")) == int(committed)
    assert await cold.run_turn(sid, None) == "completed"
    observed = point in {"insert:compaction/summary", "commit:compaction/summary"}
    assert len(cold.observer_provider.requests) == (0 if observed else 1)
    final = verify(cold, sid)
    assert len(payloads(final, "compaction/micro")) == 1
    summary, = payloads(final, "compaction/summary")
    assert summary["through_seq"] == len(history)
    request = cold.provider.requests[-1]["messages"]
    assert "first task" in request[1]["content"] and request[-1]["content"] == "new task"
    assert request[0] == rt.provider.requests["root"][0]["messages"][0]
    with closing(cold.memory._connect()) as db:
        assert db.execute("SELECT count(*) FROM memory_observations").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM memory_observer_receipts").fetchone()[0] == 1
        cursor, = db.execute("SELECT through_seq FROM memory_observer_cursor WHERE sid=?", (sid,))
        assert cursor[0] == next(e["seq"] for e in reversed(history) if e["type"] == "assistant/message")
