import multiprocessing
import os
import signal
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from friday_agent.projections import can_resume, derive_messages, trajectory
from friday_agent.store import BusyError, Store


def scopes():
    return {"turn": 1}, {"turn": 1, "step": 1}


def user_turn():
    turn, step = scopes()
    return [
        ("turn/start", turn),
        ("user/message", {**turn, "content": "Save my note."}),
        ("step/start", step),
    ]


def tool_round():
    _, step = scopes()
    calls = [
        {"id": key, "type": "function", "function": {"name": "write_file", "arguments": args}}
        for key, args in [("a", '{ "path":"first" }'), ("b", '{"path":"second"}')]
    ]
    return [
        ("assistant/message", {**step, "message": {"role": "assistant", "content": None, "tool_calls": calls}}),
        *(("tool/call", {**step, "call_id": c["id"], **c["function"]}) for c in calls),
    ]


def test_atomic_append_contiguous_per_session_and_immutable(tmp_path):
    store = Store(tmp_path / "state.db")
    a, b = [store.create_session()["id"] for _ in range(2)]
    assert {s["id"] for s in store.list_sessions()} == {a, b}
    with pytest.raises(ValueError):
        store.append_many(a, [("turn/start", {"turn": 1}), ("unknown", {})])
    assert store.events(a) == []
    with pytest.raises(ValueError):
        store.append_many(a, [("turn/start", {"turn": float("nan")})])
    assert [e["seq"] for e in store.append_many(a, user_turn())] == [1, 2, 3]
    assert store.append_many(b, [("system/message", {"content": "Hi"})])[0]["seq"] == 1
    with sqlite3.connect(store.path) as conn:
        for sql in [
            "UPDATE events SET type='turn/end' WHERE session_id=?",
            "DELETE FROM events WHERE session_id=?",
            "INSERT INTO events VALUES (?, 5, 'turn/end', '', '{}')",
        ]:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql, (a,))


def test_concurrent_batches_are_never_interleaved(tmp_path):
    store = Store(tmp_path / "state.db")
    sid = store.create_session()["id"]

    def write_pair(index):
        event = ("system/message", {"content": str(index)})
        return store.append_many(sid, [event, event])

    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(write_pair, range(24)))
    assert all(b["seq"] == a["seq"] + 1 for a, b in pairs)
    assert [e["seq"] for e in store.events(sid)] == list(range(1, 49))


def test_concurrent_first_start(tmp_path):
    barrier = Barrier(8)
    path = tmp_path / "new.db"

    def start(_):
        barrier.wait(timeout=10)
        return Store(path).create_session()["id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = set(pool.map(start, range(8)))
    assert ids == {s["id"] for s in Store(path).list_sessions()}


def _abandon(path, sid, phase, ready):
    store = Store(path)
    with store.exclusive(sid):
        store.append_many(sid, user_turn())
        if phase == "tool":
            store.append_many(sid, tool_round())
            _, step = scopes()
            store.append_many(sid, [("tool/result", {**step, "call_id": "a", "content": "ok",
                                                       "status": "completed", "tool_ms": 12})])
        ready.send(True)
        signal.pause()


@pytest.mark.parametrize("phase", ["model", "tool"])
def test_sigkill_releases_lease_and_cold_read_repairs_once(tmp_path, phase):
    store = Store(tmp_path / "state.db")
    sid = store.create_session()["id"]
    ctx = multiprocessing.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_abandon, args=(store.path, sid, phase, send))
    worker.start()
    try:
        assert receive.poll(10) and receive.recv()
        live = store.snapshot(sid)
        assert not any(e["type"] == "turn/end" for e in live)
        with pytest.raises(BusyError), store.exclusive(sid):
            pytest.fail("The live worker still owns this session.")
        os.kill(worker.pid, signal.SIGKILL)
        worker.join(timeout=10)
        assert worker.exitcode == -signal.SIGKILL
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join()
        receive.close()
        send.close()
    reloaded = Store(store.path)
    repaired = reloaded.snapshot(sid)
    assert live == repaired[:len(live)]
    assert repaired == reloaded.snapshot(sid)
    assert [e["seq"] for e in repaired] == list(range(1, len(repaired) + 1))
    assert can_resume(repaired)
    turn = trajectory(repaired)["turns"][0]
    assert turn["status"] == "interrupted" and turn["duration_ms"] is None
    assert turn["steps"][0]["duration_ms"] is None
    added = repaired[len(live):]
    expected = "tool/result" if phase == "tool" else "assistant/attempt"
    assert [e["type"] for e in added] == [expected, "step/end", "turn/end"]
    assert all(e["data"]["synthetic"] for e in added)
    if phase == "tool":
        assert [m["tool_call_id"] for m in derive_messages(repaired) if m["role"] == "tool"] == ["a", "b"]
        assert added[0]["data"]["tool_ms"] is None
        assert "unknown" in added[0]["data"]["content"]
    else:
        assert [m["role"] for m in derive_messages(repaired)] == ["user"]


@pytest.mark.parametrize("prefix_length", range(1, 10))
def test_recovery_preserves_every_prefix_and_handles_missing_call_records(tmp_path, prefix_length):
    store = Store(tmp_path / "s.db")
    sid = store.create_session()["id"]
    _, step = scopes()
    rows = user_turn() + tool_round() + [
        ("tool/result", {**step, "call_id": "a", "status": "completed", "tool_ms": 0, "content": "ok"}),
        ("tool/result", {**step, "call_id": "b", "status": "completed", "tool_ms": 0, "content": "ok"}),
        ("step/end", {**step, "status": "completed"}),
    ]
    prefix = store.append_many(sid, rows[:prefix_length])
    result = store.snapshot(sid)
    assert result[:prefix_length] == prefix
    assert result == store.snapshot(sid)
    assert result[-1]["type"] == "turn/end"
    assert can_resume(result) == (prefix_length > 1)
    if prefix_length >= 4:
        assert [m["tool_call_id"] for m in derive_messages(result) if m["role"] == "tool"] == ["a", "b"]


def test_final_committed_answer_closes_without_reinvocation(tmp_path):
    store = Store(tmp_path / "s.db")
    sid = store.create_session()["id"]
    _, step = scopes()
    store.append_many(sid, user_turn() + [("assistant/message", {
        **step, "message": {"role": "assistant", "content": "Done"},
    })])
    events = store.snapshot(sid)
    assert events[-1]["data"]["status"] == events[-2]["data"]["status"] == "completed"
    assert not can_resume(events)
    assert [m["content"] for m in derive_messages(events)] == ["Save my note.", "Done"]


def test_unknown_sessions_and_closed_turn_are_untouched(tmp_path):
    store = Store(tmp_path / "s.db")
    with pytest.raises(KeyError):
        store.snapshot("../outside")
    sid = store.create_session()["id"]
    assert store.snapshot(sid) == []
    store.append_many(sid, [("turn/start", {"turn": 1}), ("turn/end", {"turn": 1, "status": "failed"})])
    assert store.snapshot(sid) == store.events(sid)
    assert not can_resume(store.events(sid))
