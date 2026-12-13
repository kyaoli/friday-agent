from copy import deepcopy
import json
import sqlite3

import pytest

from friday_agent.projections import derive_messages
from friday_agent.replay import read_session_events, replay
from friday_agent.store import Store
from friday_agent.tools import WorkspaceTools


@pytest.fixture
def recording(tmp_path):
    """M1-shaped two-step write, followed by a second user turn."""
    db = Store(tmp_path / "sessions.sqlite3")
    sid = db.create_session()["id"]
    db.append_many(sid, [("turn/start", {"turn": 1}), ("system/message", {"turn": 1, "content": "test"}),
                         ("user/message", {"turn": 1, "content": "first task"})])
    fn = {"name": "write_file", "arguments": '{"path":"receipt","content":"written"}'}
    assistant = {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function",
                                                                      "function": fn}]}

    def start(turn, step):
        request = {"model": "recorded", "messages": derive_messages(db.events(sid)), "tools": [], "stream": True}
        db.append_many(sid, [("step/start", {"turn": turn, "step": step, "request": request})])

    scope = {"turn": 1, "step": 1}
    start(1, 1)
    db.append_many(sid, [
        ("assistant/message", {**scope, "message": assistant}),
        ("tool/call", {**scope, "call_id": "a", **fn}),
        ("tool/result", {**scope, "call_id": "a", "content": "recorded receipt", "status": "completed"}),
        ("step/end", {**scope, "status": "completed"}),
    ])
    for turn, step in [(1, 2), (2, 1)]:
        if turn == 2:
            db.append_many(sid, [("turn/start", {"turn": turn}), ("user/message", {"turn": turn, "content": "latest"})])
        start(turn, step)
        scope = {"turn": turn, "step": step}
        db.append_many(sid, [
            ("assistant/message", {**scope, "message": {"role": "assistant", "content": "finished"}}),
            ("step/end", {**scope, "status": "completed"}), ("turn/end", {"turn": turn, "status": "completed"}),
        ])
    return db, sid


def test_replay_is_repeatable_without_provider_or_tools(recording, monkeypatch):
    db, sid = recording

    def forbidden(*args, **kwargs):
        pytest.fail("Replay invoked the tool executor")

    monkeypatch.setattr(WorkspaceTools, "execute", forbidden)
    events = read_session_events(db.path, sid)
    before = deepcopy(events)
    report = replay(events)
    assert report == replay(events)
    assert report["recorded_requests_checked"] == 3 and report["tool_results_replayed"] == 1
    assert report["requests"][1]["request"]["messages"][-1] == {
        "role": "tool", "tool_call_id": "a", "content": "recorded receipt",
    }
    assert events == before == db.events(sid)
    assert not (db.path.parent / "workspaces").exists()
    variant = replay(events, prompt="replacement", model="other")
    assert report["projection_sha256"] == variant["projection_sha256"]
    for index, entry in enumerate(variant["requests"]):
        assert entry["request"]["model"] == "other"
        assert entry["request"]["messages"][1]["content"] == "first task"
        assert ("replacement" in str(entry["request"]["messages"])) == (index == 2)
    assert replay(events) == report


def test_substitute_response_consumes_recorded_result(recording):
    db, sid = recording
    events = db.events(sid)
    original = next(e["data"]["message"] for e in events if e["type"] == "assistant/message")

    def scripted(request):
        tail = request["messages"][-1]
        if tail["content"] == "first task":
            call = deepcopy(original)
            call["tool_calls"][0]["id"] = "new-id"
            return call
        if tail["role"] == "tool":
            assert tail["tool_call_id"] == "new-id" and tail["content"] == "recorded receipt"
        return {"role": "assistant", "content": f"alternate: {tail['content']}"}

    result = replay(events, respond=scripted)
    assert result["messages"][4]["content"] == "alternate: recorded receipt"
    assert result["messages"][-1]["content"] == "alternate: latest"
    with pytest.raises(ValueError, match="different tool path"):
        replay(events, respond=lambda req: {"role": "assistant", "content": "skip write"})


def test_check_request_and_tool_pair_mismatches(recording):
    db, sid = recording
    events = db.events(sid)
    step = next(e for e in reversed(events) if e["type"] == "step/start")
    step["data"]["request"]["messages"].pop()
    with pytest.raises(ValueError, match="recorded request history"):
        replay(events)
    events = db.events(sid)
    call = next(e for e in events if e["type"] == "tool/call")
    call["data"]["arguments"] = "{}"
    with pytest.raises(ValueError, match="differs from assistant"):
        replay(events)


def test_read_only_wal_prefix_pending_request(recording):
    db, sid = recording
    scope = {"turn": 3, "step": 1}
    fn = {"name": "run_shell", "arguments": '{"command":"pwd"}'}
    call = {**scope, "call_id": "b", **fn, "risk": "approval"}
    message = {"role": "assistant", "tool_calls": [{"id": "b", "type": "function", "function": fn}]}
    # Keep a connection open so the newest committed events remain in the WAL.
    with sqlite3.connect(db.path) as holder:
        holder.execute("BEGIN")
        holder.execute("SELECT COUNT(*) FROM events")
        db.append_many(sid, [
            ("turn/start", {"turn": 3}), ("user/message", {"turn": 3, "content": "run pwd"}),
            ("step/start", scope), ("assistant/message", {**scope, "message": message}),
            ("tool/call", call),
        ])
        # Import a row from the retired approval ledger format.
        seq = len(db.events(sid)) + 1
        with sqlite3.connect(db.path) as writer:
            writer.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                           (sid, seq, "approval/request", "2026-01-01T00:00:00Z", json.dumps(call)))
        events = read_session_events(db.path, sid)
        assert events[-1]["type"] == "approval/request"
        assert replay(events)["tool_results_replayed"] == 1
        assert db.events(sid) == events
        events.append({**events[-1], "seq": seq + 1, "type": "approval/decision",
                       "data": {**scope, "call_id": "b", "request_seq": 1, "decision": "approved"}})
        with pytest.raises(ValueError, match="pending request"):
            replay(events)


async def test_cli_replay_uses_readonly_entrypoint(recording, monkeypatch, capsys):
    from friday_agent import cli

    db, sid = recording
    def forbidden(*args, **kwargs):
        pytest.fail("CLI initialized the live runtime during replay")

    monkeypatch.setattr(cli, "Runtime", forbidden)
    monkeypatch.setattr(WorkspaceTools, "execute", forbidden)
    monkeypatch.delenv("FRIDAY_API_KEY", raising=False)
    args = cli.parser().parse_args(["--data-dir", str(db.path.parent), "replay", sid, "--check"])
    assert await cli.dispatch(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] and result["tool_results_replayed"] == 1


def test_order_and_atomic_declaration_batch(tmp_path):
    store = Store(tmp_path / "m1.db")
    sid = store.create_session()["id"]
    scope = {"turn": 1, "step": 1}
    fn = {"name": "list_dir", "arguments": "{}"}
    calls = [{"id": cid, "type": "function", "function": fn} for cid in ("a", "b")]
    prefix = store.append_many(sid, [
        ("turn/start", {"turn": 1}), ("user/message", {"turn": 1, "content": "Read"}),
        ("step/start", scope),
        ("assistant/message", {**scope, "message": {"role": "assistant", "tool_calls": calls}}),
        ("tool/call", {**scope, "call_id": "a", **fn}),
    ])
    for partial in (prefix[:-1], prefix):
        with pytest.raises(ValueError, match="incomplete tool declaration batch"):
            replay(partial)
    repaired = store.snapshot(sid)
    assert replay(repaired)["tool_results_replayed"] == 2
    assert replay(repaired[:6])["tool_results_replayed"] == 0  # complete declarations, results pending
    assert replay(repaired[:7])["tool_results_replayed"] == 1
    for kind, error in [("tool/call", "declaration order"), ("tool/result", "result order")]:
        corrupted = deepcopy(repaired)
        first, second = [e for e in corrupted if e["type"] == kind]
        first["data"], second["data"] = second["data"], first["data"]
        with pytest.raises(ValueError, match=error):
            replay(corrupted)


@pytest.mark.parametrize(("kind", "field"), [
    ("step/start", "turn"), ("tool/result", "turn"), ("tool/call", "step"),
    ("assistant/message", "step"), ("step/end", "step"),
])
def test_missing_scope_is_rejected(recording, kind, field):
    db, sid = recording
    events = db.events(sid)
    del next(e for e in events if e["type"] == kind)["data"][field]
    with pytest.raises(ValueError, match="active turn|active step"):
        replay(events)
