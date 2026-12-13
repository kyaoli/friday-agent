from copy import deepcopy
import json
import os

import pytest

from friday_agent.context import SYSTEM_STATIC, compact_record, estimate_tokens, with_turn_context
from friday_agent.engine import Engine
from friday_agent.projections import derive_messages, stats, trajectory
from friday_agent.replay import replay
from friday_agent.spill import SpillStore
from friday_agent.store import Store
from friday_agent.tools import WorkspaceTools
from test_engine import ScriptedProvider, chunk, reply, tool


def user_call(call_id="read"):
    return [chunk({"reasoning_content": "private tool reasoning", "tool_calls": [
        tool(0, call_id=call_id, name="read_file", arguments='{"path":"notes.txt"}'),
    ]}, finish="tool_calls")]


def fixture(tmp_path):
    store = Store(tmp_path / "sessions.sqlite3")
    return store, store.create_session()["id"], WorkspaceTools(tmp_path / "workspace")


async def test_workspace_rules_rebind_across_compaction_and_replay(tmp_path):
    store, sid, first = fixture(tmp_path)
    profile = {"agents-md": "", "observational-memory": "Frozen archive", "observation_sources": []}
    first.write_file("AGENTS.md", "Project A")
    second = WorkspaceTools(tmp_path / "second")
    second.write_file("AGENTS.md", "Project B")
    model = ScriptedProvider(reply("one"), reply("two"), reply("three"), reply("four"))
    with store.exclusive(sid):
        await Engine(store, model, first, initial_profile=lambda: profile).run(sid, "a" * 5000)
        await Engine(store, model, second, compact_tokens=1).run(sid, "second")
        second.write_file("AGENTS.md", "Edited rules")
        await Engine(store, model, second).run(sid, "third")
        await Engine(store, model, WorkspaceTools(tmp_path / "empty")).run(sid, "fourth")
    a, b, again, empty = [r["messages"][0]["content"] for r in model.requests]
    assert "Project A" in a and b == a.replace("Project A", "Project B") == again
    assert empty == SYSTEM_STATIC + "\n<observational-memory>\nFrozen archive\n</observational-memory>"
    events = store.events(sid)
    assert any(event["type"] == "compaction/summary" for event in events)
    assert [r["request"] for r in replay(events)["requests"]] == model.requests


async def test_static_prefix_ephemeral_step_slots_and_history_pruning(tmp_path):
    store, sid, tools = fixture(tmp_path)
    tools.write_file("notes.txt", "observed")
    model = ScriptedProvider(user_call(), [chunk({"content": "final", "reasoning_content": "private final"}, "stop")],
                             reply("next"))
    slots = iter(["slot-one", "slot-two", "slot-three"])

    async def context(events, messages):
        assert "<turn_context>\nslot" not in str(messages)
        return next(slots)

    engine = Engine(store, model, tools, turn_context=context)
    with store.exclusive(sid):
        assert await engine.run(sid, "first") == await engine.run(sid, "second") == "completed"
    first, continuation, following = [r["messages"] for r in model.requests]
    assert b"runtime=Friday Agent; prompt_layout=4" in first[0]["content"].encode()
    assert all(m[0]["content"].encode() == SYSTEM_STATIC.encode() for m in (first, continuation, following))
    assert first[-1]["content"].endswith("slot-one\n</turn_context>")
    assert continuation[1] == {"role": "user", "content": "first"}
    assert continuation[-1]["role"] == "tool" and "slot-two" in continuation[-1]["content"]
    assert continuation[-2]["reasoning_content"] == "private tool reasoning"
    assert following[-1]["content"].endswith("slot-three\n</turn_context>")
    assert "reasoning_content" not in str(following) and "slot-two" not in str(following)
    events = store.events(sid)
    trace = trajectory(events)["turns"]
    assert trace[0]["steps"][0]["assistant"]["data"]["message"]["reasoning_content"] == "private tool reasoning"
    assert trace[0]["steps"][1]["assistant"]["data"]["message"]["reasoning_content"] == "private final"
    assert [step["request"] for turn in trace for step in turn["steps"]] == [first, continuation, following]
    assert "slot-one" not in str(derive_messages(events))
    assert [r["request"] for r in replay(events)["requests"]] == model.requests
    damaged = deepcopy(events)
    next(e for e in damaged if e["type"] == "step/start")["data"]["turn_context"] = "edited"
    with pytest.raises(ValueError, match="recorded request history"):
        replay(damaged)


@pytest.mark.parametrize("length", [10000, 16384, 16385])
async def test_default_spill_boundary(tmp_path, length):
    store, sid, tools = fixture(tmp_path)
    text = "文" * length
    tools.write_file("notes.txt", text)
    model = ScriptedProvider(user_call(), reply("done"))
    with store.exclusive(sid):
        assert await Engine(store, model, tools).run(sid, "inspect") == "completed"
    events = store.events(sid)
    assert stats(events).get("spills", 0) == int(length > 16384)
    result = model.requests[1]["messages"][-1]["content"]
    if length <= 16384:
        assert result == text
    else:
        assert json.loads(result)["chars"] == length


async def test_spill_unicode_scope_and_offline_playback_after_file_removal(tmp_path):
    store, sid, tools = fixture(tmp_path)
    content = ("样🙂\r\n" * 6000) + "sensitive-tail"
    tools.write_file("notes.txt", content)
    model = ScriptedProvider(user_call(), reply("noted"))
    with store.exclusive(sid):
        assert await Engine(store, model, tools, spill_chars=240).run(sid, "read") == "completed"
    events = store.events(sid)
    result = next(e["data"] for e in events if e["type"] == "tool/result")
    meta, preview = result["spill"], json.loads(result["content"])
    assert meta["handle"] == preview["read_spill"] and meta["chars"] == len(content)
    assert content.startswith(preview["preview"]) and len(result["content"]) < 240
    assert "sensitive-tail" not in str(events) and stats(events)["spills"] == 1
    artifact = SpillStore(tmp_path, sid)
    assert artifact.read(meta["handle"]) == content[:4096]
    assert artifact.read(meta["handle"], 1, 8192) == content[1:8193]
    with pytest.raises(ValueError):
        artifact.read(meta["handle"], 0, 8193)
    assert artifact.read(meta["handle"], 5000, 19) == content[5000:5019]
    assert artifact.read(meta["handle"], 999999, 1) == ""
    with pytest.raises(ValueError, match="unavailable"):
        SpillStore(tmp_path, store.create_session()["id"]).read(meta["handle"])
    (artifact.root / meta["handle"]).unlink()
    assert [r["request"] for r in replay(events)["requests"]] == model.requests
    result["spill"]["chars"] += 1
    with pytest.raises(ValueError, match="spill reference"):
        replay(events)


def test_spill_bounds_symlinks_and_child_scope(tmp_path):
    parent = SpillStore(tmp_path, "1" * 32)
    child = SpillStore(tmp_path, "sub_" + "2" * 32)
    preview, meta = child.put("\x01" * 500, 100)
    assert len(json.dumps(json.loads(preview)["preview"])) - 2 <= 50
    handle = meta["handle"]
    for offset, limit in [(-1, 2), (True, 2), (1, 8193), (1, 0)]:
        with pytest.raises(ValueError):
            child.read(handle, offset, limit)
    with pytest.raises(ValueError):
        parent.read("../" + handle)
    with pytest.raises(ValueError, match="unavailable"):
        parent.read(handle)
    assert not parent.root.exists()
    path = child.root / handle
    os.link(path, tmp_path / "hard")
    with pytest.raises(ValueError, match="Invalid"):
        child.read(handle)
    path.unlink()
    path.symlink_to(tmp_path / "hard")
    with pytest.raises(ValueError, match="unavailable"):
        child.read(handle)
    path.unlink()
    child.root.rmdir()
    child.root.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="unavailable"):
        child.read(handle)


async def test_consecutive_manual_and_auto_compaction_replay_and_replacement(tmp_path):
    store, sid, tools = fixture(tmp_path)
    tools.write_file("notes.txt", "known evidence")
    history = "Keep notes.txt intact.\nTODO verify receipt.\n" + "detail " * 900
    model = ScriptedProvider(user_call(), reply("The note was verified."), reply("more " * 900), reply("done"))
    engine = Engine(store, model, tools)
    with store.exclusive(sid):
        await engine.run(sid, history)
        assert compact_record(store.events(sid)) is None
        await engine.run(sid, "second task")
        events = store.events(sid)
        record = compact_record(events)
        store.append_many(sid, [record])
        assert compact_record(store.events(sid)) is None
        engine.compact_tokens = 300
        await engine.run(sid, "third task")
    after = store.events(sid)
    trace = trajectory(after)
    manual, auto = [e["data"] for e in trace["compactions"]]
    assert manual["trigger"] == "manual" and auto["trigger"] == "threshold"
    assert auto["from_seq"] == manual["through_seq"] + 1
    assert all(after[d["through_seq"] - 1]["type"] == "turn/end" for d in (manual, auto))
    summary = auto["summary"]
    assert all(summary.values())
    assert "TODO verify receipt" in str(summary["open_items"]) and "notes.txt" in str(summary["anchors"])
    assert "Keep notes.txt intact" in str(summary["constraints"]) and "known evidence" in str(summary["key_facts"])
    assert history not in str(model.requests[-1]["messages"])
    assert model.requests[-1]["messages"][0]["content"] == SYSTEM_STATIC
    assert model.requests[-1]["messages"][-1]["content"] == "third task"
    assert estimate_tokens(model.requests[-1]["messages"]) < auto["estimated_tokens"]
    assert stats(after)["steps"] == 4 and stats(after)["compactions"] == 2 and len(trace["turns"]) == 3
    assert [r["request"] for r in replay(after)["requests"]] == model.requests
    assert replay(after, prompt="edit third")["requests"][-1]["request"]["messages"][-1]["content"] == "edit third"
    original = iter([e["data"]["message"] for e in after if e["type"] == "assistant/message"])
    def respond(request):
        msg = next(original)
        return {**msg, "content": "different verified fact"} if msg.get("content") == "The note was verified." else msg
    replayed = replay(after, respond=respond)
    assert "different verified fact" in replayed["requests"][-1]["request"]["messages"][1]["content"]
    for checkpoint in trace["compactions"]:
        for field in ("through_seq", "summary", "from_seq", "version"):
            corrupted = deepcopy(after)
            corrupted[checkpoint["seq"] - 1]["data"][field] = {} if field == "summary" else -1
            with pytest.raises(ValueError, match="compaction"):
                replay(corrupted)


def test_legacy_step_requests_retain_original_reasoning():
    rows = [
        ("turn/start", {"turn": 1}), ("user/message", {"turn": 1, "content": "first"}),
        ("step/start", {"turn": 1, "step": 1}), ("assistant/message", {
            "turn": 1, "step": 1, "message": {"role": "assistant", "reasoning_content": "old final", "content": "ok"}}),
        ("step/end", {"turn": 1, "step": 1, "status": "completed"}),
        ("turn/end", {"turn": 1, "status": "completed"}),
        ("turn/start", {"turn": 2}), ("user/message", {"turn": 2, "content": "second"}),
    ]
    events = [{"type": k, "data": d, "seq": i, "ts": "2026-01-01T00:00:00Z"} for i, (k, d) in enumerate(rows, 1)]
    original = derive_messages(events, legacy=True)
    events.append({"type": "step/start", "seq": 9, "ts": events[0]["ts"],
                   "data": {"step": 1, "turn": 2, "request": {"messages": original}}})
    original_report = replay(events)
    assert "old final" in str(original_report["requests"][-1]["request"])
    assert original_report["messages"] == original
    assert "old final" not in str(derive_messages(events))
    with pytest.raises(ValueError, match="turn_context"):
        with_turn_context([], "a" * 5501)


async def test_mixed_upgrade_keeps_original_static_bytes_and_enforces_layout_version(tmp_path):
    store, sid, tools = fixture(tmp_path)
    static = "Old system metadata  \n\nprecise bytes.\n"
    with store.exclusive(sid):
        store.append_many(sid, [
            ("turn/start", {"turn": 1}), ("system/message", {"turn": 1, "content": static}),
            ("user/message", {"turn": 1, "content": "old"}), ("step/start", {"turn": 1, "step": 1}),
            ("assistant/message", {"turn": 1, "step": 1, "message": {
                "role": "assistant", "content": "old answer", "reasoning_content": "retained only in ledger"}}),
            ("step/end", {"turn": 1, "step": 1, "status": "completed"}),
            ("turn/end", {"turn": 1, "status": "completed"}),
        ])
        provider = ScriptedProvider(reply("new answer"), reply("another answer"))
        engine = Engine(store, provider, tools)
        for prompt in ("new", "another"):
            assert await engine.run(sid, prompt) == "completed"
    for req in provider.requests:
        assert req["messages"][0]["content"].encode() == static.encode()
        assert "retained only in ledger" not in str(req)
    events = store.events(sid)
    assert [r["request"] for r in replay(events)["requests"]][-2:] == provider.requests
    del next(e for e in reversed(events) if e["type"] == "step/start")["data"]["context_version"]
    with pytest.raises(ValueError, match="Replay mismatch|missing request context version"):
        replay(events)


async def test_runtime_reads_real_spill_slice_once_below_spill_threshold(tmp_path, monkeypatch):
    from friday_agent.runtime import Runtime

    monkeypatch.delenv("FRIDAY_MCP_CONFIG", raising=False)
    content = "甲🙂" * 3000

    class Reader:
        model = "offline"

        def __init__(self):
            self.requests = []

        async def stream(self, request):
            index = len(self.requests)
            self.requests.append(request)
            if index == 0:
                chunks = user_call()
            elif index == 1:
                preview = json.loads(request["messages"][-1]["content"])
                args = json.dumps({"handle": preview["read_spill"], "offset": 301, "limit": 512})
                chunks = [chunk({"tool_calls": [tool(0, call_id="slice", name="read_spill", arguments=args)]},
                                "tool_calls")]
            else:
                assert request["messages"][-1]["content"] == content[301:813]
                chunks = reply("verified")
            for item in chunks:
                yield item

        async def close(self):
            pass

    provider = Reader()
    runtime = Runtime(tmp_path, provider=provider)
    runtime.spill_chars = 80
    sid = runtime.store.create_session()["id"]
    WorkspaceTools(runtime.workspace).write_file("notes.txt", content)
    try:
        with runtime.claim(sid, "read") as engine:
            assert await engine.run(sid, "read") == "completed"
        events = runtime.store.events(sid)
        assert stats(events)["spills"] == 1
        assert replay(events)["tool_results_replayed"] == 2
        assert [r["request"] for r in replay(events)["requests"]] == provider.requests
    finally:
        await runtime.close()
