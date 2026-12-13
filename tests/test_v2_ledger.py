import asyncio
from contextlib import closing
from copy import deepcopy
from datetime import UTC, date, datetime

import pytest

from friday_agent.context import standing_rules, static_prefix
from friday_agent.delegation import child_session_id
from friday_agent.engine import Engine
from friday_agent.projections import can_resume, derive_messages
from friday_agent.provider import StreamFailure
from friday_agent.replay import read_session_events, replay
from friday_agent.store import Store
from test_engine import ScriptedProvider, chunk, payloads, reply, tool


def calls(*functions):
    return [chunk({"tool_calls": [
        tool(i, call_id=call_id, name=name, arguments=args) for i, (call_id, name, args) in enumerate(functions)
    ]}, "tool_calls")]


class FakeTools:
    schemas = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
               for name in ("read_file", "write_file", "session_search", "read_session")]

    def __init__(self):
        self.executed = []

    def risk(self, name):
        return {"write_file": "workspace_write", "spawn_subagent": "delegation"}.get(name, "read_only")

    async def execute(self, name, arguments):
        self.executed.append((name, arguments))
        return "completed", "[]" if name in {"session_search", "read_session"} else "observed"


@pytest.fixture
def session(tmp_path):
    store = Store(tmp_path / "sessions.sqlite3")
    return store, store.create_session()["id"]


async def test_atomic_boundaries_and_policy_denial_are_replayable(session):
    store, sid = session
    toolkit = FakeTools()
    model = ScriptedProvider(calls(("a", "write_file", '{ "path": "a" }'), ("b", "read_file", "{}")), reply("ready"))

    class Policy:
        async def authorize(self, name, arguments, risk):
            if name == "write_file":
                events = store.events(sid)
                assert [e["type"] for e in events[-3:]] == ["assistant/message", "tool/call", "tool/call"]
                assert arguments == '{ "path": "a" }' and risk == "workspace_write"
                return False, "Write declined."
            return True, ""

    observed = []

    async def emit(item):
        if item["type"] != "event":
            return
        event = item["event"]
        events = store.events(sid)
        if event["type"] == "turn/start":
            observed.append([row["type"] for row in events])
        if event["type"] == "assistant/message" and not event["data"]["message"].get("tool_calls"):
            observed.append([row["type"] for row in events[-3:]])
        if event["type"] == "user/message":
            event["data"]["content"] = "observer mutation"

    with store.exclusive(sid):
        assert await Engine(store, model, toolkit, policy=Policy()).run(sid, "execute", emit) == "completed"
    assert observed == [["turn/start", "system/message", "user/message"],
                        ["assistant/message", "step/end", "turn/end"]]
    assert toolkit.executed == [("read_file", "{}")]
    assert "observer mutation" not in str(model.requests)
    events = read_session_events(store.path, sid)
    denied, completed = payloads(events, "tool/result")
    assert (denied["status"], denied["content"], denied["tool_ms"]) == ("denied", "Write declined.", 0)
    assert completed["status"] == "completed"
    assert [r["request"] for r in replay(events)["requests"]] == model.requests
    with pytest.raises(ValueError, match="opening batch"):
        replay(events[:1])


async def test_standing_rules_are_frozen_and_custom_prefix_is_preserved(session, tmp_path):
    store, sid = session
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "AGENTS.md").write_text("Apply user rules.")
    (workspace / "AGENTS.md").write_text("Apply workspace rules.")
    rules = standing_rules(tmp_path, workspace)
    prefix = static_prefix(base=rules)
    assert prefix.index("Apply user rules.") < prefix.index("Apply workspace rules.")
    model = ScriptedProvider(reply("one"), reply("two"))
    toolkit = FakeTools()
    toolkit.root = workspace
    with store.exclusive(sid):
        assert await Engine(store, model, toolkit).run(sid, "first") == "completed"
        (workspace / "AGENTS.md").write_text("New workspace rules.")
        assert await Engine(store, model, toolkit, system_prompt="Another base").run(sid, "second") == "completed"
    assert {request["messages"][0]["content"] for request in model.requests} == {prefix}


async def test_micro_compaction_precedes_summary_and_hook(session):
    store, sid = session

    class LargeResult(FakeTools):
        async def execute(self, name, arguments):
            return "completed", "z" * 5000 if arguments == '{"large":true}' else "small"

    model = ScriptedProvider(calls(("big", "read_file", '{"large":true}'), ("small", "read_file", "{}")),
                             reply("verified"), reply("next"))
    actions = []

    async def before_compact(events, through_seq):
        assert events[-1]["type"] == "compaction/micro"
        assert events[through_seq - 1]["type"] == "turn/end"
        actions.append("hook")
        return {"saved": True}

    async def summarize(prompt, evidence):
        assert actions == ["hook"]
        actions.append("summary")
        return {"goals": ["Read evidence"], "constraints": [], "verified_facts": [],
                "ruled_out": [], "open_items": [], "anchors": [f"[seq {evidence['events'][0]['seq']}] input"]}

    engine = Engine(store, model, LargeResult(), before_compact=before_compact, structured=summarize)
    with store.exclusive(sid):
        assert await engine.run(sid, "Earlier task " * 500) == "completed"
        engine.compact_tokens = 900
        assert await engine.run(sid, "current") == "completed"
    events = store.events(sid)
    (summary,) = payloads(events, "compaction/summary")
    assert actions == ["hook", "summary"]
    assert summary["source"] == "llm" and summary["rescue"] == {"saved": True}
    assert "Earlier task " * 500 not in str(model.requests[-1])
    assert replay(events)["recorded_requests_checked"] == 3


async def test_overflow_retries_once_with_a_smaller_request(session):
    store, sid = session
    model = ScriptedProvider(reply("old result"), [StreamFailure("context_length_exceeded", "overflow")], reply("new"))
    engine = Engine(store, model, FakeTools())
    with store.exclusive(sid):
        assert await engine.run(sid, "old detail " * 500) == "completed"
        assert await engine.run(sid, "keep current") == "completed"
    events = store.events(sid)
    assert payloads(events, "compaction/summary")[0]["trigger"] == "reactive"
    assert len(str(model.requests[2])) < len(str(model.requests[1]))
    assert model.requests[2]["messages"][-1]["content"] == "keep current"
    assert replay(events)["recorded_requests_checked"] == 3


async def test_repeated_tool_hint_uses_arguments_and_stays_out_of_history(session):
    store, sid = session
    names = (("a", '{"x":1,"y":0}'), ("b", '{"y":0,"x":1}'), ("c", '{ "x":1, "y":0 }'))
    model = ScriptedProvider(*(calls((cid, "read_file", args)) for cid, args in names), reply("done"))
    with store.exclusive(sid):
        assert await Engine(store, model, FakeTools()).run(sid, "read") == "completed"
    events = store.events(sid)
    hint = "same tool call was declared three times"
    assert all(hint not in str(request) for request in model.requests[:3])
    assert hint in str(model.requests[3]) and hint not in str(derive_messages(events))
    assert replay(events)["recorded_requests_checked"] == 4


async def test_child_batch_overlaps_and_commits_in_declaration_order(session):
    store, sid = session
    first_started, second_finished = asyncio.Event(), asyncio.Event()

    class Children(FakeTools):
        def declaration_metadata(self, name, *, sid, turn, step, call_id):
            return {"child_session_id": child_session_id(sid, turn, step, call_id)}

        async def execute_call(self, name, args, *, call, turn, step):
            if call["call_id"] == "a":
                first_started.set()
                await second_finished.wait()
            else:
                await first_started.wait()
                second_finished.set()
            return "completed", call["call_id"]

    model = ScriptedProvider(calls(("a", "spawn_subagent", "{}"), ("b", "spawn_subagent", "{}")), reply("done"))
    with store.exclusive(sid):
        assert await Engine(store, model, Children(), tool_timeout=1).run(sid, "delegate") == "completed"
    events = store.events(sid)
    a, b = payloads(events, "tool/result")
    assert [a["content"], b["content"]] == ["a", "b"]
    assert a["started_at"] <= b["ended_at"] <= a["ended_at"]
    assert replay(events)["tool_results_replayed"] == 2


@pytest.mark.parametrize("limit", ["model", "tool", "turn"])
async def test_deadlines_settle_and_keep_replayable_history(session, limit):
    store, sid = session
    waiting = asyncio.Event()

    class Stalled(FakeTools):
        async def execute(self, name, arguments):
            await waiting.wait()

    model = ScriptedProvider([waiting]) if limit == "model" else ScriptedProvider(
        calls(("a", "read_file", "{}")), reply("handled"))
    with store.exclusive(sid):
        # The turn deadline includes ledger writes. Allow the stalled tool to start
        # before the final-answer cutoff so we exercise an unknown execution outcome.
        timeout = 0.5 if limit == "turn" else 0.02
        status = await Engine(store, model, Stalled(), max_attempts=1,
                              **{f"{limit}_timeout": timeout}).run(sid, "read")
    events = store.snapshot(sid)
    if limit == "model":
        assert status == "failed" and payloads(events, "assistant/attempt")[0]["error"]["kind"] == "timeout"
    else:
        (result,) = payloads(events, "tool/result")
        assert result["status"] == "timeout" and "outcome is unknown" in result["content"]
        assert status == ("timeout" if limit == "turn" else "completed")
    assert can_resume(events) == (limit != "tool")
    assert replay(events)["verified"]


async def test_memory_qa_uses_one_rescue_and_reserves_a_final_answer(session):
    store, sid = session
    model = ScriptedProvider(reply("UNKNOWN"), calls(("a", "session_search", '{"query":"evidence"}')), reply("UNKNOWN"))
    toolkit = FakeTools()
    with store.exclusive(sid):
        assert await Engine(store, model, toolkit, memory_qa=1).run(sid, "What happened?") == "completed"
    events = store.events(sid)
    assert toolkit.executed == [("session_search", '{"query":"evidence"}')]
    assert [r["source"] for r in payloads(events, "user/message") if r.get("reason")] == ["host"]
    assert model.requests[1]["tool_choice"]["function"]["name"] == "session_search"
    assert "tools" not in model.requests[-1]
    assert replay(events)["recorded_requests_checked"] == 3
    altered = deepcopy(events)
    next(e["data"] for e in altered if e["type"] == "step/start")["turn_context"] = "edited"
    with pytest.raises(ValueError, match="recorded request history"):
        replay(altered)


async def test_frozen_memory_source_ids_and_bytes_are_recorded_for_replay(session):
    store, sid = session
    source = store.create_session()["id"]
    profile = {"agents-md": "", "observational-memory": "Archive line", "observation_sources": [source]}
    model = ScriptedProvider(reply("one"), reply("two"))
    engine = Engine(store, model, FakeTools(), initial_profile=lambda: profile)
    with store.exclusive(sid):
        assert await engine.run(sid, "first") == "completed"
        profile["observational-memory"] = "Updated archive line"
        assert await engine.run(sid, "second") == "completed"
    first, last = [r["messages"][0]["content"] for r in model.requests]
    assert first == last and "Archive line" in first and "Updated archive line" not in first
    events = store.events(sid)
    assert payloads(events, "system/message")[0]["observation_sources"] == [source]
    assert [r["request"] for r in replay(events)["requests"]] == model.requests

    historical = deepcopy(events)
    first_step, second_step = payloads(historical, "step/start")
    first_step["context_version"] = second_step["context_version"] = 4
    second_step["observational_memory_withdrawn"] = True
    second_step["request"]["messages"][0]["content"] = first.split("\n<observational-memory>")[0]
    assert replay(historical)["requests"][-1]["request"] == second_step["request"]

    second_step["context_version"] = 999
    with pytest.raises(ValueError, match="Unknown request context version"):
        replay(historical)


def test_opening_old_database_retires_host_triggers_and_keeps_the_ledger(session):
    store, sid = session
    before = store.append_many(sid, [
        ("turn/start", {"turn": 1}),
        ("user/message", {"turn": 1, "content": "Already saved."}),
        ("turn/end", {"turn": 1, "status": "completed"}),
    ])
    old = ("steering_turn_end", "cron_turn_open", "cron_turn_wait", "cron_turn_decided", "cron_turn_close",
           "inbox_turn_binding", "queue_procedure", "memory_turn_open")
    with closing(store._connect()) as conn, conn:
        conn.execute("CREATE TABLE old_host_state (value TEXT)")
        conn.execute("INSERT INTO old_host_state VALUES ('preserved')")
        for name in old:
            conn.execute(f"CREATE TRIGGER {name} AFTER INSERT ON events BEGIN SELECT RAISE(ABORT, 'old host'); END")
        conn.execute("CREATE TRIGGER custom_audit AFTER INSERT ON events BEGIN SELECT 1; END")

    upgraded = Store(store.path)
    assert upgraded.events(sid) == before
    with closing(upgraded._connect()) as conn:
        triggers = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        assert not triggers.intersection(old)
        assert {"custom_audit", "events_immutable_update", "events_immutable_delete", "events_contiguous"} <= triggers
        assert conn.execute("SELECT value FROM old_host_state").fetchone()[0] == "preserved"
    assert upgraded.append_many(sid, [("turn/start", {"turn": 2})])[0]["seq"] == 4


async def test_resumed_qa_keeps_recorded_budget_dates_and_one_rescue(session):
    store, sid = session
    opened = asyncio.Event()
    pending = asyncio.Event()
    tools = FakeTools()
    tools.question_date = date(2026, 6, 7)
    tools.history_cutoff = datetime(2026, 5, 1, 12, tzinfo=UTC)
    initial = ScriptedProvider(reply("UNKNOWN"), [pending])

    async def emit(update):
        if update.get("event", {}).get("type") == "step/start" and len(initial.requests) == 1:
            opened.set()

    with store.exclusive(sid):
        worker = asyncio.create_task(Engine(store, initial, tools, memory_qa=1).run(sid, "Which one?", emit))
        await asyncio.wait_for(opened.wait(), 2)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker

        resumed = ScriptedProvider(calls(("search", "session_search", '{"query":"evidence"}')), reply("UNKNOWN"))
        assert await Engine(store, resumed, tools).run(sid, None) == "completed"

    events = store.events(sid)
    root, continuation = payloads(events, "turn/start")
    assert root["qa_tool_budget"] == 1
    assert root["question_date"] == "2026-06-07"
    assert root["history_cutoff"] == "2026-05-01T12:00:00+00:00"
    assert continuation["resumed_from"] == 1
    assert sum(bool(data.get("reason")) for data in payloads(events, "user/message")) == 1
    assert resumed.requests[0]["tool_choice"]["function"]["name"] == "session_search"
    assert "tools" not in resumed.requests[1]
    assert replay(events)["recorded_requests_checked"] == 4


async def test_pending_approval_leaves_time_for_answer_without_dispatch(session):
    store, sid = session
    toolkit = FakeTools()
    pending = asyncio.Event()
    approvals = []

    class WaitingPolicy:
        async def authorize(self, name, arguments, risk):
            approvals.append(arguments)
            await pending.wait()
            return True, ""

    model = ScriptedProvider(
        calls(("one", "write_file", '{"path":"a"}'), ("two", "write_file", '{"path":"b"}')),
        reply("No changes made."))
    with store.exclusive(sid):
        engine = Engine(store, model, toolkit, policy=WaitingPolicy(), turn_timeout=1, tool_timeout=2)
        assert await engine.run(sid, "write") == "completed"
    events = store.snapshot(sid)
    results = payloads(events, "tool/result")
    assert len(results) == 2 and len(approvals) == 1 and not toolkit.executed
    assert all(r["started_at"] is None and r["status"] == "timeout" and "did not run" in r["content"]
               for r in results)
    assert "tools" not in model.requests[-1]
    assert payloads(events, "assistant/message")[-1]["message"]["content"] == "No changes made."
    assert replay(events)["verified"]
