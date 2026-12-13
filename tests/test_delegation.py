"""Script model choices only. The engine, file tools, shell, leases and replay are real."""

import asyncio
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sys

import pytest

from friday_agent.delegation import child_session_id, mailbox
from friday_agent.replay import read_session_events, replay
from friday_agent.runtime import Runtime

from test_engine import chunk, reply, tool


def batch(*calls):
    return [chunk({"tool_calls": [tool(i, call_id=f"c{i}", name=name, arguments=json.dumps(params))
                                  for i, (name, params) in enumerate(calls)]}, "tool_calls")]


def spawn(name, **options):
    return "spawn_subagent", {"name": name, "task": f"task for {name}", **options}


def send(target, message):
    return "send_message", {"target": target, "message": message}


WAIT = batch(("wait_agent", {}))


class TeamProvider:
    model = "offline"

    def __init__(self, **scripts):
        self.requests = defaultdict(list)
        self.scripts = {name: iter(steps) for name, steps in scripts.items()}

    async def stream(self, request):
        name = asyncio.current_task().get_name()
        if name not in self.scripts:
            name = "root"
        self.requests[name].append(request)
        for item in next(self.scripts[name]):
            if isinstance(item, asyncio.Event):
                await item.wait()
            else:
                yield item


def fixture(path, **scripts):
    rt = Runtime(path / "data", workspace=path / "workspace", provider=TeamProvider(**scripts))
    rt.prepare_workspace()
    return rt, rt.store.create_session()["id"]


def events(rt, sid, kind):
    return [e["data"] for e in rt.store.events(sid) if e["type"] == kind]


def check(rt, sid):
    rows = rt.agents.list(sid)
    for row in rows:
        ledger = read_session_events(rt.store.path, row["agent_id"])
        assert replay(ledger)["verified"]
    return {row["name"]: row["agent_id"] for row in rows}


@pytest.mark.parametrize("mode", ["workspace-write", "full-access", "read-only"])
async def test_inherited_tools_and_real_execution(tmp_path, mode):
    rt, sid = fixture(tmp_path, root=[batch(spawn("writer")), WAIT, reply("done")], writer=[
        batch(("read_file", {"path": "note.txt"})),
        batch(("write_file", {"path": "note.txt", "content": "updated"})),
        batch(("run_shell", {"command": "cat note.txt; printf hello > shell.txt"})),
        batch(("read_file", {"path": ".env"})), reply("worker receipt")])
    note = rt.workspace / "note.txt"
    note.write_text("original")
    (rt.workspace / ".env").write_text("fixture-only")
    assert await rt.run_turn(sid, "delegate", mode=mode, approval="never") == "completed"
    child = check(rt, sid)["writer"]
    assert child == child_session_id(sid, 1, 1, "c0")
    assert rt.store.memory_mode(child) == "read_only"
    result = events(rt, child, "tool/result")
    assert result[0]["content"] == "original"
    assert result[-1]["status"] == ("completed" if mode == "full-access" else "denied")
    assert ("fixture-only" in str(rt.provider.requests)) == (mode == "full-access")
    assert note.read_text() == ("original" if mode == "read-only" else "updated")
    assert (rt.workspace / "shell.txt").exists() == (mode != "read-only")
    tools = {s["function"]["name"] for s in rt.provider.requests["writer"][0]["tools"]}
    assert {"load_skill", "read_spill", "run_shell", "send_message"} <= tools
    assert "spawn_subagent" not in tools
    assert "worker receipt" in str(rt.provider.requests["root"][-1])


async def test_parent_siblings_overlap_order_and_mail(tmp_path):
    gate = asyncio.Event()
    rt, sid = fixture(tmp_path, root=[
        batch(spawn("one"), ("list_dir", {}), spawn("two")),
        batch(("write_file", {"path": "parent", "content": "working"})),
        WAIT, reply("draft"), reply("accepted"), reply("final")],
        one=[[gate, *batch(send("two", "contract V1"))], reply("first done")],
        two=[WAIT, reply("second done")])

    async def observe(frame):
        if frame["type"] == "agents" and len(rt.provider.requests["two"]) and (rt.workspace / "parent").exists():
            gate.set()

    async with asyncio.timeout(5):
        assert await rt.run_turn(sid, "parallel", emit=observe) == "completed"
    members = check(rt, sid)
    results = events(rt, sid, "tool/result")
    assert [r["call_id"] for r in results[:3]] == ["c0", "c1", "c2"]
    assert "contract V1" in str(rt.provider.requests["two"][-1])
    assert "contract V1" not in str(rt.provider.requests["root"])
    assert events(rt, members["two"], "agent/message_received")[0]["sender"] == "one"
    assert {e["content"] for e in events(rt, sid, "agent/message_received")} == {"first done", "second done"}


async def test_fork_followup_restart_and_final_step(tmp_path):
    rt, sid = fixture(tmp_path, root=[reply("previous answer"), batch(spawn("dev", context="fork", max_steps=1)),
                                      WAIT, reply("reviewed")],
                      dev=[batch(("read_file", {"path": "x"})), reply("child answer")])
    (rt.workspace / "x").write_text("child evidence")
    await rt.run_turn(sid, "previous prompt")
    await rt.run_turn(sid, "private current question")
    child = check(rt, sid)["dev"]
    read, final = rt.provider.requests["dev"]
    assert "previous answer" in str(read) and "private current question" not in str(read)
    assert "tools" not in final and "child evidence" in str(final)
    rt = Runtime(rt.root, workspace=rt.workspace, provider=TeamProvider(
        root=[batch(send("dev", "check again")), WAIT, batch(("close_agent", {"target": "dev"})), reply("done")],
        dev=[reply("revised")]))
    assert await rt.run_turn(sid, "follow up") == "completed"
    assert "check again" in str(rt.provider.requests["dev"][0])
    assert "child answer" in str(rt.provider.requests["dev"][0])
    assert check(rt, sid)["dev"] == child and rt.agents.list(sid)[1]["status"] == "closed"
    assert len(events(rt, child, "agent/message_received")) == 1
    assert not mailbox.pending(rt.store, sid)


async def test_single_slot_wait_releases_capacity(tmp_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_SUBAGENT_CONCURRENCY", "1")
    rt, sid = fixture(tmp_path, root=[batch(spawn("a"), spawn("b")), WAIT, reply("draft"), reply("done")],
                      a=[WAIT, reply("received")], b=[batch(send("a", "ready")), reply("sent")])
    async with asyncio.timeout(4):
        assert await rt.run_turn(sid, "go") == "completed"
    check(rt, sid)
    assert "ready" in str(rt.provider.requests["a"][-1])


async def test_interrupt_and_recover_unreceived_notice(tmp_path):
    rt, sid = fixture(tmp_path, root=[batch(spawn("busy")), WAIT, reply("stopped")], busy=[[asyncio.Event()]])
    async with asyncio.timeout(4):
        task = asyncio.create_task(rt.run_turn(sid, "launch"))
        while not rt.provider.requests["busy"]:
            await asyncio.sleep(0)
        await rt.agents.interrupt(sid, "busy")
        assert await task == "completed"
    child = check(rt, sid)["busy"]
    assert events(rt, child, "turn/end")[-1]["status"] == "cancelled"
    # Simulate process death between child activation and settlement.
    rt.store.append_many(child, [("agent/started", {"activation_id": "lost"})])
    new = Runtime(rt.root, workspace=rt.workspace, provider=TeamProvider(root=[reply("checked")]))
    await new.run_turn(sid, "inspect")
    assert "interrupted" in str(new.provider.requests["root"][0])
    assert events(new, sid, "agent/message_received")[-1]["kind"] == "failed"
    check(new, sid)


async def test_nested_single_slot_and_early_parent_answer(tmp_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_SUBAGENT_CONCURRENCY", "1")
    monkeypatch.setenv("FRIDAY_SUBAGENT_DEPTH", "2")
    rt, sid = fixture(tmp_path, root=[batch(spawn("a")), reply("premature"), reply("verified")],
                      a=[batch(spawn("b")), WAIT, reply("complete")], b=[reply("nested result")])
    deltas = []

    async def observe(frame):
        if frame["type"] == "delta":
            deltas.append(frame["text"])

    async with asyncio.timeout(5):
        assert await rt.run_turn(sid, "task", emit=observe) == "completed"
    check(rt, sid)
    assert deltas == ["verified"]
    assert "nested result" in str(rt.provider.requests["a"][-1])
    assert "complete" in str(rt.provider.requests["root"][-1])
    assert replay(rt.store.events(sid))["stats"]["failed_attempts"] == 0


async def test_shared_budget_and_untrusted_options(tmp_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_SUBAGENT_STEPS", "1")
    rt, sid = fixture(tmp_path, root=[batch(spawn("bad", mode="full-access"), spawn("ok")), WAIT, reply("done")],
                      ok=[batch(("list_agents", {})), reply("not allowed")])
    await rt.run_turn(sid, "task")
    members = check(rt, sid)
    assert "bad" not in members
    assert len(rt.provider.requests["ok"]) == 1
    assert events(rt, members["ok"], "turn/end")[-1]["reason"] == "team_budget"
    assert events(rt, sid, "agent/message_received")[0]["kind"] == "failed"


async def test_child_mcp_skill_and_unattended_denial(tmp_path, monkeypatch):
    peer = Path(__file__).with_name("fixtures") / "mcp_peer.py"
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"fixture": {
        "command": sys.executable, "args": [str(peer)], "read_only_tools": ["search"]
    }}}))
    monkeypatch.setenv("FRIDAY_MCP_CONFIG", str(config))
    rt, sid = fixture(tmp_path, root=[batch(spawn("worker")), WAIT, reply("ok")], worker=[
        batch(("load_skill", {"name": "demo"}), ("mcp__fixture__search", {"query": "offline"}),
              ("mcp__fixture__read", {"source_id": "doc1"})), reply("done")])
    skills = rt.workspace / ".friday/skills/demo"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("---\nname: demo\ndescription: Demo.\n---\n# Run demo")
    assert await rt.run_turn(sid, "test", approval="never") == "completed"
    results = events(rt, check(rt, sid)["worker"], "tool/result")
    assert "Run demo" in results[0]["content"]
    assert json.loads(results[1]["content"]) == {"source_id": "doc1"}
    assert results[2]["status"] == "denied"


@pytest.mark.parametrize("boundary", ["agent/completed", "tool/result"])
async def test_restore_child_after_process_loss(tmp_path, boundary):
    rt, sid = fixture(tmp_path, root=[batch(spawn("dev")), WAIT, reply("done")], dev=[batch(("run_shell", {"command": "echo yes >> effect"})), reply("report")])
    await rt.run_turn(sid, "delegate")
    child = check(rt, sid)["dev"]
    # Copy the two durable prefixes a fresh host would see after process loss.
    cold = Runtime(tmp_path / "restored", workspace=rt.workspace,
                   provider=TeamProvider(root=[reply("recovered"), reply("next")]))
    with closing(cold.store._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        cold.store.create_session_in(db, sid=sid)
        cold.store.create_session_in(db, sid=child, memory_mode="read_only")
        for current, cutoff in [(sid, "agent/message_received"), (child, boundary)]:
            for row in rt.store.events(current):
                if row["type"] == cutoff:
                    break
                cold.store.append_in(db, current, [(row["type"], row["data"])])
    assert await cold.run_turn(sid, None) == "completed"
    await cold.run_turn(sid, "next")
    assert len(events(cold, sid, "agent/message_received")) == 1
    if boundary == "agent/completed":
        assert "report" in str(cold.provider.requests["root"][0])
    else:
        assert events(cold, child, "tool/result")[0]["status"] == "unknown"
        assert "interrupted" in str(cold.provider.requests["root"][0])
    assert (rt.workspace / "effect").read_text() == "yes\n"
    check(cold, sid)


async def test_timeout_and_interrupt_before_start(tmp_path):
    rt, sid = fixture(tmp_path, root=[
        batch(spawn("a"), ("interrupt_agent", {"target": "a"}), spawn("b", timeout_seconds=.1)),
        WAIT, reply("done")], b=[[asyncio.Event()]])
    async with asyncio.timeout(5):
        assert await rt.run_turn(sid, "start") == "completed"
    members = check(rt, sid)
    assert not events(rt, members["a"], "turn/start")
    assert events(rt, members["b"], "turn/end")[0]["status"] == "timeout"
    assert [x["kind"] for x in events(rt, sid, "agent/message_received")] == ["cancelled", "failed"]


async def test_shared_step_cap_keeps_lead_delivery_and_answer(tmp_path):
    rt, sid = fixture(tmp_path, root=[batch(spawn("reader")), WAIT,
                                     batch(("write_file", {"path": "report", "content": "checked"})),
                                     reply("delivered")],
                      reader=[batch(("list_dir", {})), reply("ready")])
    assert await rt.run_turn(sid, "delegate and deliver", team_step_limit=6) == "completed"
    assert sum(len(calls) for calls in rt.provider.requests.values()) == 6
    assert "tools" not in rt.provider.requests["root"][-1]
    assert "ready" in str(rt.provider.requests["root"][-2])
    assert (rt.workspace / "report").read_text() == "checked"
    assert replay(rt.store.events(sid))["verified"] and check(rt, sid)


async def test_failure_guidance_is_temporary_and_replayable(tmp_path):
    missing = batch(("read_file", {"path": "absent"}))
    rt, sid = fixture(tmp_path, root=[missing, missing, reply("not found"), reply("next")])
    assert await rt.run_turn(sid, "inspect") == "completed"
    assert await rt.run_turn(sid, "new task") == "completed"
    _, first, repeated, next_turn = rt.provider.requests["root"]
    assert "input types" in first["messages"][-1]["content"]
    assert "smallest failing example" in repeated["messages"][-1]["content"]
    assert "smallest failing example" not in str(next_turn)
    assert replay(rt.store.events(sid))["verified"]


def test_worker_and_shared_admission_are_atomic(tmp_path):
    from friday_agent.delegation.manager import Team
    from friday_agent.delegation.types import Agent

    rt, sid = fixture(tmp_path)
    team = Team(rt.agents, rt.policy, sid, None, step_limit=4)
    team.remaining = 1
    first, second = Agent("a", "first", depth=1), Agent("b", "second", depth=1)
    assert team.take_step(first) == 1
    assert team.take_step(second) == -1
    assert (team.steps_left, team.remaining) == (3, 0)
    assert team.take_step(team.root) == 2
    team.remaining = 1
    assert team.take_step(first) == -1
    assert (team.steps_left, team.remaining) == (2, 1)


async def test_diagnostic_loop_counts_only_unchanged_results(tmp_path):
    probe = batch(("run_shell", {"command": "printf stable"}))
    rt, sid = fixture(tmp_path, root=[batch(("run_shell", {"command": "false"})),
                                     probe, probe, probe, probe, reply("blocked")])
    assert await rt.run_turn(sid, "diagnose", mode="read-only", approval="never") == "completed"
    requests = rt.provider.requests["root"]
    assert all("identical output" not in str(r) for r in requests[:4])
    assert "three times with identical output" in str(requests[4])
    assert "4 times with identical output" in str(requests[5])
    assert [r["content"] for r in events(rt, sid, "tool/result")[1:]] == ["stable"] * 4
    check(rt, sid)


@pytest.mark.parametrize("name", ["write_file", "wait_agent", "run_shell", "read_file"])
def test_no_repeat_notice_for_mutations_polling_or_changed_state(name):
    from friday_agent.engine import _repeat_notice

    ledger = []
    for i in range(4):
        ledger.extend([
            {"type": "tool/call", "data": {"call_id": i, "name": name, "arguments": "{}"}},
            {"type": "tool/result", "data": {"call_id": i, "status": "completed",
                                             "content": str(i) if name == "read_file" else "pending"}},
        ])
    assert not _repeat_notice(ledger)


async def test_compare_paths_through_read_only_session(tmp_path):
    def compare(a, b):
        return batch(("compare_paths", {"baseline": a, "target": b}))

    rt, sid = fixture(tmp_path, root=[compare("a", "b"), compare("b", "a"), compare("b", "c"), reply("done")])
    for side in "abc":
        (rt.workspace / side).mkdir()
    (rt.workspace / "a" / "obsolete").write_bytes(b"")
    (rt.workspace / "b" / "fresh").write_bytes(b"\xff")
    (rt.workspace / "c" / ".env").write_text("private-fixture")
    assert await rt.run_turn(sid, "compare", mode="read-only", approval="never") == "completed"
    assert any(t["function"]["name"] == "compare_paths" for t in rt.provider.requests["root"][0]["tools"])
    forward, backward, secret = events(rt, sid, "tool/result")
    assert json.loads(forward["content"])["added"] == json.loads(backward["content"])["removed"] == ["fresh"]
    assert json.loads(forward["content"])["removed"] == json.loads(backward["content"])["added"] == ["obsolete"]
    assert secret["status"] != "completed" and "private-fixture" not in str(rt.provider.requests)
    check(rt, sid)
