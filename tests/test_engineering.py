import json

import httpx

from eval.e2e import recovery, relay, paired
from eval.live_budget import LIVE_MODEL
from test_engine import ScriptedProvider, reply, usage
from test_v2_actions import invocation


async def test_non_streaming_child_is_metered(tmp_path):
    (tmp_path / "task/nanobot").mkdir(parents=True)
    model = ScriptedProvider([*reply("result"), usage()])
    meter = paired.PairedProvider(model, tmp_path / "ledger", "task", "nanobot")
    async with relay.endpoint(meter, []) as socket:
        async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=str(socket)),
                                     base_url="http://localhost") as client:
            r = await client.post("/chat/completions", json=dict(messages=[], model=LIVE_MODEL))
    assert r.json()["choices"][0]["message"]["content"] == "result"
    assert paired.totals(meter.ledger)["total_tokens"] == 14


async def test_real_process_restart_and_duplicate_detection(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    task = "crash-single"
    prompt = recovery.prepare(task, work)
    model = ScriptedProvider(invocation("run_shell", {"command": "python3 submit.py send-A"}, "dispatch"),
                             reply("finished"))
    evidence = {}
    async with relay.endpoint(model, []) as socket:
        result = await recovery.interrupt(task, "friday", work, state, prompt, socket, 20, evidence)
    assert result["completed"] and evidence == dict(interrupted=True, restarted=True)
    assert paired.audit_friday(state) == dict(tools=1, verified=1, sessions=1)
    rows = recovery.journal(work)
    assert rows == json.loads((state / "interrupted.json").read_text())
    assert not recovery.grade(task, work)["receipts"]
    (work / "result.json").write_text(json.dumps(dict(rows)))
    assert all(recovery.grade(task, work).values())
    with (work / "journal.jsonl").open("a") as f:
        print(json.dumps(rows[0]), file=f)
    assert not recovery.grade(task, work)["exactly_once"]


def test_engineering_inventory_and_limits(tmp_path):
    from eval.e2e import engineering
    assert len(engineering.TASKS) == 20
    assert [len(v) for v in engineering.GROUPS.values()] == [8, 4, 4, 4]
    provider = engineering.EngineeringProvider(ScriptedProvider(), tmp_path / "budget", "a", "friday")
    assert 20 * len(paired.ARMS) * provider.phase_limit == provider.limit == 800
    assert paired.PairedProvider.phase_limit == 10


async def test_trajectory_separates_queued_calls_from_new_decisions(tmp_path):
    from eval.e2e.trajectory import analyze
    from friday_agent.runtime import Runtime
    from test_delegation import batch

    missing = ("read_file", {"path": "missing"})
    model = ScriptedProvider(batch(missing, ("list_dir", {})), batch(missing), reply("unavailable"),
                             batch(("list_dir", {})), reply("listed"))
    rt = Runtime(tmp_path / "state", workspace=tmp_path / "work", provider=model, approval="never")
    rt.prepare_workspace()
    sid = rt.store.create_session()["id"]
    await rt.run_turn(sid, "inspect")
    await rt.run_turn(sid, "new request")
    await rt.close()
    summary = analyze(rt.store.path)
    assert summary["immediate"]["already_queued"] == 1
    assert summary["next_decision"] == {"error": {"retry_same": 1, "answer": 1}}
    assert summary["tools"]["repeat_unsuccessful"] == 1
