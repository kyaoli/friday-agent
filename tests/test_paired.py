
import httpx
import pytest

from eval.e2e import paired, relay
from eval.live_budget import LIVE_MODEL, totals
from test_engine import ScriptedProvider, reply, usage
from test_v2_actions import invocation, mounted


def test_separate_arm_and_global_limits(tmp_path):
    ledger = tmp_path / "meter.sqlite3"
    for arm in paired.ARMS:
        provider = paired.PairedProvider(ScriptedProvider(), ledger, "test", arm)
        for _ in range(10):
            provider.reserve()
        with pytest.raises(ValueError, match="Case API"):
            paired.PairedProvider(ScriptedProvider(), ledger, "test", arm).reserve()
    assert totals(ledger)["calls"] == 20
    assert provider.limit == len(paired.exercises.IDS) * len(paired.ARMS) * provider.phase_limit == 800


async def test_metered_friday_offline(tmp_path, monkeypatch, mounted):
    monkeypatch.setenv("FRIDAY_BWRAP_UNSHARE_NET", "1")
    monkeypatch.setenv("FRIDAY_MCP_CONFIG", "")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    work = tmp_path / "example" / "friday" / "workspace"
    work.mkdir(parents=True)
    probe = "python3 -c 'import socket; print(socket.if_nameindex())'"
    model = ScriptedProvider(invocation("run_shell", {"command": probe}, "check"), [*reply("Done"), usage()])
    provider = paired.PairedProvider(model, tmp_path / "meter.sqlite3", "example", "friday")
    state = work.parent / "state"
    result = await paired.friday(provider, work, state, "inspect")
    assert result["completed"]
    assert any("[(1, 'lo')]" in m.get("content", "") for m in model.requests[-1]["messages"] if m["role"] == "tool")
    assert paired.audit_friday(state) == {"sessions": 1, "verified": 1, "tools": 1}
    assert provider.cache_hits == 3


async def test_only_metered_chat_allowed(tmp_path):
    errors = []
    model = ScriptedProvider([*reply("ok"), usage()])
    (tmp_path / "task" / "nanobot").mkdir(parents=True)
    meter = paired.PairedProvider(model, tmp_path / "calls.db", "task", "nanobot")
    async with relay.endpoint(meter, errors) as socket:
        async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=str(socket)),
                                     base_url="http://localhost") as client:
            payload = {"messages": [], "model": LIVE_MODEL, "stream": True,
                       "extra_headers": {"fake": "invalid"}, "temperature": 1}
            response = await client.post("/v1/chat/completions", json=payload)
            assert response.status_code == 200 and "[DONE]" in response.text
            assert (await client.post("/v1/chat/completions", json=dict(payload, model="other"))).status_code == 400
    assert len(model.requests) == 1 and "extra_headers" not in model.requests[0]
    assert model.requests[0]["temperature"] == 0
    assert totals(tmp_path / "calls.db")["total_tokens"] == 14


def test_success_requires_both_artifact_and_completion():
    rows = [dict(arm=arm, task=task, artifact=artifact, completed=done, passed=done and artifact,
                 seconds=1, usage={"calls": 1})
            for task in ("a", "b") for arm, artifact, done in
            [("friday", True, task == "a"), ("nanobot", task == "a", True)]]
    stats = paired.summary(rows)
    assert stats["artifact"]["friday"] == ["b"]
    assert stats["passed"]["neither"] == ["b"]
    with pytest.raises(ValueError):
        paired.summary(rows + [rows[-1]])
