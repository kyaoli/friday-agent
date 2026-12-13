import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from friday_agent import cli
from friday_agent.runtime import Runtime
from friday_agent.scheduler import Scheduler, next_cron
from friday_agent.store import Store
from test_engine import ScriptedProvider, reply


async def test_session_selection_and_offline_commands(tmp_path, capsys, monkeypatch):
    provider = ScriptedProvider(reply("first"), reply("second"), reply("third"), reply("fourth"))
    monkeypatch.setattr(cli, "Runtime", lambda *a, **kw: Runtime(*a, **kw, provider=provider))
    async def run(*args):
        assert await cli.dispatch(cli.parser().parse_args(["--data-dir", str(tmp_path), *args])) == 0
        return capsys.readouterr().out

    assert "first" in await run("run", "hello")
    sid = json.loads(await run("list"))[0]["id"]
    assert "second" in await run("run", sid, "follow up")
    assert "third" in await run("run", "-s", sid, "again")
    assert "fourth" in await run("run", "--new", "fresh")
    assert len(json.loads(await run("list"))) == 2
    assert json.loads(await run("replay", sid, "--check"))["verified"]
    assert json.loads(await run("stats", sid))["turns"] == 3
    assert json.loads(await run("trace", sid))


async def test_repl(tmp_path, capsys, monkeypatch):
    lines = iter(["/help", "/sessions", "/new", "/mode read-only", "/compact", "/stats", "/trace", "/replay", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    assert await cli.dispatch(cli.parser().parse_args(["--data-dir", str(tmp_path)])) == 0
    out = capsys.readouterr().out
    assert "Mode read-only" in out and "/observe" in out and '"verified": true' in out


async def test_scheduler_claim_and_modes(tmp_path):
    store = Store(tmp_path / "sessions.sqlite3")
    sid = store.create_session()["id"]
    calls = []
    async def turn(s, prompt, **kw):
        calls.append((s, prompt, kw))
        await asyncio.sleep(0.01)
        return "completed"

    host = SimpleNamespace(root=tmp_path, store=store, run_turn=turn)
    a, b = Scheduler(host), Scheduler(host)
    job = a.add(sid, "check", delay=0)
    assert sum(await asyncio.gather(a.tick(), b.tick())) == 1
    assert calls == [(sid, "check", {"mode": "workspace-write", "approval": "never"})]
    assert b.list()[0]["last_status"] == "completed"
    assert b.delete(job) and a.list() == []
    epoch = datetime(2024, 2, 28, tzinfo=UTC).timestamp()
    assert next_cron("15 3 29 2 *", epoch) == datetime(2024, 2, 29, 3, 15, tzinfo=UTC).timestamp()
    with pytest.raises(ValueError):
        a.add(sid, "check", cron="bad")


async def test_runtime_configuration_and_unattended_observe(tmp_path, monkeypatch):
    import friday_agent.runtime as module

    captured = {}
    class Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def close(self):
            pass

    monkeypatch.setattr(module, "OpenAIProvider", Client)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "local-fixture")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://fixture.invalid/v1")
    runtime = Runtime(tmp_path)
    runtime._provider()
    assert captured == {"api_key": "local-fixture", "base_url": "https://fixture.invalid/v1", "model": "deepseek-flash"}
    assert await runtime.observe() == {"observed_batches": 0}
    await runtime.close()


def test_cli_inline_approval(monkeypatch):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    assert not cli.confirm("remote_edit", "{}", "external write")
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    for answer, expected in [("", False), ("N", False), ("y", True)]:
        monkeypatch.setattr("builtins.input", lambda prompt: answer)
        assert cli.confirm("remote_edit", "{}", "external write") is expected


async def test_closed_turn_survives_observer_failure(tmp_path, monkeypatch):
    provider = ScriptedProvider(reply("done"))
    rt = Runtime(tmp_path, provider=provider, observer_provider=provider)
    async def fail(*args, **kwargs):
        raise ConnectionError("offline observer")
    monkeypatch.setattr(rt, "observe", fail)
    sid = rt.store.create_session()["id"]
    assert await rt.run_turn(sid, "hello") == "completed"
    assert rt.store.events(sid)[-1]["data"]["status"] == "completed"
