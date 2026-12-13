import asyncio
import json
import os
import pty
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest

from friday_agent import cli
from friday_agent.runtime import Runtime
from friday_agent.scheduler import Scheduler, next_cron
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
    lines = iter(["/help", "/sessions", "/new", "/mode read-only", "/workspace", "/compact", "/stats", "/trace", "/replay", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    assert await cli.dispatch(cli.parser().parse_args(["--data-dir", str(tmp_path)])) == 0
    out = capsys.readouterr().out
    assert f"Workspace: {os.environ['FRIDAY_WORKSPACE']}" in out and "Mode: read-only" in out
    assert "Mode read-only" in out and "/observe" in out and '"verified": true' in out


async def test_scheduler_claim_and_modes(tmp_path):
    host = Runtime(tmp_path, mode="full-access")
    sid = host.store.create_session()["id"]
    calls = []
    async def turn(s, prompt, **kw):
        calls.append((s, prompt, kw))
        await asyncio.sleep(0.01)
        return "completed"

    host.run_turn = turn
    a, b = host.cron, Scheduler(host)
    job = a.add(sid, "check", delay=0)
    assert sum(await asyncio.gather(a.tick(), b.tick())) == 1
    assert calls == [(sid, "check", {"mode": "workspace-write", "approval": "never"})]
    assert b.list()[0]["last_status"] == "completed"
    assert b.delete(job) and a.list() == []
    epoch = datetime(2024, 2, 28, tzinfo=UTC).timestamp()
    assert next_cron("15 3 29 2 *", epoch) == datetime(2024, 2, 29, 3, 15, tzinfo=UTC).timestamp()
    with pytest.raises(ValueError):
        a.add(sid, "check", cron="bad")


@pytest.mark.parametrize("creator,runner,writable", [
    ("workspace-write", "read-only", False),
    ("read-only", "full-access", False),
    ("workspace-write", "workspace-write", True),
])
async def test_scheduler_workspace_and_permission_ceiling(tmp_path, creator, runner, writable):
    from test_v2_actions import invocation

    data, first, other = tmp_path / "data", tmp_path / "first", tmp_path / "other"
    host = Runtime(data, workspace=first, mode=creator)
    sid = host.store.create_session()["id"]
    host.cron.add(sid, "check", delay=0)
    model = ScriptedProvider(invocation("write_file", {"path": "note", "content": "test"}, "write"), reply("done"))
    different = Runtime(data, workspace=other, provider=model)
    assert await different.cron.tick() == 0
    assert not model.requests and different.cron.list()[0]["workspace"] == str(first)
    same = Runtime(data, workspace=first, mode=runner, provider=model)
    assert await same.cron.tick() == 1
    names = {tool["function"]["name"] for tool in model.requests[0]["tools"]}
    assert ("write_file" in names) == writable
    assert (first / "note").exists() == writable and not (other / "note").exists()
    status = next(e["data"]["status"] for e in host.store.events(sid) if e["type"] == "tool/result")
    assert status == ("completed" if writable else "denied")


async def test_scheduler_unbound_and_replaced_directories(tmp_path):
    with closing(sqlite3.connect(tmp_path / "scheduler.sqlite3")) as db, db:
        db.execute("""CREATE TABLE cron_jobs (id TEXT PRIMARY KEY, session_id TEXT, prompt TEXT,
                      cron TEXT, next_due REAL, last_status TEXT, last_due REAL)""")
        db.execute("INSERT INTO cron_jobs VALUES ('old','sid','legacy',NULL,0,'busy',NULL)")
    host = Runtime(tmp_path, provider=ScriptedProvider())
    sid = host.store.create_session()["id"]
    job = host.cron.add(sid, "check", delay=0)
    host.workspace.rename(tmp_path / "original")
    host.workspace.mkdir()
    assert await host.cron.tick() == 0 and not host.provider.requests
    jobs = {row["id"]: row for row in host.cron.list()}
    assert "Unbound" in jobs["old"]["blocked_reason"] and jobs["old"]["last_status"] == "busy"
    assert "replaced" in jobs[job]["last_status"] and jobs[job]["next_due"] is None
    assert host.cron.delete("old") and host.cron.delete(job)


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


@pytest.fixture
def terminal(monkeypatch):
    master, slave = pty.openpty()
    try:
        with os.fdopen(slave) as stream:
            monkeypatch.setattr(cli.sys, "stdin", stream)
            yield master
    finally:
        os.close(master)


async def test_cli_inline_approval(monkeypatch, terminal):
    with monkeypatch.context() as patch:
        patch.setattr(cli.sys.stdin, "isatty", lambda: False)
        assert not await cli.confirm("remote_edit", "{}", "external write")
    for answer, expected in [(b"\n", False), (b"N\n", False), (b"y\n", True), (b"\x04", False)]:
        os.write(terminal, answer)
        assert await cli.confirm("remote_edit", "{}", "external write") is expected


async def test_expired_plain_approval_releases_terminal(terminal, tmp_path):
    from test_v2_actions import invocation

    note = tmp_path / "note.txt"
    note.write_text("external")
    provider = ScriptedProvider(invocation("read_file", {"path": str(note)}, "read"), reply("not read"))
    rt = Runtime(tmp_path / "state", provider=provider, handler=cli.confirm)
    sid = rt.store.create_session()["id"]
    os.write(terminal, b"y")  # Unsubmitted input belongs to this prompt only.
    with rt.claim(sid, "read") as engine:
        engine.tool_timeout = 0.05
        assert await engine.run(sid, "read") == "completed"
    result = next(e["data"] for e in rt.store.events(sid) if e["type"] == "tool/result")
    assert result["status"] == "timeout" and result["started_at"] is None
    os.write(terminal, b"\nyes\n")
    async with asyncio.timeout(1):
        assert not await cli.confirm("new", "{}", "review")
        assert await cli.confirm("new", "{}", "review")
    await rt.close()


async def test_closed_turn_survives_observer_failure(tmp_path, monkeypatch):
    provider = ScriptedProvider(reply("done"))
    rt = Runtime(tmp_path, provider=provider, observer_provider=provider)
    async def fail(*args, **kwargs):
        raise ConnectionError("offline observer")
    monkeypatch.setattr(rt, "observe", fail)
    sid = rt.store.create_session()["id"]
    assert await rt.run_turn(sid, "hello") == "completed"
    assert rt.store.events(sid)[-1]["data"]["status"] == "completed"


async def test_home_sessions_across_workspaces(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("FRIDAY_DATA_DIR", raising=False)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    home = tmp_path / ".friday"
    home.mkdir()
    (home / ".env").write_text("FRIDAY_MODEL=home-model\n")
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    runtime = Runtime(workspace=repo, provider=ScriptedProvider(reply("hello")))
    assert runtime.root == home
    assert runtime.model == "home-model"
    sid = runtime.store.create_session()["id"]
    assert await runtime.run_turn(sid, "hi") == "completed"
    await runtime.close()
    monkeypatch.chdir(tmp_path)
    assert await cli.dispatch(cli.parser().parse_args(["replay", sid, "--check"])) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["verified"] and result["recorded_requests_checked"] == 1
    assert not (repo / ".friday").exists()


async def test_plain_resume_and_switch_only_open_history(tmp_path, monkeypatch, capsys):
    provider = ScriptedProvider(reply("previous answer"), reply("next answer"))
    rt = Runtime(tmp_path, provider=provider)
    sid = rt.store.create_session()["id"]
    await rt.run_turn(sid, "first")
    lines = iter([f"/resume {sid}", "/continue", "/new", f"/switch {sid}", "second", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    assert await cli.chat(rt, None, "read-only") == 0
    out = capsys.readouterr().out
    assert out.count("Friday: previous answer") == 2
    assert cli.NO_INTERRUPTED_TASK in out
    assert len(provider.requests) == 2
    assert [e["data"]["content"] for e in rt.store.events(sid) if e["type"] == "user/message"] == ["first", "second"]
    await rt.close()


async def test_workspace_priority_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("FRIDAY_WORKSPACE")
    data = tmp_path / ".friday"
    default = Runtime(data)
    default.prepare_workspace()
    assert default.workspace == tmp_path / "workspace/friday"
    assert default.workspace.is_dir() and default.workspace_source == "default"
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    config = data / ".env"
    config.write_text("FRIDAY_WORKSPACE=~/shared files\n")
    configured = Runtime(data)
    configured.prepare_workspace()
    assert configured.workspace == tmp_path / "shared files"
    assert configured.workspace_source == str(config)
    monkeypatch.setenv("FRIDAY_WORKSPACE", str(tmp_path / "from-env"))
    exported = Runtime(data)
    assert exported.workspace == tmp_path / "from-env"
    monkeypatch.chdir(default.workspace)
    override = Runtime(data, workspace=".")
    assert override.workspace == default.workspace and override.workspace_source == "--workspace"
    assert configured.workspace == tmp_path / "shared files"
    bad_path = tmp_path / "regular-file"
    bad_path.touch()
    with pytest.raises(ValueError, match="Cannot open workspace"):
        Runtime(data, workspace=bad_path).prepare_workspace()
    with pytest.raises(ValueError, match="private data"):
        Runtime(data, workspace=data).prepare_workspace()
    with pytest.raises(ValueError, match="Empty workspace"):
        Runtime(data, workspace="")
    for rt in (default, configured, exported, override):
        await rt.close()


async def test_cross_workspace_continue_requires_confirmation(tmp_path):
    from friday_agent.replay import replay
    from friday_agent.provider import StreamFailure

    data = tmp_path / "data"
    first = Runtime(data, workspace=tmp_path / "one",
                    provider=ScriptedProvider([StreamFailure("refusal", "interrupted")]))
    first.workspace.mkdir()
    (first.workspace / "AGENTS.md").write_text("Rules for A")
    sid = first.store.create_session()["id"]
    assert await first.run_turn(sid, "inspect") == "failed"
    await first.close()
    prompts = []
    def confirm(name, paths, reason):
        prompts.append(paths)
        return len(prompts) == 2

    model = ScriptedProvider(reply("checked"))
    second = Runtime(data, workspace=tmp_path / "two", provider=model, handler=confirm)
    second.workspace.mkdir()
    (second.workspace / "AGENTS.md").write_text("Rules for B")
    events = second.store.events(sid)
    with pytest.raises(ValueError, match="Task not resumed"):
        await second.run_turn(sid, None)
    assert not model.requests and second.store.events(sid) == events
    assert str(first.workspace) in prompts[0] and str(second.workspace) in prompts[0]
    assert await second.run_turn(sid, None) == "completed"
    prefix = model.requests[0]["messages"][0]["content"]
    assert "Rules for B" in prefix and "Rules for A" not in prefix
    assert str(second.workspace) in model.requests[0]["messages"][-1]["content"]
    events = second.store.events(sid)
    assert not second.workspace_warning(sid, events)
    assert replay(events)["verified"]
    await second.close()


async def test_sessions_share_files_and_skills_not_history_or_grants(tmp_path):
    from test_engine import chunk, tool

    def request(name, args):
        return [chunk({"tool_calls": [tool(0, call_id="call", name=name, arguments=json.dumps(args))]},
                      finish="tool_calls")]

    model = ScriptedProvider(request("write_file", {"path": "note", "content": "shared"}), reply("saved"),
                             request("read_file", {"path": "note"}), request("load_skill", {"name": "digest"}),
                             reply("read"))
    rt = Runtime(tmp_path, provider=model)
    first, second = [rt.store.create_session()["id"] for _ in range(2)]
    assert await rt.run_turn(first, "first prompt") == "completed"
    skill = rt.workspace / ".friday" / "skills" / "digest"
    skill.mkdir(parents=True)
    body = "---\nname: digest\ndescription: A digest\n---\nSummarize."
    (skill / "SKILL.md").write_text(body)
    assert await rt.run_turn(second, "second prompt") == "completed"
    assert rt._grants[first] is not rt._grants[second]
    events = rt.store.events(second)
    assert [e["data"]["content"] for e in events if e["type"] == "tool/result"] == ["shared", body]
    assert "first prompt" not in str(model.requests[2:])
    assert not (rt.root / "workspaces").exists()
    await rt.close()


async def test_plain_mode_switch_requires_one_explicit_confirmation(tmp_path, monkeypatch, capsys, terminal):
    lines = iter(["/mode full-access", "/mode full-access", "/mode full-access",
                  "/mode read-only", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    os.write(terminal, b"n\ny\n")
    rt = Runtime(tmp_path)
    await cli.chat(rt, None, "workspace-write")
    out, err = capsys.readouterr()
    assert err.count("Enable full-access?") == 2
    assert [line.split(".")[0] for line in out.splitlines() if line.startswith("Mode ")] == [
        "Mode workspace-write", "Mode full-access", "Mode full-access", "Mode read-only"]
    await rt.close()
