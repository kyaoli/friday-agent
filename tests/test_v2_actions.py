"""Offline action checks with local subprocesses and fixed test fixtures."""

import asyncio
import json
import os
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

import pytest

from friday_agent import sandbox
from friday_agent.delegation import child_batch_end, child_session_id, gather_children
from friday_agent.policy import Policy, is_dangerous_command
from friday_agent.runtime import Runtime
from friday_agent.skills import SkillLibrary
from friday_agent.spill import SpillStore
from friday_agent.tools import AgentTools, WorkspaceTools

from test_engine import ScriptedProvider, chunk, reply, tool


async def shell(workspace, command, timeout=10):
    return await workspace.execute("run_shell", json.dumps({"command": command, "timeout_seconds": timeout}))


@pytest.mark.parametrize("mode", ["read-only", "workspace-write", "full-access"])
async def test_landlock_write_modes_apply_to_children(tmp_path, mode):
    outside = tmp_path / "external.txt"
    outside.write_text("original")
    workspace = WorkspaceTools(tmp_path / "workspace", mode=mode)
    (workspace.root / "inside.txt").write_text("original")
    (workspace.root / "linked.txt").symlink_to(outside)
    assert await shell(workspace, "cat inside.txt") == ("completed", "original")
    assert (await shell(workspace, "printf 'new' | tee inside.txt"))[0] == (
        "error" if mode == "read-only" else "completed"
    )

    child = "/bin/sh -c " + shlex.quote("printf changed > linked.txt")
    assert (await shell(workspace, child))[0] == ("completed" if mode == "full-access" else "error")
    assert outside.read_text() == ("changed" if mode == "full-access" else "original")
    assert (await shell(workspace, "cat linked.txt"))[0] == (
        "completed" if mode == "full-access" else "error"
    )
    assert (await shell(workspace, "cat /proc/self/environ"))[0] == (
        "completed" if mode == "full-access" else "error"
    )

    change_tmp = await shell(workspace, 'printf ok > "$TMPDIR/scratch"')
    assert change_tmp[0] == ("error" if mode == "read-only" else "completed")
    status, directory = await shell(workspace, 'test "$(stat -c %a "$TMPDIR")" = 700 && printf %s "$TMPDIR"')
    assert status == "completed"
    assert Path(directory).name.startswith("friday-shell-")
    assert not Path(directory).exists()
    status, _ = await workspace.execute("write_file", '{"path":"linked.txt","content":"via link"}')
    assert status == ("completed" if mode == "full-access" else "error")
    assert (workspace.root / "linked.txt").is_symlink()
    assert outside.read_text() == ("via link" if mode == "full-access" else "original")
    if mode != "full-access":
        old_mode = (workspace.root / "inside.txt").stat().st_mode
        assert (await shell(workspace, "chmod +x inside.txt"))[0] == "error"
        assert (workspace.root / "inside.txt").stat().st_mode == old_mode
        external_mode = outside.stat().st_mode
        assert (await shell(workspace, "/bin/sh -c 'chmod +x ../external.txt'"))[0] == "error"
        assert outside.stat().st_mode == external_mode


async def test_shell_timeout_reaps_background_child_and_cleans_tmp(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    status, result = await shell(workspace, 'sleep 30 & echo "$!" > child.pid; echo "$TMPDIR" > tmp; wait', 1)
    assert status == "timeout"
    assert "outcome unknown" in result
    assert not Path("/proc", workspace.read_file("child.pid").strip()).exists()
    assert not Path(workspace.read_file("tmp").strip()).exists()


@pytest.mark.parametrize("mode", ["read-only", "workspace-write", "full-access"])
async def test_explicit_none_is_honored_only_with_full_access(tmp_path, mode):
    tools = AgentTools(tmp_path / "workspace", sandbox="none", mode=mode)
    off_workspace = tmp_path / "fixture.txt"
    off_workspace.write_text("public fixture")
    status, _ = await shell(tools.workspace, "cat ../fixture.txt")
    assert status == ("completed" if mode == "full-access" else "error")
    status, _ = await shell(tools.workspace, "printf changed > ../fixture.txt")
    assert status == ("completed" if mode == "full-access" else "error")
    assert off_workspace.read_text() == ("changed" if mode == "full-access" else "public fixture")
    assert tools.risk("run_shell") == "approval"


def test_landlock_setup_failure_never_runs_the_shell(monkeypatch, tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux kernel probe")
    def unavailable(*args):
        raise OSError("fixture unavailable")
    monkeypatch.setattr(sandbox, "confine", unavailable)
    monkeypatch.setattr(sandbox.select, "select", lambda *_: ([], [], []))
    monkeypatch.chdir(tmp_path)
    fd = os.open(tmp_path, os.O_RDONLY)
    try:
        for mode, backend in (("workspace-write", "landlock"), ("read-only", "none")):
            with pytest.raises(sandbox.subprocess.SubprocessError):
                sandbox.supervise(mode, backend, str(fd), "touch marker")
            assert not (tmp_path / "marker").exists()
    finally:
        os.close(fd)


async def test_policy_requires_inline_confirmation_only_for_gated_calls():
    accepted = []

    async def handler(name, arguments, reason):
        accepted.append((name, arguments, reason))
        return len(accepted) == 1

    policy = Policy("workspace-write", "ask", handler)
    assert await policy.authorize("run_shell", {"command": "printf ok > note.txt"}, "approval") == (True, "")
    assert await policy.authorize("write_file", {"path": "note.txt"}, "workspace_write") == (True, "")
    assert await policy.authorize("run_shell", {"command": "rm note.txt"}, "approval") == (True, "")
    assert (await policy.authorize("run_shell", {"command": "rm -rf ./*"}, "approval"))[0]
    assert await policy.authorize("run_shell", {"command": "printf ok > ../note.txt"}, "approval") == (
        False, "This command requests a write outside the workspace.",
    )
    assert [name for name, _, _ in accepted] == ["run_shell", "run_shell"]
    readonly = Policy("read-only", "ask", handler)
    assert not (await readonly.authorize("write_file", {"path": "note.txt"}, "workspace_write"))[0]
    assert not (await readonly.authorize("mcp__fixture__write", {}, "approval"))[0]
    assert not (await readonly.authorize("run_shell", {"command": "pwd"}, "external_write"))[0]
    full = Policy("full-access", "never", handler)
    assert await full.authorize("run_shell", {"command": "printf ok | wc -c"}, "approval") == (True, "")
    assert await full.authorize("run_shell", {"command": "mkdir -p notes && mv note.txt notes"}, "approval") == (
        True, "",
    )
    for name, arguments, risk in [
        ("run_shell", {"command": "rm -rf ./*"}, "approval"),
        ("read_file", {"path": ".env"}, "read_only"),
        ("write_file", {"path": "../note.txt"}, "workspace_write"),
        ("mcp__fixture__write", {}, "approval"),
    ]:
        assert await full.authorize(name, arguments, risk) == (True, "")
    assert not (await full.authorize("unknown", {}, "blocked"))[0]
    assert len(accepted) == 2


def test_dangerous_command_check_allows_routine_edits_and_reading():
    for command in ("echo rm and chmod; chmod +x script.sh", "git status", "echo git reset --hard",
                    "pwd && rm note.txt", "rm -f -- note.txt", "rmdir empty", "cat .env.example"):
        assert is_dangerous_command(command) is None
    for command in ("git reset --hard", "rm -rf ./notes", "rm --recursive --force notes", "rm -r ./*"):
        assert "destructive" in is_dangerous_command(command)
    for command in ("cat .env", "head -n 2 ~/.ssh/id_ed25519", "printenv OPENAI_API_KEY",
                    'printf "%s" "$FRIDAY_API_KEY"', "cat /proc/self/environ"):
        assert "credentials" in is_dangerous_command(command)


def test_agent_workspace_cannot_enclose_private_data(tmp_path):
    runtime = Runtime(tmp_path / "data", workspace=tmp_path)
    with pytest.raises(ValueError, match="private data directory"):
        AgentTools(WorkspaceTools(tmp_path), runtime=runtime)
    with pytest.raises(ValueError, match="private data directory"):
        AgentTools(WorkspaceTools(runtime.root / "spills"), runtime=runtime)


async def test_mcp_sdk_uses_host_read_only_allowlist(tmp_path, monkeypatch):
    peer = Path(__file__).with_name("fixtures") / "mcp_peer.py"
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"fixture": {
        "command": sys.executable, "args": [str(peer)], "read_only_tools": ["search"]
    }}}))
    monkeypatch.setenv("FRIDAY_MCP_CONFIG", str(config))
    tools = AgentTools(tmp_path / "workspace", mode="read-only")
    async with tools.connected() as records:
        assert records[0]["status"] == "completed"
        assert tools.risk("mcp__fixture__search") == "read_only"
        assert tools.risk("mcp__fixture__read") == "blocked"  # Server readOnlyHint is advisory.
        status, value = await tools.execute("mcp__fixture__search", '{"query":"offline"}')
        assert (status, json.loads(value)) == ("completed", {"source_id": "doc1"})
    assert tools.risk("mcp__fixture__search") == "blocked"


async def test_skill_discovery_and_session_spill(tmp_path):
    skills = tmp_path / "skills"
    leaf = skills / "example"
    leaf.mkdir(parents=True)
    document = leaf / "SKILL.md"
    text = "---\nname: example\ndescription: A local skill.\n---\n# Body"
    document.write_text(text)
    library = SkillLibrary(skills)
    assert library.metadata == {"example": "A local skill."}
    assert library.load("example") == text
    external = tmp_path / "outside"
    external.write_text("external")
    document.unlink()
    document.symlink_to(external)
    with pytest.raises(ValueError, match="unavailable"):
        library.load("example")

    one = SpillStore(tmp_path, "a" * 32)
    two = SpillStore(tmp_path, "b" * 32)
    _, meta = one.put("一二三四", 16)
    assert one.read(meta["handle"], offset=1, limit=2) == "二三"
    with pytest.raises(ValueError, match="unavailable"):
        two.read(meta["handle"])


async def test_agent_merges_bundled_data_and_workspace_skills(tmp_path):
    runtime = Runtime(tmp_path / "data", workspace=tmp_path / "workspace")
    workspace = WorkspaceTools(runtime.workspace)
    sources = [
        (runtime.root / "skills", "user-task", "User content"),
        (workspace.root / ".friday" / "skills", "user-task", "Shadowed content"),
        (workspace.root / ".friday" / "skills", "local-task", "Workspace content"),
    ]
    for root, name, body in sources:
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {body}\n---\n{body}")
    tools = AgentTools(workspace, runtime=runtime, sid=runtime.store.create_session()["id"])
    assert {"source-evidence", "user-task", "local-task"} <= tools.skills.metadata.keys()
    assert tools.skills.metadata["user-task"] == "User content"
    status, body = await tools.execute("load_skill", '{"name":"local-task"}')
    assert status == "completed" and body.endswith("Workspace content")


def invocation(name, parameters, call_id):
    return [chunk({"tool_calls": [tool(0, name=name, arguments=json.dumps(parameters), call_id=call_id)]}),
            chunk(finish="tool_calls")]


@pytest.mark.parametrize("mode", ["workspace-write", "full-access"])
async def test_runtime_honors_mode_for_gated_shell_calls(tmp_path, mode):
    provider = ScriptedProvider(
        invocation("run_shell", {"command": "printf remove > note.txt && mkdir saved"}, "create"),
        invocation("run_shell", {"command": "rm note.txt"}, "remove_file"),
        invocation("run_shell", {"command": "rm -rf saved"}, "remove_tree"),
        invocation("run_shell", {"command": "cat .env"}, "disclose"),
        reply("finished"),
    )
    runtime = Runtime(tmp_path / "data", workspace=tmp_path / "workspace", provider=provider,
                      approval="never", mode=mode, sandbox="none")
    runtime.workspace.mkdir()
    (runtime.workspace / ".env").write_text("FIXTURE_VALUE=private-fixture")
    sid = runtime.store.create_session()["id"]
    assert await runtime.run_turn(sid, "Create and remove a temporary note.") == "completed"
    results = [event["data"] for event in runtime.store.events(sid) if event["type"] == "tool/result"]
    assert not (runtime.workspace / "note.txt").exists()
    if mode == "full-access":
        assert [data["status"] for data in results] == ["completed"] * 4
        assert not (runtime.workspace / "saved").exists()
        assert results[-1]["content"] == "FIXTURE_VALUE=private-fixture"
    else:
        assert [data["status"] for data in results] == ["completed", "completed", "denied", "denied"]
        assert all(data["started_at"] is None for data in results[2:])
        assert "private-fixture" not in json.dumps(provider.requests)
        assert (runtime.workspace / "saved").is_dir()
    await runtime.close()


async def test_full_access_bypasses_probes_and_restores_restrictions(tmp_path, monkeypatch):
    from friday_agent.replay import replay

    outside = tmp_path / "external"
    note = outside / "note"
    provider = ScriptedProvider(
        invocation("write_file", {"path": str(note), "content": "ok"}, "write"),
        invocation("list_dir", {"path": "../external"}, "list"),
        invocation("read_file", {"path": "../external/note"}, "read"),
        invocation("run_shell", {"command": "printf updated > ../external/note", "timeout_seconds": 300}, "update"),
        reply("done"),
        invocation("write_file", {"path": str(note), "content": "bad"}, "blocked"),
        invocation("run_shell", {"command": "printf bad > ../external/note"}, "gated"),
        reply("denied"))
    rt = Runtime(tmp_path / "state", workspace=tmp_path / "work", mode="full-access", provider=provider,
                 handler=lambda *_: pytest.fail("unexpected approval"))
    sid = rt.store.create_session()["id"]
    with monkeypatch.context() as m:
        m.setattr("friday_agent.runtime.select_sandbox", lambda *_: pytest.fail("unexpected probe"))
        rt.prepare_workspace()
        assert rt.sandbox == "none"
        await rt.run_turn(sid, "write")
    assert sid not in rt._grants
    await rt.run_turn(sid, "again", mode="workspace-write", approval="never")
    events = rt.store.events(sid)
    results = [e["data"] for e in events if e["type"] == "tool/result"]
    assert [r["status"] for r in results] == ["completed"] * 4 + ["denied"] * 2
    assert results[2]["content"] == "ok" and note.read_text() == "updated"
    assert replay(events)["verified"]
    await rt.close()


async def test_child_reads_parent_configured_workspace_and_has_no_write_tools(tmp_path):
    provider = ScriptedProvider(
        invocation("read_file", {"path": "note.txt"}, "read"),
        invocation("write_file", {"path": "note.txt", "content": "changed"}, "write"),
        invocation("run_shell", {"command": "cat note.txt"}, "shell"),
        invocation("read_file", {"path": ".env"}, "credential"),
        reply("parent workspace"),
    )
    runtime = Runtime(tmp_path / "data", workspace=tmp_path / "custom", provider=provider,
                      mode="full-access", sandbox="none")
    parent = runtime.store.create_session()["id"]
    workspace = WorkspaceTools(runtime.workspace_for(parent), mode="full-access", sandbox="none")
    workspace.write_file("note.txt", "unique parent data")
    workspace.write_file(".env", "FIXTURE_VALUE=private-fixture")
    tools = AgentTools(workspace, runtime=runtime, sid=parent)
    assert all(tools.risk(name) == "blocked" for name in ("run_sandbox", "memory_read", "memory_write"))
    turn = SimpleNamespace(sid=parent, number=1)
    identity = tools.declaration_metadata("spawn_subagent", sid=parent, turn=1, step=1, call_id="child")
    status, content = await tools.execute_call(
        "spawn_subagent", '{"task":"Read note.txt","max_steps":5}',
        call={"call_id": "child", **identity}, turn=turn, step=1,
    )
    assert status == "completed"
    assert json.loads(content)["child_session_id"] == child_session_id(parent, 1, 1, "child")
    assert runtime.store.memory_mode(identity["child_session_id"]) == "read_only"
    results = [event["data"] for event in runtime.store.events(identity["child_session_id"])
               if event["type"] == "tool/result"]
    assert [data["status"] for data in results] == ["completed", "denied", "denied", "denied"]
    assert results[0]["content"] == workspace.read_file("note.txt") == "unique parent data"
    assert all(data["started_at"] is None for data in results[1:])
    assert "private-fixture" not in json.dumps(provider.requests)
    assert {entry["function"]["name"] for entry in provider.requests[0]["tools"]} == {
        "read_file", "list_dir", "read_spill",
    }


async def test_one_child_tool_step_still_has_a_final_answer(tmp_path):
    provider = ScriptedProvider(
        invocation("spawn_subagent", {"task": "Read note.txt", "max_steps": 1}, "child"),
        invocation("read_file", {"path": "note.txt"}, "read"),
        reply("child answer"), reply("parent answer"),
    )
    rt = Runtime(tmp_path / "data", workspace=tmp_path / "workspace", provider=provider)
    rt.prepare_workspace()
    (rt.workspace / "note.txt").write_text("child evidence")
    sid = rt.store.create_session()["id"]
    assert await rt.run_turn(sid, "delegate") == "completed"
    _, read, final, parent = provider.requests
    assert "read_file" in {tool["function"]["name"] for tool in read["tools"]}
    assert "tools" not in final and "child evidence" in str(final["messages"])
    assert "child answer" in str(parent["messages"])
    await rt.close()


async def test_spawn_batch_preserves_order_and_write_boundary():
    calls = [
        {"name": "spawn_subagent", "risk": "delegation", "child_session_id": "first"},
        {"name": "read_file", "risk": "read_only"},
        {"name": "spawn_subagent", "risk": "delegation", "child_session_id": "second"},
        {"name": "write_file", "risk": "workspace_write"},
        {"name": "spawn_subagent", "risk": "delegation", "child_session_id": "third"},
    ]

    async def execute(turn, step, call, *, grouped):
        assert grouped
        return call["name"]

    end = child_batch_end(calls, 0)
    assert end == 3
    assert await gather_children(None, 1, calls[:end], execute) == ["spawn_subagent", "read_file", "spawn_subagent"]


@pytest.mark.parametrize("mode", ["read-only", "workspace-write"])
async def test_external_read_grants_stay_in_one_session(tmp_path, mode):
    root = tmp_path / "project"
    root.mkdir()
    docs = tmp_path / "reference material"
    docs.mkdir()
    note = docs / "note"
    note.write_text("approved")
    (root / "guide").symlink_to(docs)
    other = tmp_path / "other"
    other.write_text("private")
    (docs / "escape").symlink_to(other)
    reviews = []

    async def confirm(name, arguments, reason):
        reviews.append(arguments.splitlines()[0])
        return len(reviews) == 1

    provider = ScriptedProvider(
        invocation("list_dir", {"path": "guide"}, "open"),
        invocation("read_file", {"path": "guide/note"}, "read"),
        invocation("run_shell", {"command": "cat 'guide/note'"}, "shell"),
        invocation("run_shell", {"command": "printf changed > guide/note"}, "write"),
        invocation("read_file", {"path": "guide/escape"}, "outside"),
        reply("done"),
        invocation("read_file", {"path": str(note)}, "again"), reply("done"),
        invocation("read_file", {"path": str(note)}, "other"), reply("done"),
        invocation("list_dir", {"path": "guide"}, "never"), reply("done"),
    )
    rt = Runtime(tmp_path / "data", workspace=root, provider=provider, mode=mode, handler=confirm)
    sid, second = [rt.store.create_session()["id"] for _ in range(2)]
    await rt.run_turn(sid, "read")
    await rt.run_turn(sid, "again")
    await rt.run_turn(second, "other")
    await rt.run_turn(second, "never", approval="never")
    results = [e["data"] for s in (sid, second) for e in rt.store.events(s) if e["type"] == "tool/result"]
    assert [r["status"] for r in results] == ["completed"] * 3 + ["error", "denied", "completed", "denied", "denied"]
    assert results[1]["content"] == results[2]["content"] == note.read_text() == "approved"
    assert reviews == [f'Read directory tree: "{docs}"', f'Read file: "{other}"', f'Read file: "{note}"']
    await rt.close()


async def test_shell_external_declared_paths_pipeline_and_spill(tmp_path):
    from friday_agent.replay import replay

    external = tmp_path / "large"
    external.write_text("你" * 70000 + "end")
    requests = []

    def confirm(name, arguments, reason):
        requests.append(arguments)
        return True

    provider = ScriptedProvider(
        invocation("run_shell", {"command": "file=large; cat ../$file", "read_paths": [str(external)]}, "large"),
        invocation("run_shell", {"command": "bash -c 'exit 17' | tail -3"}, "pipeline"),
        invocation("run_shell", {"command": "printf ok | cat"}, "ok"),
        reply("finished"),
    )
    rt = Runtime(tmp_path / "data", workspace=tmp_path / "project", provider=provider, handler=confirm)
    rt.spill_chars = 100000
    sid = rt.store.create_session()["id"]
    assert await rt.run_turn(sid, "inspect") == "completed"
    events = rt.store.events(sid)
    large, failed, ok = [e["data"] for e in events if e["type"] == "tool/result"]
    assert len(requests) == 1 and requests[0].startswith(f'Read file: "{external}"')
    assert large["status"] == "completed" and len(large["content"]) < 1500
    handle = json.loads(large["content"])["read_spill"]
    assert SpillStore(rt.root, sid).read(handle, 69999) == "你end"
    assert failed["status"] == "error" and "exit 17" in failed["content"]
    assert ok["status"] == "completed" and replay(events)["verified"]
    await rt.close()


def make_linked_checkout(repo, work):
    import subprocess

    work.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                    "commit", "-q", "--allow-empty", "-m", "fixture"], check=True)
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(work)], check=True)


@pytest.mark.parametrize("mode", ["read-only", "workspace-write"])
@pytest.mark.parametrize("git_command", [
    "cd 'team repo' && cd src && git log -1 --format=%s | head && git status --short",
    "git -C 'team repo' -C src log -1 --format=%s",
])
async def test_nested_worktree_and_symlink_approvals(tmp_path, mode, git_command):
    root = tmp_path / "projects"
    repo = tmp_path / "origin"
    work = root / "team repo"
    make_linked_checkout(repo, work)
    (work / "src").mkdir()
    reference = tmp_path / "external notes"
    reference.mkdir()
    note = reference / "intro"
    note.write_text("original")
    (work / "manual").symlink_to(reference)
    reviews = []

    def confirm(name, arguments, reason):
        reviews.append(arguments.splitlines()[0])
        return True

    listing = "cd 'team repo' && ls src && ls manual/ | head"
    provider = ScriptedProvider(
        invocation("run_shell", {"command": git_command}, "git"),
        invocation("run_shell", {"command": listing}, "list"),
        invocation("run_shell", {"command": "cd 'team repo'; echo changed > manual/intro"}, "write"),
        reply("done"),
        invocation("run_shell", {"command": git_command}, "deny-git"),
        invocation("run_shell", {"command": listing}, "deny-list"),
        reply("done"),
    )
    rt = Runtime(tmp_path / "data", workspace=root, provider=provider, mode=mode, handler=confirm)
    first, second = [rt.store.create_session()["id"] for _ in range(2)]
    await rt.run_turn(first, "inspect")
    await rt.run_turn(second, "inspect", approval="never")
    results = [e["data"] for sid in (first, second) for e in rt.store.events(sid) if e["type"] == "tool/result"]
    assert [r["status"] for r in results] == ["completed", "completed", "error", "denied", "denied"]
    assert results[0]["content"].startswith("fixture\n")
    assert results[1]["content"] == "intro\n"
    assert note.read_text() == "original"
    assert reviews == [f'Read directory tree: "{repo}/.git"', f'Read directory tree: "{reference}"']
    await rt.close()

    # Without host grants Git reports the same error as a missing repository.
    status, message = await shell(WorkspaceTools(root, mode=mode), git_command)
    assert status == "error" and "not a git repository" in message and "read_paths" in message


async def test_git_worktree_and_host_tool_request_approval(tmp_path, monkeypatch):
    repo, work = tmp_path / "repo", tmp_path / "checkout"
    make_linked_checkout(repo, work)
    helper = tmp_path / "example-helper"
    helper.write_text("#!/bin/sh\nprintf ok")
    helper.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    reviews = []

    def confirm(name, arguments, reason):
        reviews.append(arguments)
        return True

    provider = ScriptedProvider(
        invocation("run_shell", {"command": "git log -1 --format=%s | tail -1"}, "log"),
        invocation("run_shell", {"command": "example-helper"}, "helper"),
        reply("done"),
    )
    rt = Runtime(tmp_path / "data", workspace=work, provider=provider, handler=confirm, mode="read-only")
    sid = rt.store.create_session()["id"]
    await rt.run_turn(sid, "check project")
    results = [e["data"]["content"] for e in rt.store.events(sid) if e["type"] == "tool/result"]
    assert results == ["fixture\n", "ok"]
    assert reviews[0].startswith(f'Read directory tree: "{repo}/.git"')
    assert reviews[1].startswith(f'Read and execute: "{helper}"')
    await rt.close()


async def test_external_approval_rejects_retargeting_and_private_data(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    note, other = tmp_path / "note", tmp_path / "other"
    note.write_text("requested")
    other.write_text("not approved")
    link = root / "link"
    link.symlink_to(note)
    requests = []

    def confirm(name, arguments, reason):
        requests.append(arguments)
        link.unlink()
        link.symlink_to(other)
        return True

    provider = ScriptedProvider(
        invocation("read_file", {"path": "link"}, "changed"),
        invocation("read_file", {"path": "../data/sessions.sqlite3"}, "private"),
        reply("done"),
    )
    rt = Runtime(tmp_path / "data", workspace=root, provider=provider, handler=confirm)
    sid = rt.store.create_session()["id"]
    await rt.run_turn(sid, "review")
    results = [e["data"] for e in rt.store.events(sid) if e["type"] == "tool/result"]
    assert len(requests) == 1 and str(note) in requests[0]
    assert [result["status"] for result in results] == ["error", "denied"]
    assert "not approved" not in str(provider.requests)
    await rt.close()


@pytest.mark.parametrize("mode", ["read-only", "workspace-write"])
async def test_shell_reads_public_ca_bundle_without_home_access(tmp_path, mode):
    if not Path("/etc/ssl/certs/ca-certificates.crt").is_file():
        pytest.skip("No system CA bundle at the Debian path")
    workspace = WorkspaceTools(tmp_path / "work", mode=mode)
    command = """test -n "$HOME" && ! ls "$HOME" >/dev/null 2>&1 &&
        python3 -c 'import ssl; print(bool(ssl.create_default_context().get_ca_certs()))'"""
    assert await shell(workspace, command) == ("completed", "True\n")


def test_null_redirect_at_shell_boundaries_does_not_require_approval():
    for command in ("ls missing 2>/dev/null; echo done", "cat a 2>/dev/null|head",
                    "(ls 2>/dev/null)", "echo x >'/dev/null'&& echo y"):
        assert is_dangerous_command(command) is None
    for command in ("echo x >/dev/null-extra", "echo x >'/dev/null;other'", "ls 2>/dev/null; echo x >/tmp/log"):
        assert "outside the workspace" in is_dangerous_command(command)


def test_auto_probes_in_order_and_never_falls_back_to_unrestricted(monkeypatch):
    attempts = []

    def probe(backend):
        attempts.append(backend)
        if backend == "bubblewrap":
            raise PermissionError("uid map")

    monkeypatch.setattr(sandbox, "_probe", probe)
    backend, warning = sandbox.select_sandbox("auto")
    assert backend == "landlock" and "uid map" in warning
    assert attempts == ["bubblewrap", "landlock"]
    with pytest.raises(ValueError, match="SANDBOX_UNAVAILABLE"):
        sandbox.select_sandbox("bubblewrap")
    assert attempts[-1] == "bubblewrap"
    def broken(backend):
        raise OSError(backend)

    monkeypatch.setattr(sandbox, "_probe", broken)
    with pytest.raises(ValueError, match="SANDBOX_UNAVAILABLE.*bubblewrap.*landlock"):
        sandbox.select_sandbox("auto")
    assert sandbox.select_sandbox("none") == ("none", "")


@pytest.fixture
def mounted():
    try:
        sandbox.subprocess.run([*sandbox._BWRAP, "--ro-bind", "/", "/", "--", "/usr/bin/true"],
                               check=True, capture_output=True, timeout=5)
    except (OSError, sandbox.subprocess.SubprocessError) as exc:
        pytest.skip(f"Host Bubblewrap unavailable: {exc}")
    return sandbox.select_sandbox("bubblewrap")[0]


async def test_mounted_virtualenv_with_external_interpreter_alias(tmp_path, mounted):
    root = tmp_path / "work"
    interpreter = Path(sys.executable).resolve()
    (tmp_path / "current").symlink_to(interpreter.parent.parent)
    binary = root / "app/.venv/bin/python"
    binary.parent.mkdir(parents=True)
    binary.symlink_to(tmp_path / "current/bin" / interpreter.name)
    provider = ScriptedProvider(
        invocation("run_shell", {"command": "cd app && .venv/bin/python --version"}, "version"),
        reply("done"),
    )
    rt = Runtime(tmp_path / "state", workspace=root, provider=provider, mode="read-only",
                 sandbox=mounted, handler=lambda *_: True)
    sid = rt.store.create_session()["id"]
    await rt.run_turn(sid, "check interpreter")
    result, = [e["data"] for e in rt.store.events(sid) if e["type"] == "tool/result"]
    assert result["status"] == "completed" and result["content"].startswith("Python ")
    await rt.close()


async def test_mounted_link_chain_preserves_file_scope_and_rejects_retarget(tmp_path, mounted):
    root = tmp_path / "work"
    (root / "app").mkdir(parents=True)
    docs = tmp_path / "edition"
    docs.mkdir()
    (docs / "note").write_text("approved")
    (docs / "other").write_text("unapproved")
    alias = tmp_path / "current"
    alias.symlink_to("edition")
    (tmp_path / "manual").symlink_to("current")
    (root / "app/docs").symlink_to("../../manual")
    reviews = []

    def confirm(name, arguments, reason):
        reviews.append(arguments.splitlines()[0])
        if len(reviews) == 2:
            alias.unlink()
            alias.symlink_to(root)
        return True

    provider = ScriptedProvider(
        invocation("run_shell", {"command": "cd app && cat docs/note && file=other && ! test -f docs/$file"}, "read"),
        invocation("run_shell", {"command": "p=app/docs/note; cat $p", "read_paths": ["app/docs/note"]}, "explicit"),
        invocation("run_shell", {"command": "echo changed > app/docs/note"}, "write"),
        invocation("run_shell", {"command": "touch marker && cat app/docs/other"}, "retarget"),
        reply("done"),
    )
    rt = Runtime(tmp_path / "state", workspace=root, provider=provider, sandbox=mounted, handler=confirm)
    sid = rt.store.create_session()["id"]
    await rt.run_turn(sid, "read docs")
    read, explicit, write, retarget = [e["data"] for e in rt.store.events(sid) if e["type"] == "tool/result"]
    assert reviews == [f'Read file: "{docs}/note"', f'Read file: "{docs}/other"']
    assert read["content"] == explicit["content"] == "approved"
    assert write["status"] == "error" and (docs / "note").read_text() == "approved"
    assert "Link changed before launch" in retarget["content"] and not (root / "marker").exists()
    await rt.close()


async def test_mounted_metadata_read_grants_and_cleanup(tmp_path, mounted):
    from friday_agent.access import WorkspaceAccess

    root = tmp_path / "work"
    external = tmp_path / "outside"
    external.write_text("keep")
    mode = external.stat().st_mode
    access = WorkspaceAccess(root, tmp_path / "state")
    access.read[external] = external.stat()
    workspace = WorkspaceTools(root, sandbox=mounted, access=access)
    (root / "link").symlink_to(external)
    assert await shell(workspace, "cat link") == ("completed", "keep")
    assert await shell(workspace, "touch local && chmod 600 local && touch -t 202001010000 local", 300) == (
        "completed", "")
    assert (root / "local").stat().st_mode & 0o777 == 0o600
    for command in ("chmod 777 link", "echo x > link", "touch link"):
        status, output = await shell(workspace, command)
        assert status == "error" and json.loads(output)["kind"] == "COMMAND_FAILED"
    assert external.read_text() == "keep" and external.stat().st_mode == mode
    readonly = WorkspaceTools(root, sandbox=mounted, mode="read-only")
    assert (await shell(readonly, "chmod 777 local"))[0] == "error"
    assert (await shell(readonly, "touch new"))[0] == "error"
    assert (await shell(workspace, "echo ready > ready; sleep 30", 1))[0] == "timeout"
    assert (root / "ready").exists()
    job = asyncio.create_task(workspace.run_shell("echo go > started; sleep .5; touch orphan"))
    async with asyncio.timeout(3):
        while not (root / "started").exists():
            await asyncio.sleep(.01)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    await asyncio.sleep(.6)
    assert not (root / "orphan").exists()


@pytest.mark.parametrize("backend", ["landlock", "bubblewrap"])
async def test_external_write_grant_expires_after_one_command(tmp_path, backend, request):
    from friday_agent.replay import replay

    if backend == "bubblewrap":
        request.getfixturevalue("mounted")
    cache = tmp_path / "cache"
    cache.mkdir()
    other = tmp_path / "private"
    other.write_text("keep")
    (cache / "link").symlink_to(other)
    args = {"command": "printf ok > ../cache/item && ! (name=link; echo bad > ../cache/$name)",
            "write_paths": [str(cache)], "justification": "update cache"}
    reviews = []

    def confirm(name, arguments, reason):
        reviews.append(arguments)
        return True

    provider = ScriptedProvider(
        invocation("run_shell", args, "first"),
        invocation("run_shell", {"command": "mkdir ../cache/second"}, "second"),
        reply("done"), invocation("run_shell", args, "unattended"), reply("done"))
    rt = Runtime(tmp_path / "state", workspace=tmp_path / "work", provider=provider,
                 sandbox=backend, handler=confirm)
    sid = rt.store.create_session()["id"]
    await rt.run_turn(sid, "update")
    await rt.run_turn(sid, "again", approval="never")
    events = rt.store.events(sid)
    assert [e["data"]["status"] for e in events if e["type"] == "tool/result"] == [
        "completed", "error", "denied"]
    assert len(reviews) == 1 and str(cache) in reviews[0] and "update cache" in reviews[0]
    assert (cache / "item").read_text() == "ok" and not (cache / "second").exists()
    assert other.read_text() == "keep" and replay(events)["verified"]
    await rt.close()


async def test_external_write_grant_is_bound_to_directory_identity(tmp_path):
    from friday_agent.access import WorkspaceAccess

    root, state, cache = (tmp_path / name for name in ("work", "state", "cache"))
    for path in (root, state, cache):
        path.mkdir()
    (root / "link").symlink_to(cache)
    access = WorkspaceAccess(root, state)

    def swap(*_):
        cache.rename(tmp_path / "old")
        cache.mkdir()
        return True

    policy = Policy(access=access, handler=swap)
    args = {"command": "touch ../cache/item", "justification": "cache"}
    for path in (state, root, tmp_path, root / "link", tmp_path / "missing", "/proc"):
        assert not (await policy.authorize("run_shell", dict(args, write_paths=[str(path)]), "approval"))[0]
    args["write_paths"] = [str(cache)]
    assert not (await Policy("read-only", access=access, handler=swap).authorize("run_shell", args, "approval"))[0]
    allowed, grant = await policy.authorize("run_shell", args, "approval")
    assert allowed
    tools = WorkspaceTools(root, access=access)
    assert (await tools.execute("run_shell", json.dumps(args)))[0] == "denied"
    status, detail = await tools.execute("run_shell", json.dumps(args), grant=grant)
    assert status == "error" and "changed" in detail and not (cache / "item").exists()


def test_uv_run_uses_project_interpreter_not_friday_environment(tmp_path, monkeypatch):
    from friday_agent.access import _shell_paths

    root = tmp_path / "root"
    (root / "app/.venv/bin").mkdir(parents=True)
    (root / "app/.venv/bin/python").symlink_to("/usr/bin/python3")
    monkeypatch.setattr("shutil.which", lambda name: sys.executable if name == "python" else None)
    assert not list(_shell_paths(root, "cd app && uv run --locked python main.py"))


async def test_shell_distinguishes_startup_from_command_output(tmp_path):
    workspace = WorkspaceTools(tmp_path / "root", sandbox="landlock")
    status, content = await shell(workspace, "echo 'bwrap: from command'; exit 17")
    assert status == "error" and json.loads(content)["kind"] == "COMMAND_FAILED"
    workspace = WorkspaceTools(tmp_path / "root", sandbox="bubblewrap")
    from friday_agent.access import WorkspaceAccess

    workspace.access = WorkspaceAccess(workspace.root, tmp_path / "state")
    workspace.access.read[Path("/usr")] = Path("/usr").stat()
    status, content = await shell(workspace, "touch should-not-run")
    assert status == "error" and json.loads(content)["kind"] == "SANDBOX_START_FAILED"
    assert not (workspace.root / "should-not-run").exists()
