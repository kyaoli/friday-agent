"""Offline action checks with local subprocesses and fixed test fixtures."""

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
    assert (await workspace.execute("write_file", '{"path":"linked.txt","content":"no"}'))[0] == "error"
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
    assert not (await full.authorize("run_shell", {"command": "rm -rf ./*"}, "approval"))[0]
    assert not (await full.authorize("read_file", {"path": ".aws/credentials"}, "read_only"))[0]
    assert not (await full.authorize(
        "run_shell", {"command": "printf ok > /tmp/note.txt"}, "approval"
    ))[0]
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
async def test_runtime_runs_routine_shell_and_declines_unapproved_destructive_removal(tmp_path, mode):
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
    assert [data["status"] for data in results] == ["completed", "completed", "denied", "denied"]
    assert all(data["started_at"] is None for data in results[2:])
    assert "private-fixture" not in json.dumps(provider.requests)
    assert not (runtime.workspace / "note.txt").exists()
    assert (runtime.workspace / "saved").is_dir()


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
