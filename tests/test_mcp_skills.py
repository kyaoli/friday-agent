import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import socket
import sys

import httpx
import pytest

from friday_agent.engine import Engine
from friday_agent.mcp_client import function_name
from friday_agent.policy import Policy
from friday_agent.projections import stats, trajectory
from friday_agent.skills import SkillLibrary
from friday_agent.store import Store
from friday_agent.tools import WorkspaceTools
from friday_agent.tools import AgentTools

from test_engine import ScriptedProvider, chunk, reply, tool


PEER = str(Path(__file__).with_name("fixtures") / "mcp_peer.py")
STDIO = {"command": sys.executable, "args": [PEER]}


def configure(tmp_path, monkeypatch, **servers):
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"mcpServers": servers}))
    monkeypatch.setenv("FRIDAY_MCP_CONFIG", str(path))
    return AgentTools(WorkspaceTools(tmp_path / "workspace"))


def invoke(name, arguments):
    return [chunk({"tool_calls": [tool(0, call_id="one", name=name, arguments=json.dumps(arguments))]}),
            chunk(finish="tool_calls")]


@asynccontextmanager
async def http_peer():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        proc = await asyncio.create_subprocess_exec(
            sys.executable, PEER, str(sock.fileno()), pass_fds=(sock.fileno(),),
        )
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
        try:
            async with asyncio.timeout(10), httpx.AsyncClient() as client:
                assert (await client.get(url)).status_code == 401
            yield url
        finally:
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()


async def test_both_transports_use_distinct_names_and_keep_anchors(tmp_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_TEST_HEADER", "test-header")
    async with http_peer() as url:
        tools = configure(tmp_path, monkeypatch,
                          local=STDIO,
                          http={"url": url, "headers_env": {"Authorization": "FRIDAY_TEST_HEADER"},
                                "read_only_tools": ["search", "read"]})
        async with tools.connected() as records:
            for alias in ["local", "http"]:
                record = next(r for r in records if r["server"] == alias)
                assert record["status"] == "completed"
                assert set(record["tools"]) == {f"mcp__{alias}__{t}" for t in ("read", "search", "disconnect")}
                search = f"mcp__{alias}__search"
                assert tools.mcp_risks[search] == ("read_only" if alias == "http" else "approval")
                status, value = await tools.execute(search, json.dumps({"query": alias}))
                assert status == "completed" and json.loads(value) == {"source_id": "doc1"}
            # The same remote names address different server instances.
            for alias in ["local", "http"]:
                status, value = await tools.execute(f"mcp__{alias}__read", '{"source_id":"doc1"}')
                assert status == "completed" and json.loads(value) == {"content": alias}
            assert tools.mcp_risks["mcp__local__read"] == "approval"  # readOnlyHint is advisory
            assert "test-header" not in str((records, tools.schemas))
        assert all(not schema["function"]["name"].startswith("mcp__") for schema in tools.schemas)


async def test_disconnect_and_discovery_failure_in_persisted_trace(tmp_path, monkeypatch):
    tools = configure(tmp_path, monkeypatch, down={"command": str(tmp_path / "absent")},
                      peer={**STDIO, "read_only_tools": ["disconnect"]})
    provider = ScriptedProvider(invoke("mcp__peer__disconnect", {}), reply("reported"))
    store = Store(tmp_path / "sessions.sqlite3")
    sid = store.create_session()["id"]
    with store.exclusive(sid):
        assert await Engine(store, provider, tools).run(sid, "check peer") == "completed"
    events = store.events(sid)
    records = {e["data"]["server"]: e["data"] for e in events if e["type"] == "mcp/discovery"}
    assert records["down"]["status"] == "error" and "discovery failed" in records["down"]["error"]
    assert records["peer"]["status"] == "completed"
    assert str(tmp_path / "absent") not in json.dumps(events)
    trace = trajectory(events)["turns"][0]
    call, = trace["steps"][0]["tools"]
    assert call["name"] == "mcp__peer__disconnect" and call["status"] == "error"
    assert "disconnected" in call["result"]["data"]["content"]
    assert "unknown" in provider.requests[1]["messages"][-1]["content"]
    totals = stats(events)
    assert totals["tool_calls"] == totals["mcp_calls"] == totals["mcp_failures"] == 1
    assert totals["mcp_discoveries"] == 2 and totals["mcp_discovery_errors"] == 1


async def test_mcp_calls_require_fresh_inline_approval_and_handle_callback_failure(tmp_path, monkeypatch):
    tools = configure(tmp_path, monkeypatch, peer=STDIO)
    name = "mcp__peer__search"
    arguments = {"query": "offline"}
    provider = ScriptedProvider(*(invoke(name, arguments) for _ in range(3)), reply("reported"))
    store = Store(tmp_path / "sessions.sqlite3")
    sid = store.create_session()["id"]
    confirmations = []

    def confirm(tool_name, raw_arguments, reason):
        confirmations.append((tool_name, json.loads(raw_arguments), reason))
        if len(confirmations) == 2:
            raise RuntimeError("fixture-private")
        return len(confirmations) == 1

    with store.exclusive(sid):
        engine = Engine(store, provider, tools, policy=Policy(handler=confirm))
        assert await engine.run(sid, "Search the same fixture three times.") == "completed"
    events = store.events(sid)
    declarations = [e["data"] for e in events if e["type"] == "tool/call"]
    assert len(declarations) == 3
    assert all(set(data) == {"turn", "step", "call_id", "name", "arguments", "risk"} for data in declarations)
    results = [e["data"] for e in events if e["type"] == "tool/result"]
    assert [data["status"] for data in results] == ["completed", "denied", "denied"]
    assert results[1]["content"] == "Tool authorization failed."
    assert results[1]["started_at"] is results[2]["started_at"] is None
    assert confirmations == [(name, arguments, "This tool can change state outside the workspace.")] * 3
    assert "fixture-private" not in json.dumps(events)


async def test_skill_catalog_then_tool_result_and_cold_trace(tmp_path, monkeypatch):
    tools = configure(tmp_path, monkeypatch)
    skill = "source-evidence"
    body = tools.skills.load(skill)
    provider = ScriptedProvider(invoke("load_skill", {"name": skill}), reply("done"))
    store = Store(tmp_path / "session.db")
    sid = store.create_session()["id"]
    with store.exclusive(sid):
        assert await Engine(store, provider, tools).run(sid, "read sources") == "completed"
    assert len(tools.skills.metadata) in {2, 3}
    first = json.dumps(provider.requests[0], ensure_ascii=False)
    for name, description in tools.skills.metadata.items():
        assert name in first and description in first
    assert "# 文档检索与补读" not in first
    assert provider.requests[1]["messages"][-1]["content"] == body
    call, = trajectory(Store(store.path).events(sid))["turns"][0]["steps"][0]["tools"]
    assert call["name"] == "load_skill" and call["result"]["data"]["content"] == body
    assert stats(store.events(sid))["skill_loads"] == 1
    assert (await tools.execute("load_skill", '{"name":"../../etc/passwd"}'))[0] == "error"


def test_skill_discovery_does_not_cache_document_body(tmp_path):
    folder = tmp_path / "example"
    folder.mkdir()
    path = folder / "SKILL.md"
    header = "---\nname: example\ndescription: >\n  skill with\n  multiple lines\n---\n"
    path.write_text(header + "first")
    skills = SkillLibrary(tmp_path)
    assert skills.metadata == {"example": "skill with multiple lines"}
    path.write_text(header + "second")
    assert skills.load("example") == header + "second"
    path.unlink()
    with pytest.raises(ValueError, match="unavailable"):
        skills.load("example")


def test_provider_names_handle_nonportable_and_long_remote_names():
    assert function_name("a", "read") == "mcp__a__read"
    assert function_name("a", "raw.tool") != function_name("a", "raw_tool")
    assert len(function_name("long_alias", "z" * 100)) == 64




async def test_invalid_config_report_is_sanitized(tmp_path, monkeypatch):
    tools = configure(tmp_path, monkeypatch, bad={"url": "https://x?token=fixture-private"})
    async with tools.connected() as records:
        assert records[0]["status"] == "error" and not records[0]["tools"]
        assert "fixture-private" not in str(records)
    (tmp_path / "servers.json").write_text("{")
    async with tools.connected() as records:
        assert records[0]["status"] == "error" and "mcpServers" in records[0]["error"]


async def test_workspace_install_rescans_scoped_skills_and_isolates_bad_headers(tmp_path):
    workspace = WorkspaceTools(tmp_path / "project")
    root = workspace.root / ".friday" / "skills"
    assert "brief" not in AgentTools(workspace).skills.metadata
    for folder in ("@publisher/brief", "broken"):
        (root / folder).mkdir(parents=True)
    (root / "broken/SKILL.md").write_text("---\nmetadata: author: invalid\n---\n")
    body = "---\nname: brief\ndescription: Summarize news\n---\nRead the feed."
    (root / "@publisher/brief/SKILL.md").write_text(body)
    outside = tmp_path / "external/task"
    outside.mkdir(parents=True)
    (outside / "SKILL.md").write_text(body.replace("brief", "untrusted"))
    (root / "@link").symlink_to(outside.parent, target_is_directory=True)
    tools = AgentTools(workspace)
    assert "Skipped broken/SKILL.md" in tools.skill_catalog
    assert "untrusted" not in tools.skills.metadata
    assert await tools.execute("load_skill", '{"name":"brief"}') == ("completed", body)
