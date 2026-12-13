import asyncio
import json

import pytest

from friday_agent.tools import LIMIT, WorkspaceTools


@pytest.fixture
def workspace(tmp_path):
    return WorkspaceTools(tmp_path / "session")


async def test_files_and_shell_pipeline(workspace):
    assert json.loads(workspace.list_dir()) == []
    workspace.write_file("sub/lines.txt", "first\nsecond\n")
    assert workspace.read_file("sub/lines.txt") == "first\nsecond\n"
    assert json.loads(workspace.list_dir()) == ["sub"]
    assert await workspace.run_shell('cat "sub/lines.txt" | head -n 1 | wc -l') == "1\n"
    assert await workspace.run_shell("ls sub") == "lines.txt\n"
    workspace.write_file("sub/lines.txt", "updated")
    assert workspace.read_file("sub/lines.txt") == "updated"


@pytest.mark.parametrize("path", ["../outside", "/etc/passwd", "sub/../../outside", "escape/private", "link"])
async def test_tools_refuse_external_paths(workspace, tmp_path, path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private").write_text("untouched")
    (workspace.root / "escape").symlink_to(outside, target_is_directory=True)
    (workspace.root / "link").symlink_to(outside / "private")
    for name, args in [
        ("read_file", {"path": path}), ("write_file", {"path": path, "content": "changed"}),
    ]:
        status, _ = await workspace.execute(name, json.dumps(args))
        assert status == "error"
    assert (outside / "private").read_text() == "untouched"




async def test_timeout_and_dollar_literals(workspace, monkeypatch):
    monkeypatch.setenv("PRIVATE_VARIABLE", "unrelated-test-value")
    assert await workspace.run_shell('echo "$PRIVATE_VARIABLE"') == "\n"
    assert (await workspace.execute("run_shell", '{"command":"sleep 1","timeout_seconds":0.05}'))[0] == "timeout"


async def test_shell_cancel_reaps_child(workspace):
    task = asyncio.create_task(workspace.run_shell("sleep 4 | cat"))
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)


async def test_invalid_and_large_inputs(workspace):
    assert (await workspace.execute("no_such_tool", "{}"))[0] == "error"
    for data in ("[]", "{", '{"path": 7}', '{"path":"file","extra":true}'):
        assert (await workspace.execute("read_file", data))[0] == "error"
    with pytest.raises(ValueError):
        workspace.write_file("large", "a" * (LIMIT + 1))
    (workspace.root / "large").write_bytes(b"x" * (LIMIT + 1))
    with pytest.raises(ValueError):
        workspace.read_file("large")


async def test_line_ranges_are_inclusive_and_bounded(workspace):
    path = workspace.root / "source"
    path.write_bytes("一\r\n二\r\n三\n".encode() + b"x" * LIMIT)
    args = {"path": "source", "start_line": 2, "end_line": 3}
    assert await workspace.execute("read_file", json.dumps(args)) == ("completed", "二\r\n三\n")
    assert workspace.read_file("source", end_line=1) == "一\r\n"
    assert workspace.read_file("source", start_line=4) == "x" * LIMIT
    assert workspace.read_file("source", start_line=5) == ""
    for start, end in [(0, 3), (True, 1), (2, 1), (1, 4)]:
        with pytest.raises(ValueError):
            workspace.read_file("source", start, end)


async def test_compare_paths_preserves_direction_and_bytes(tmp_path):
    from friday_agent.tools import AgentTools

    tools = AgentTools(tmp_path, mode="read-only")
    for name, body in {"base/x": b"old", "base/sub/text": b"a\r\n", "base/common": b"\xff",
                       "next/y": b"new", "next/sub/text": b"a\n", "next/common": b"\xff"}.items():
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(body)
    assert tools.risk("compare_paths") == "read_only"
    state, result = await tools.execute("compare_paths", '{"baseline":"base","target":"next"}')
    assert state == "completed"
    assert json.loads(result) == dict(baseline="base", target="next", added=["y"], removed=["x"],
                                      changed=["sub/text"], unchanged=["common"])
    assert json.loads(tools.workspace.compare_paths("next", "base"))["removed"] == ["y"]
    assert json.loads(tools.workspace.compare_paths("base/common", "next/common"))["unchanged"] == ["."]


async def test_compare_fails_closed_without_partial_results(workspace, tmp_path):
    inside = workspace.root / "inside"
    inside.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("external")
    link = inside / "link"
    link.symlink_to(outside)
    for name in ("inside", "inside/link", "../outside", str(outside), "missing"):
        assert (await workspace.execute("compare_paths", json.dumps(dict(baseline=name, target=name))))[0] == "error"
    link.unlink()
    link.hardlink_to(outside)
    with pytest.raises(ValueError, match="single-link"):
        workspace.compare_paths("inside", ".")
    link.unlink()
    (inside / ".env").write_text("private")
    with pytest.raises(ValueError, match="credential"):
        workspace.compare_paths("inside", ".")
    (inside / ".env").unlink()
    with link.open("wb") as file:
        file.truncate((8 << 20) + 1)
    with pytest.raises(ValueError, match="8 MiB"):
        workspace.compare_paths("inside", "inside")
    link.unlink()
    for i in range(350):
        (inside / (str(i) + "x" * 200)).touch()
    with pytest.raises(ValueError, match="64 KiB"):
        workspace.compare_paths("inside", "inside")
