import asyncio
from contextlib import asynccontextmanager
import os

from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
import pytest

from friday_agent import cli
from friday_agent.runtime import Runtime
from friday_agent.tui.app import TuiController
from test_engine import ScriptedProvider, chunk, reply


async def until(check):
    async with asyncio.timeout(5):
        while not check():
            await asyncio.sleep(0.01)


@asynccontextmanager
async def running(tmp_path, provider=None, theme=None):
    ui = TuiController(output=DummyOutput(), theme=theme)
    rt = Runtime(tmp_path, provider=provider or ScriptedProvider(), handler=ui.confirm)
    with create_pipe_input() as pipe:
        ui.input = pipe
        task = asyncio.create_task(ui.run(rt, None, "workspace-write"))
        try:
            await until(lambda: task.done() or (ui.application and ui.application.is_running))
            if task.done():
                await task
            yield ui, rt, pipe
        finally:
            if not task.done():
                ui.exit()
            await asyncio.wait_for(task, 5)
            await rt.close()


async def command(ui, pipe, line):
    pipe.send_text(line + "\r")
    await until(lambda: ui.operation == line.split()[0] and ui.task is None)


async def test_keyboard_history_modal_and_cancel(tmp_path):
    gate = asyncio.Event()
    provider = ScriptedProvider([chunk({"content": "working"}), gate, *reply("done")])
    async with running(tmp_path, provider) as (ui, rt, pipe):
        pipe.send_text("/sta")
        await until(lambda: ui.editor.buffer.complete_state is not None)
        pipe.send_text("\r")
        await until(lambda: ui.editor.text == "/stats" and ui.editor.buffer.complete_state is None)
        pipe.send_bytes(b"\x03")
        await until(lambda: not ui.editor.text)
        pipe.send_text("first\x1b\rsecond\r")
        await until(lambda: ui.state.draft == "working")
        pipe.send_text("draft\r")
        await until(lambda: ui.editor.text == "draft")
        assert len(provider.requests) == 1

        for keys, answer in [("\x1b[200~y\x1b[201~\r", False), ("y", True), ("n", False), ("\t\r", True),
                             ("\x1b[D\r", False), ("\x1b[C\x1b[C\r", True)]:
            request = asyncio.create_task(ui.confirm("tool", {"path": "test"}, "review"))
            await until(lambda: ui.approval)
            pipe.send_text(keys)
            assert await asyncio.wait_for(request, 2) is answer
            assert ui.editor.text == "draft"
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                pending_task = asyncio.create_task(ui.confirm("old", "{}", "expired"))
                await until(lambda: ui.approval)
                old = ui.approval
                await pending_task
        next_task = asyncio.create_task(ui.confirm("new", "{}", "review"))
        await until(lambda: ui.approval)
        ui.decide(old, True)
        assert not next_task.done()
        pipe.send_text("\x1b")
        assert not await asyncio.wait_for(next_task, 2)
        pipe.send_bytes(b"\x03")
        await until(lambda: ui.task is None)
        assert rt.store.events(ui.state.sid)[-1]["data"]["status"] == "cancelled"
        assert ui.state.activity == "Cancelled"
        ui.editor.buffer.cursor_position = 0
        pipe.send_bytes(b"\x04")
        await until(lambda: ui.editor.text == "raft")
        pipe.send_bytes(b"\x03\x04")
        await until(lambda: ui.closing)
        path = tmp_path / "chat.history"
        assert path.stat().st_mode & 0o777 == 0o600
        assert list(ui.editor.buffer.history.load_history_strings()) == ["first\nsecond"]
    async with running(tmp_path) as (ui, _, pipe):
        pipe.send_bytes(b"\x1b[A")
        await until(lambda: ui.editor.text == "first\nsecond")
        pipe.send_text("\x03\x1b[200~multi\nline\x1b[201~")
        await until(lambda: ui.editor.text == "multi\nline")


async def test_commands_and_resume(tmp_path):
    async with running(tmp_path, ScriptedProvider([asyncio.Event()], reply("resumed"))) as (ui, rt, pipe):
        sid = ui.state.sid
        await command(ui, pipe, "/help")
        await command(ui, pipe, "/new")
        assert sid != ui.state.sid
        await command(ui, pipe, "/sessions")
        assert sid in str(ui.state.blocks[-1].rows)
        await command(ui, pipe, "/switch " + sid)
        await command(ui, pipe, "/mode read-only")
        assert ui.effective_mode == "read-only"
        await command(ui, pipe, "/compact")
        await command(ui, pipe, "/observe")
        assert "0" in ui.state.blocks[-1].text
        pipe.send_text("wait\r")
        await until(lambda: rt.provider.requests)
        pipe.send_bytes(b"\x03")
        await until(lambda: ui.task is None)
        await command(ui, pipe, "/new")
        pipe.send_text("/resume\r")
        await until(lambda: ui.editor.text == "/resume " and ui.editor.buffer.complete_state)
        assert sid in [c.text for c in ui.editor.buffer.complete_state.completions]
        pipe.send_text(sid + "\r")
        await until(lambda: ui.state.sid == sid and ui.task is None)
        assert ui.state.activity == "Cancelled" and len(rt.provider.requests) == 1
        pipe.send_text("/continue\r")
        await until(lambda: ui.task is None and ui.state.activity == "Completed")
        await command(ui, pipe, "/new")
        await command(ui, pipe, "/resume " + sid)
        assert any(b.text == "resumed" for b in ui.state.blocks)
        assert ui.state.activity == "Completed"
        pipe.send_text("/continue\r")
        await until(lambda: ui.task is None and "No interrupted task" in ui.feedback)
        assert all(b.title != "Request failed" for b in ui.state.blocks)
        assert len(rt.provider.requests) == 2
        for cmd in ("trace", "stats", "replay"):
            await command(ui, pipe, "/" + cmd)
            assert ui.state.blocks[-1].rows
        await command(ui, pipe, "/clear")
        assert not ui.state.blocks
        await command(ui, pipe, "/older")
        assert any(b.text == "resumed" for b in ui.state.blocks)
        child = rt.store.create_session(memory_mode="read_only")["id"]
        await command(ui, pipe, "/switch " + child)
        await command(ui, pipe, "/mode full-access")
        assert ui.effective_mode == "read-only"


@pytest.mark.parametrize("flags,term,in_tty,out_tty,tui", [
    ([], "xterm", True, True, True), (["chat"], "xterm", True, True, True),
    (["--theme", "light", "chat"], "xterm", True, True, True),
    (["chat", "--theme", "light"], "xterm", True, True, True),
    (["--plain", "chat"], "xterm", True, True, False), (["chat", "--plain"], "xterm", True, True, False),
    ([], "dumb", True, True, False), ([], "", True, True, False), ([], "xterm", True, False, False),
    ([], "xterm", False, True, False),
])
async def test_dispatch_selection(tmp_path, monkeypatch, flags, term, in_tty, out_tty, tui):
    monkeypatch.setenv("TERM", term)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: in_tty)
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: out_tty)
    monkeypatch.setattr("builtins.input", lambda _: "/quit")

    async def selected(self, rt, sid, mode):
        assert self.theme_flag == ("light" if "--theme" in flags else None)
        assert rt.policy.handler == self.confirm
        return 19
    monkeypatch.setattr(TuiController, "run", selected)
    assert await cli.dispatch(cli.parser().parse_args(["--data-dir", str(tmp_path), *flags])) == (19 if tui else 0)


async def test_real_pipes_offline(tmp_path):
    import sys
    env = dict(os.environ, FRIDAY_DATA_DIR=str(tmp_path), FRIDAY_API_KEY="", DEEPSEEK_API_KEY="", TERM="xterm")
    async def run(*args, stdin=b""):
        p = await asyncio.create_subprocess_exec(sys.executable, "-m", "friday_agent.cli", *args,
                                                 stdin=-1, stdout=-1, stderr=-1, env=env)
        out, err = await p.communicate(stdin)
        assert p.returncode == 0 and b"\x1b" not in out + err
        return out
    sid = (await run("new")).decode().strip()
    for args in (("trace", sid), ("stats", sid), ("replay", sid, "--check")):
        assert (await run(*args)).startswith(b"{")
    assert b"friday>" in await run(stdin=b"/quit\n")



@pytest.mark.parametrize("key", [b"\x03", b"\x04"])
async def test_active_approval_cancel_or_exit(tmp_path, key):
    from test_engine import tool
    request = chunk({"tool_calls": [tool(0, call_id="id", name="read_file", arguments='{"path":".env"}')]},
                    finish="tool_calls")
    async with running(tmp_path, ScriptedProvider([request])) as (ui, rt, pipe):
        pipe.send_text("read fixture\r")
        await until(lambda: ui.approval)
        sid = ui.state.sid
        pipe.send_bytes(key)
        await until(lambda: ui.task is None)
        assert ui.approval is None
        events = rt.store.events(sid)
        assert events[-1]["data"]["status"] == "cancelled"
        assert any(e["type"] == "tool/result" and e["data"]["synthetic"] for e in events)
        with rt.store.exclusive(sid):
            assert ui.state.activity == "Cancelled"


async def test_cancel_post_turn_observation_preserves_completion(tmp_path):
    observed = asyncio.Event()
    async with running(tmp_path, ScriptedProvider(reply("settled"))) as (ui, rt, pipe):
        async def observe(sid):
            observed.set()
            await asyncio.Event().wait()
        rt.observe = observe
        rt.observe_at_end = True
        pipe.send_text("go\r")
        await asyncio.wait_for(observed.wait(), 3)
        pipe.send_bytes(b"\x03")
        await until(lambda: ui.task is None)
        assert ui.state.activity == "Completed"
        assert rt.store.events(ui.state.sid)[-1]["data"]["status"] == "completed"


async def test_viewport_paging_detail_header_and_argument_completion(tmp_path):
    from friday_agent.tui.state import Block
    async with running(tmp_path) as (ui, _, pipe):
        for n in range(115):
            ui.add(Block("note", "Item", str(n)))
        await asyncio.sleep(0.12)
        pipe.send_bytes(b"\x1b[5~")
        await until(lambda: ui.scroll is not None)
        first = ui.scroll
        ui.add(Block("note", "Item", "new"))
        assert ui.scroll == first
        for _ in range(3):
            pipe.send_bytes(b"\x1b[6~")
        await until(lambda: ui.scroll is None)
        pipe.send_bytes(b"\x0f\x1bOQ")
        await until(lambda: ui.expanded and not ui.header)
        pipe.send_text("/mode read")
        await until(lambda: ui.editor.buffer.complete_state)
        pipe.send_text("\r")
        await until(lambda: ui.editor.text == "/mode read-only")


async def test_engine_tool_deadline_retires_prompt(tmp_path, monkeypatch):
    from functools import partial
    from friday_agent import runtime
    from test_engine import tool
    monkeypatch.setattr(runtime, "Engine", partial(runtime.Engine, tool_timeout=0.25))
    request = chunk({"tool_calls": [tool(0, call_id="id", name="read_file", arguments='{"path":".env"}')]},
                    finish="tool_calls")
    async with running(tmp_path, ScriptedProvider([request], reply("done"))) as (ui, rt, pipe):
        pipe.send_text("read fixture\r")
        await until(lambda: ui.approval)
        previous = ui.approval
        await until(lambda: ui.task is None)
        ui.decide(previous, True)
        assert previous.future.cancelled() and ui.approval is None
        result = next(e for e in rt.store.events(ui.state.sid) if e["type"] == "tool/result")
        assert result["data"]["status"] == "timeout" and result["data"]["started_at"] is None


async def test_live_completion_navigation_and_exact_submit(tmp_path):
    async with running(tmp_path) as (ui, _, pipe):
        b = ui.editor.buffer
        def choices():
            return [c.text for c in b.complete_state.completions] if b.complete_state else []
        pipe.send_text("/")
        await until(lambda: "/help" in choices() and "/theme" in choices())
        from prompt_toolkit.layout.menus import CompletionsMenuControl
        def menu_position():
            positions = ui.application.renderer.last_rendered_screen.visible_windows_to_write_positions
            return next((pos for win, pos in positions.items() if isinstance(win.content, CompletionsMenuControl)), None)
        await until(menu_position)
        editor = ui.application.renderer.last_rendered_screen.visible_windows_to_write_positions[ui.editor.window]
        assert menu_position().ypos == editor.ypos + editor.height + 1
        assert 1 <= menu_position().height <= 10
        pipe.send_text("mo")
        await until(lambda: choices() == ["/mode"])
        pipe.send_text("\t")
        await until(lambda: b.text == "/mode " and "full-access" in choices())
        pipe.send_text("\x1b[B")
        await until(lambda: b.complete_state and b.complete_state.current_completion)
        pipe.send_text("\x1b")
        await until(lambda: not b.complete_state and b.text == "/mode ")
        pipe.send_text("wrt")
        await until(lambda: choices() == ["workspace-write"])
        pipe.send_text("\r")
        await until(lambda: b.text == "/mode workspace-write")
        pipe.send_text("\x03/help\r")
        await until(lambda: ui.state.blocks and ui.state.blocks[-1].title == "Commands" and not b.text)


async def test_theme_switch_persistence_modes_and_guards(tmp_path, monkeypatch):
    import json
    monkeypatch.delenv("FRIDAY_THEME", raising=False)
    monkeypatch.setenv("COLORFGBG", "0;15")
    async with running(tmp_path, ScriptedProvider([asyncio.Event()])) as (ui, rt, pipe):
        assert ui.palette.name == "light" and ui.theme_choice == "auto"
        pipe.send_text("/theme ")
        await until(lambda: ui.editor.buffer.complete_state and
                    {c.text for c in ui.editor.buffer.complete_state.completions} == {"light", "dark", "auto", "toggle"})
        pipe.send_text("dark\r")
        await until(lambda: ui.palette.name == "dark" and not ui.task)
        pipe.send_text("/theme light\r")
        await until(lambda: ui.palette.name == "light" and not ui.task)
        pipe.send_text("\x1bOR")
        await until(lambda: ui.theme_choice == "dark")
        assert (tmp_path / "ui.json").stat().st_mode & 0o777 == 0o600
        assert json.loads((tmp_path / "ui.json").read_text()) == {"theme": "dark"}
        pipe.send_text("/mode full-access\r")
        await until(lambda: ui.approval)
        assert ui.effective_mode == "workspace-write"
        pipe.send_text("\r")
        await until(lambda: not ui.task)
        assert ui.effective_mode == "workspace-write"
        pipe.send_text("\x1b[Z")
        await until(lambda: ui.approval)
        pipe.send_text("y")
        await until(lambda: not ui.task and ui.effective_mode == "full-access")
        assert (ui.sandbox_label, ui.approval_label) == ("none", "off")
        pipe.send_text("/mode full-access\r")
        await until(lambda: not ui.task and ui.state.blocks[-1].text == "full-access")
        for expected in ("read-only", "workspace-write"):
            pipe.send_text("\x1b[Z")
            await until(lambda: not ui.task and ui.effective_mode == expected)
            assert ui.approval_label == "ask" and ui.sandbox_label != "none"
        pipe.send_text("wait\r")
        await until(lambda: rt.provider.requests)
        pipe.send_text("\x1b[Z")
        await until(lambda: "busy" in ui.feedback)
        assert ui.mode == "workspace-write"
        pipe.send_text("\x03")
        await until(lambda: not ui.task)
        child = rt.store.create_session(memory_mode="read_only")["id"]
        await command(ui, pipe, "/switch " + child)
        pipe.send_text("\x1b[Z")
        await until(lambda: "Child" in ui.feedback)
        assert ui.effective_mode == "read-only" and ui.mode == "workspace-write"
    async with running(tmp_path) as (ui, _, pipe):
        assert ui.theme_choice == "dark"
        pipe.send_bytes(b"\x14")
        await until(lambda: ui.theme_choice == "light")



async def test_wheel_preserves_draft_and_scrolls_pending_approval(tmp_path):
    from friday_agent.tui.state import Block

    async with running(tmp_path, ScriptedProvider(reply("done"))) as (ui, _, pipe):
        pipe.send_text("previous prompt\r")
        await until(lambda: ui.state.activity == "Completed" and ui.task is None)
        for n in range(50):
            ui.add(Block("note", "Item", str(n)))
        pipe.send_text("draft")
        await until(lambda: ui.editor.text == "draft")
        await asyncio.sleep(0.12)
        up = b"\x1b[<64;4;38M"
        down = b"\x1b[<65;4;38M"
        pipe.send_bytes(up)
        await until(lambda: ui.scroll is not None)
        first = ui.scroll
        pipe.send_bytes(up * 2)
        await until(lambda: ui.scroll == first - 6)
        assert ui.editor.text == "draft"
        request = asyncio.create_task(ui.confirm("tool", "argument\n" * 25, "review"))
        await until(lambda: ui.approval and ui.modal.render_info)
        pipe.send_bytes(down)
        await until(lambda: ui.modal_scroll == 3)
        assert ui.scroll == first - 6 and not ui.approval.allow
        pipe.send_text("n")
        assert not await request
        await until(lambda: ui.modal not in ui.application.layout.visible_windows)
        pipe.send_bytes(down * 3)
        await until(lambda: ui.scroll is None)
        assert ui.editor.text == "draft"
        pipe.send_bytes(b"\x1b[A")
        await until(lambda: ui.editor.text == "previous prompt")


async def test_drag_to_copy_visible_text(tmp_path, monkeypatch):
    from base64 import b64decode
    from friday_agent.tui.state import Block

    async with running(tmp_path) as (ui, _, pipe):
        writes = []
        monkeypatch.setattr(ui.application.output, "write_raw", writes.append)
        ui.add(Block("note", "Example", "前中文\nabc后"))
        pipe.send_text("draft")
        await until(lambda: ui.editor.text == "draft")
        await asyncio.sleep(0.12)
        pipe.send_bytes(b"\x1b[<0;3;3M\x1b[<0;3;3m")
        pipe.send_bytes(b"\x1b[<0;3;4M\x1b[<32;3;3M")
        await until(lambda: "reverse" in ui.application.renderer.last_rendered_screen.data_buffer[2][2].style)
        assert not writes
        pipe.send_bytes(b"\x1b[<0;3;3m")
        await until(lambda: writes)
        assert len(writes) == 1 and writes[0].startswith("\x1b]52;c;") and writes[0].endswith("\x07")
        assert b64decode(writes[0][7:-1]).decode() == "中文\nabc"
        assert ui.editor.text == "draft"


@pytest.mark.parametrize("cmd", ["/resume", "/switch"])
async def test_session_completion_previews(tmp_path, cmd, monkeypatch):
    from prompt_toolkit.data_structures import Size

    async with running(tmp_path) as (ui, rt, pipe):
        sid = rt.store.create_session()["id"]
        rt.store.append_many(sid, [
            ("user/message", {"source": "host", "content": "internal"}),
            ("user/message", {"content": "检查滚轮\n  \x1b[31m复制\x1b[0m"}),
            ("user/message", {"content": "好的"}),
        ])
        await command(ui, pipe, "/new")
        empty = ui.state.sid
        if cmd == "/switch":
            monkeypatch.setattr(ui.application.output, "get_size", lambda: Size(rows=24, columns=50))
        pipe.send_text(cmd + " ")
        await until(lambda: ui.editor.buffer.complete_state and ui.editor.buffer.complete_state.completions)
        choices = {c.text: c for c in ui.editor.buffer.complete_state.completions}
        assert choices[sid].display_meta_text == "检查滚轮 复制"
        assert choices[empty].display_meta_text == "Empty session"
        assert choices[sid].display_text == (sid if cmd == "/resume" else sid[:10] + "…")
        pipe.send_text(sid[:10] + "\t")
        await until(lambda: ui.editor.text == cmd + " " + sid)
        pipe.send_text("\r")
        await until(lambda: ui.state.sid == sid and ui.task is None)
        assert not rt.provider.requests


async def test_background_title_search_and_reopen(tmp_path, monkeypatch):
    import json
    from friday_agent.replay import replay

    monkeypatch.setenv("FRIDAY_AUTO_TITLE", "1")
    gate = asyncio.Event()
    provider = ScriptedProvider(reply("打开鼠标事件"), [gate, *reply('{"title":"终端滚轮支持"}')], reply("完成"))
    async with running(tmp_path, provider) as (ui, rt, pipe):
        sid = ui.state.sid
        pipe.send_text("怎么翻历史消息？\r")
        await until(lambda: ui.task is None and len(provider.requests) == 2)
        request = provider.requests[1]
        assert "tools" not in request and request["max_tokens"] == 96
        assert json.loads(request["messages"][1]["content"]) == {
            "question": "怎么翻历史消息？", "answer": "打开鼠标事件"}
        before = rt.store.events(sid)
        await command(ui, pipe, "/new")
        other = ui.state.sid
        gate.set()
        await until(lambda: ui.sessions[sid].title == "终端滚轮支持")
        assert ui.state.sid == other and not ui.sessions[other].title
        assert rt.store.events(sid) == before and replay(before)["verified"]
        pipe.send_text("/resume 滚轮")
        await until(lambda: ui.editor.buffer.complete_state and ui.editor.buffer.complete_state.completions)
        choice = ui.editor.buffer.complete_state.completions[0]
        assert choice.text == sid and choice.display_text == "终端滚轮支持"
        pipe.send_text("\r")
        await until(lambda: ui.state.sid == sid and ui.task is None)
        pipe.send_text("再试试\r")
        await until(lambda: len(provider.requests) == 3 and ui.task is None)
    async with running(tmp_path) as (ui, rt, pipe):
        await command(ui, pipe, "/switch 终端滚轮支持")
        assert ui.state.sid == sid and not rt.provider.requests
    assert len(provider.requests) == 3


async def test_title_failure_uses_local_name_once(tmp_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_AUTO_TITLE", "1")
    provider = ScriptedProvider(reply("answer"), [TimeoutError()], reply("next"))
    async with running(tmp_path, provider) as (ui, rt, pipe):
        sid = ui.state.sid
        pipe.send_text("检查权限？具体看日志\r")
        await until(lambda: len(provider.requests) >= 2 and not ui.title_tasks)
        assert ui.sessions[sid].title == "检查权限"
        pipe.send_text("继续\r")
        await until(lambda: len(provider.requests) >= 3 and ui.task is None)
        assert ui.state.activity == "Completed"
        assert len(provider.requests) == 3 and ui.sessions[sid].title == "检查权限"


async def test_duplicate_titles_require_selection(tmp_path):
    async with running(tmp_path) as (ui, rt, pipe):
        ids = [rt.store.create_session()["id"] for _ in range(2)]
        for sid in ids:
            rt.store.save_title(sid, "相同主题")
        await command(ui, pipe, "/sessions")
        original = ui.state.sid
        await command(ui, pipe, "/resume 相同主题")
        assert ui.state.sid == original and "Multiple sessions" in ui.state.blocks[-1].text
        pipe.send_text("/resume 主题")
        await until(lambda: ui.editor.buffer.complete_state and len(ui.editor.buffer.complete_state.completions) == 2)
        pipe.send_bytes(b"\x1b[B\x1b[B\r")
        await until(lambda: ui.state.sid == ids[0] and ui.task is None)
        assert not rt.provider.requests


@pytest.mark.parametrize("answer,expected", [("y", "completed"), ("n", "denied")])
async def test_external_symlink_requires_visible_approval(tmp_path, answer, expected):
    from test_engine import tool
    outside = tmp_path / "notes.txt"
    outside.write_text("external contents")
    request = chunk({"tool_calls": [tool(0, call_id="link", name="read_file", arguments='{"path":"notes"}')]},
                    finish="tool_calls")
    async with running(tmp_path / "data", ScriptedProvider([request], reply("done"))) as (ui, rt, pipe):
        sid = ui.state.sid
        workspace = rt.workspace_for(sid)
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "notes").symlink_to(outside)
        pipe.send_text("read notes\r")
        await until(lambda: ui.approval)
        assert str(outside) in ui.approval.arguments and not ui.approval.allow
        pipe.send_text(answer)
        await until(lambda: ui.task is None)
        result = next(e["data"] for e in rt.store.events(sid) if e["type"] == "tool/result")
        assert result["status"] == expected
        assert ("external contents" in result["content"]) == (answer == "y")


async def test_workspace_survives_new_switch_and_legacy_history(tmp_path):
    async with running(tmp_path) as (ui, rt, pipe):
        first = ui.state.sid
        legacy = rt.root / "workspaces" / first
        legacy.mkdir(parents=True)
        rt.store.append_many(first, [("turn/start", {"turn": 1}), ("user/message", {"turn": 1, "content": "old"}),
                                     ("turn/end", {"turn": 1, "status": "failed"})])
        await command(ui, pipe, "/new")
        assert ui.state.sid != first
        await command(ui, pipe, "/workspace")
        rows = dict(ui.state.blocks[-1].rows)
        assert rows == {"Path": str(rt.workspace), "Source": rt.workspace_source, "Mode": "workspace-write"}
        assert not (legacy.parent / ui.state.sid).exists()
        await command(ui, pipe, "/switch " + first)
        assert ui.state.blocks[-1].title == "Workspace changed"
        assert str(legacy) in ui.state.blocks[-1].text
        await command(ui, pipe, "/workspace")
        assert dict(ui.state.blocks[-1].rows) == rows
        assert not rt.provider.requests


async def test_live_worker_inspection_approval_and_interruption(tmp_path):
    from test_engine import tool

    class TeamProvider:
        model = "test"

        async def stream(self, request):
            def invoke(name, args):
                call = tool(0, call_id=name, name=name, arguments=args)
                return [chunk({"tool_calls": [call]}, finish="tool_calls")]

            messages = request["messages"]
            tools = [m for m in messages if m["role"] == "tool"]
            if any("inspect fixture" in m.get("content", "") for m in messages if m["role"] == "user"):
                if tools:
                    await asyncio.Event().wait()
                response = invoke("read_file", '{"path":".env"}')
            elif not tools:
                response = invoke("spawn_subagent", '{"name":"helper","task":"inspect fixture"}')
            elif len(tools) == 1:
                response = invoke("wait_agent", '{"target":"helper"}')
            else:
                response = reply("Done")
            for item in response:
                yield item

    async with running(tmp_path, TeamProvider()) as (ui, rt, pipe):
        def screen():
            rows = ui.application.renderer.last_rendered_screen.data_buffer
            return "\n".join("".join(row[x].char for x in sorted(row)) for _, row in sorted(rows.items()))

        sid = ui.state.sid
        pipe.send_text("delegate\r")
        await until(lambda: ui.approval and "[helper]" in screen())
        pipe.send_text("n")
        await until(lambda: "● helper" in screen())
        pipe.send_text("/agents\r")
        await until(lambda: any(b.title == "Agents · snapshot" for b in ui.state.blocks))
        pipe.send_text("/agent\r")
        await until(lambda: ui.editor.buffer.complete_state and
                    any(c.text == "helper" for c in ui.editor.buffer.complete_state.completions))
        pipe.send_text("helper\r")
        await until(lambda: ui.inspecting and "inspect fixture" in screen() and "denied" in screen())
        child = ui.inspecting.sid
        assert ui.state.sid == sid and child != sid and ui.task
        pipe.send_bytes(b"\x1b")
        await until(lambda: not ui.inspecting)
        pipe.send_text("/stop helper\r")
        await until(lambda: not ui.task and not ui.agent_command)
        assert ui.state.sid == sid and ui.state.activity == "Completed"
        assert any(e["type"] == "turn/end" and e["data"]["status"] == "cancelled"
                   for e in rt.store.events(child))
        assert any(b.title == "helper · cancelled" for b in ui.state.blocks)
        await command(ui, pipe, "/switch " + child)
        pipe.send_text("retry\r")
        await until(lambda: "history only" in ui.feedback)
        assert ui.editor.text == "retry" and not ui.task
