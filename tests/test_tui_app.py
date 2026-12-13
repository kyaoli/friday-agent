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
        pipe.send_text("/resume\r")
        await until(lambda: ui.task is None and ui.state.activity == "Completed")
        assert any(b.text == "resumed" for b in ui.state.blocks)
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
        for expected in ("full-access", "read-only", "workspace-write"):
            pipe.send_text("\x1b[Z")
            await until(lambda: ui.effective_mode == expected)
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

