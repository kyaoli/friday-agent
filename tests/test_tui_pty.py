"""Exercise the actual CLI terminal lifecycle with an entirely local scripted model."""

import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import time

import pytest

from friday_agent.replay import read_session_events, replay
from friday_agent.store import Store

pty = pytest.importorskip("pty")
termios = pytest.importorskip("termios")
fcntl = pytest.importorskip("fcntl")

DRIVER = """
import asyncio
from friday_agent import cli
from friday_agent.runtime import Runtime
from test_engine import ScriptedProvider, chunk, reply, tool
provider = ScriptedProvider(
    [chunk({"tool_calls": [tool(0, call_id="call1", name="read_file", arguments='{"path":".env"}')]},
           finish="tool_calls")],
    reply("Approved response"),
    [chunk({"content":"Waiting for cancellation"}), asyncio.Event()],
    reply("Earlier message" + "\\n\\nline" * 45 + "\\n\\nLease reacquired"),
)
cli.Runtime = lambda *args, **kw: Runtime(*args, **kw, provider=provider)
cli.main()
"""


def test_terminal_resize_approval_cancellation_replay_and_restore(tmp_path):
    master, slave = pty.openpty()
    saved = termios.tcgetattr(slave)
    def resize(rows, cols):
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    resize(24, 80)
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / ".env").write_text("fixture contents")
    env = dict(os.environ, PROMPT_TOOLKIT_COLOR_DEPTH="DEPTH_24_BIT", NO_COLOR="", TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", COLORFGBG="0;15", FRIDAY_THEME="auto",
               PYTHONPATH=str(Path(__file__).parent), FRIDAY_OBSERVER="0")
    p = subprocess.Popen([sys.executable, "-c", DRIVER, "--data-dir", str(tmp_path),
                          "--workspace", str(workspace)], stdin=slave, stdout=slave, stderr=slave, env=env)
    received = bytearray()
    def wait_for(predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            assert p.poll() is None and time.monotonic() < deadline, bytes(received[-4000:])
            if select.select([master], [], [], 0.05)[0]:
                received.extend(os.read(master, 65536))
    try:
        wait_for(lambda: b"FRIDAY" in received)
        assert not termios.tcgetattr(slave)[3] & termios.ECHO
        wait_for(lambda: b"38;2;139;53;184" in received)
        os.write(master, b"/mo")
        wait_for(lambda: b"Show or change tool permissions" in received)
        os.write(master, b"\x03\x1bOR")
        wait_for(lambda: (tmp_path / "ui.json").exists())
        wait_for(lambda: b"38;2;192;132;252" in received)
        assert '"dark"' in (tmp_path / "ui.json").read_text()
        os.write(master, b"\x1b[Z")
        wait_for(lambda: b"full-access" in received and b"Approval Required" in received)
        resize(35, 105)
        import signal
        p.send_signal(signal.SIGWINCH)
        received.clear()
        os.write(master, b"y")
        wait_for(lambda: b"full-access" in received and b"off" in received)
        os.write(master, b"read the fixture\r")
        wait_for(lambda: b"Approved response" in received and b"Alt+Enter" in received)
        store = Store(tmp_path / "sessions.sqlite3")
        sid = store.list_sessions()[0]["id"]
        def events():
            return read_session_events(store.path, sid)
        result = next(e for e in events() if e["type"] == "tool/result")
        assert result["data"]["status"] == "completed" and "fixture contents" in result["data"]["content"]
        os.write(master, b"wait\r")
        wait_for(lambda: b"Waiting for cancellation" in received)
        os.write(master, b"\x03")
        wait_for(lambda: b"Cancelled" in received)
        assert events()[-1]["data"]["status"] == "cancelled"
        assert replay(events())["verified"]
        os.write(master, b"try again\r")
        wait_for(lambda: b"Lease reacquired" in received)
        assert b"\x1b[?1006h" in received
        os.write(master, b"draft")
        wait_for(lambda: b"draft" in received)
        received.clear()
        os.write(master, b"\x1b[<64;4;3M" * 50)
        wait_for(lambda: b"You" in received and b"Scrolled" in received)
        received.clear()
        os.write(master, b"\x1b[<65;4;33M" * 50)
        wait_for(lambda: b"Alt+Enter newline" in received)
        received.clear()
        os.write(master, b"\x1bOS")
        wait_for(lambda: b"\x1b[?1006l" in received and b"F4 to restore wheel" in received.replace(b"\x1b[C", b" "))
        received.clear()
        os.write(master, b"\x1bOS")
        wait_for(lambda: b"\x1b[?1006h" in received)
        os.write(master, b"\x03\x04")
        assert p.wait(timeout=8) == 0
        while select.select([master], [], [], 0.01)[0]:
            received.extend(os.read(master, 65536))
        assert b"\x1b[?1006l" in received
        assert termios.tcgetattr(slave) == saved
        assert b"\x1b[?1049l" in received and b"\x1b[?25h" in received
        with store.exclusive(sid):
            assert replay(events())["verified"]
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        os.close(slave)
        os.close(master)

