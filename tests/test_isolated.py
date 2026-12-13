"""Offline isolation and transparent proxy checks, without the external SDK."""

import asyncio
from pathlib import Path
import shutil
import tempfile

import pytest

from eval.e2e import isolated


@pytest.mark.skipif(not shutil.which("bwrap"), reason="SDK isolation requires Bubblewrap")
async def test_sdk_sandbox_only_exposes_metered_endpoint(tmp_path, monkeypatch):
    state = tmp_path / "state"
    workspace = tmp_path / "workspace"
    sdk = tmp_path / "sdk"
    for directory in (state, workspace, sdk):
        directory.mkdir()
    monkeypatch.setenv("HOST_ONLY", "not inherited")
    (sdk / "sdk_fixture.py").write_text("value = 42")
    worker = tmp_path / "worker.py"
    worker.write_text("""
import http.client, json, os, pathlib, socket, sys, urllib.parse
from sdk_fixture import value

_, workspace, url, result = sys.argv
assert value == 42 and workspace == os.getcwd() == '/workspace'
assert 'HOST_ONLY' not in os.environ
assert socket.if_nameindex() == [(1, 'lo')]
assert not os.access('/sdk/sdk_fixture.py', os.W_OK)
assert pathlib.Path.home() == pathlib.Path('/state/home')
assert not os.path.exists('/home')
pathlib.Path.home().joinpath('trace').write_text('recorded')
pathlib.Path.home().joinpath('test').touch()
endpoint = urllib.parse.urlparse(url)
conn = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=5)
conn.request('POST', endpoint.path + '/chat/completions', sys.stdin.buffer.read())
response = conn.getresponse()
assert response.status == 200
pathlib.Path('received').write_bytes(response.read())
pathlib.Path(result).write_text(json.dumps({'completed': True, 'tools': 1, 'status': 'done'}))
""")
    monkeypatch.setattr(isolated, "SDK", sdk)
    monkeypatch.setattr(isolated, "WORKER", worker)
    requests = []

    async def respond(reader, writer):
        headers = await reader.readuntil(b"\r\n\r\n")
        requests.append((headers.splitlines()[0], await reader.readexactly(5)))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nstream")
        await writer.drain()
        writer.close()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "meter.sock"
        async with await asyncio.start_unix_server(respond, path):
            result = await asyncio.wait_for(isolated.launch(workspace, state, "hello", path), 10)
    assert requests == [(b"POST /v1/chat/completions HTTP/1.1", b"hello")]
    assert result == {"completed": True, "tools": 1, "status": "done"}
    assert (state / "home/test").exists() and (state / "home/trace").exists()
    assert (workspace / "received").read_bytes() == b"stream"


def test_sdk_rejects_outside_result(tmp_path):
    result = tmp_path / "result.json"
    result.symlink_to("/dev/null")
    with pytest.raises(OSError):
        isolated._result(result)
