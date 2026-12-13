"""Run the SDK worker offline except for a single, host-metered Unix socket."""

import asyncio
import json
import os
from pathlib import Path
import stat
import sys


SDK = Path(__file__).resolve().parent.parent.parent / ".friday/eval_cache/nanobot-sdk"
WORKER = Path(__file__).with_name("nanobot_worker.py").resolve()


async def _pump(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def _relay(reader, writer):
    """Bridge raw streams without changing SDK requests, SSE or keep-alives."""
    upstream = None
    try:
        remote, upstream = await asyncio.open_unix_connection("/worker/model.sock")
        async with asyncio.TaskGroup() as group:
            group.create_task(_pump(reader, upstream))
            group.create_task(_pump(remote, writer))
    finally:
        writer.close()
        if upstream is not None:
            upstream.close()


async def _inside():
    server = await asyncio.start_server(_relay, "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        proc = await asyncio.create_subprocess_exec(
            "/usr/bin/python3", "-B", "-P", "-S", "/worker/nanobot_worker.py", "/workspace",
            f"http://127.0.0.1:{port}/v1", "/result/result.json", *sys.argv[1:],
        )
        return await proc.wait()


def _result(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
            raise ValueError("Invalid SDK result file")
        data = json.load(stream)
    if not (isinstance(data, dict) and type(data.get("completed")) is bool
            and type(data.get("tools")) is int and data["tools"] >= 0
            and isinstance(data.get("status"), str) and type(data.get("parallel", False)) is bool):
        raise ValueError("Invalid SDK worker response")
    return data


async def launch(workspace: Path, state: Path, prompt: str, socket: Path,
                 *, limit: int = 10, resume: bool = False) -> dict:
    """Reuse only the SDK home and workspace on restart, never a previous verdict."""
    home = state / "home"
    if not resume:
        home.mkdir(mode=0o700)
    output = state / ("result-resumed" if resume else "result")
    output.mkdir(mode=0o700)
    log_path = state / ("worker-resumed.log" if resume else "worker.log")
    command = [
        "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns",
        "--new-session", "--die-with-parent", "--clearenv",
        "--ro-bind", "/usr/bin", "/usr/bin", "--ro-bind", "/usr/lib", "/usr/lib",
        "--ro-bind", "/usr/lib64", "/usr/lib64", "--ro-bind", "/usr/share", "/usr/share",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
        "--tmpfs", "/tmp", "--ro-bind", str(SDK), "/sdk",
        "--ro-bind", str(Path(__file__).resolve()), "/worker/isolated.py",
        "--ro-bind", str(WORKER), "/worker/nanobot_worker.py",
        "--ro-bind", str(socket), "/worker/model.sock",
        "--bind", str(workspace), "/workspace", "--chdir", "/workspace",
        "--bind", str(home), "/state/home",
        "--bind", str(output), "/result",
        "--setenv", "HOME", "/state/home",
        "--setenv", "PATH", os.defpath, "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "PYTHONPATH", "/sdk",
        "--", "/usr/bin/python3", "-I", "-S", "-B", "/worker/isolated.py",
    ]
    if limit != 10:
        command.append(str(limit))
    with log_path.open("xb") as log:
        proc = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE, stdout=log, stderr=log, env={})
        try:
            await proc.communicate(prompt.encode())
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
    if proc.returncode:
        raise RuntimeError(f"SDK worker exited with {proc.returncode}; see private {log_path.name}")
    return _result(output / "result.json")


if __name__ == "__main__":
    sys.exit(asyncio.run(_inside()))
