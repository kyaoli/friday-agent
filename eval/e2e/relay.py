"""A per-attempt local SSE endpoint. The isolated SDK never sees upstream secrets."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h11
from friday_agent.provider import Attempt

from ..live_budget import LIVE_MODEL


async def _read(reader, conn):
    body = bytearray()
    while True:
        event = conn.next_event()
        if event is h11.NEED_DATA:
            conn.receive_data(await reader.read(65536))
        elif isinstance(event, h11.Request):
            if event.method != b"POST" or event.target not in (b"/v1/chat/completions", b"/chat/completions"):
                raise ValueError("unexpected endpoint")
        elif isinstance(event, h11.Data):
            body.extend(event.data)
            if len(body) > 4 << 20:
                raise ValueError("oversize request")
        elif isinstance(event, h11.EndOfMessage):
            return json.loads(body)
        else:
            raise ValueError("incomplete request")


@asynccontextmanager
async def endpoint(provider, errors):
    handlers = set()

    async def handle(reader, writer):
        handlers.add(asyncio.current_task())
        conn = h11.Connection(h11.SERVER)
        started = False
        try:
            async with asyncio.timeout(120):
                payload = await _read(reader, conn)
                if payload.get("model") != LIVE_MODEL or type(payload.get("stream", False)) is not bool:
                    raise ValueError("unexpected model or transport")
                request = {k: payload[k] for k in ("model", "messages", "tools", "tool_choice", "stream")
                           if k in payload}
                request["stream"] = True
                request["stream_options"] = {"include_usage": True}
                # The SDK's background workers may request ordinary JSON instead of SSE.
                if not payload.get("stream"):
                    attempt = Attempt()
                    async for chunk in provider.stream(request):
                        attempt.accept(chunk)
                    reply = dict(id="chatcmpl-local", model=LIVE_MODEL, object="chat.completion",
                                 created=0, usage=attempt.usage,
                                 choices=[dict(index=0, message=attempt.finish(), finish_reason=attempt.finish_reason)])
                    writer.write(conn.send(h11.Response(status_code=200, headers=[
                        ("Content-Type", "application/json"), ("Connection", "close")])))
                    started = True
                    writer.write(conn.send(h11.Data(data=json.dumps(reply).encode())))
                    writer.write(conn.send(h11.EndOfMessage()))
                    await writer.drain()
                    return
                async for chunk in provider.stream(request):
                    if not started:
                        writer.write(conn.send(h11.Response(status_code=200, headers=[
                            ("Content-Type", "text/event-stream"), ("Connection", "close")])))
                        started = True
                    writer.write(conn.send(h11.Data(data=b"data: " + json.dumps(chunk).encode() + b"\n\n")))
                    await writer.drain()
                writer.write(conn.send(h11.Data(data=b"data: [DONE]\n\n")))
                writer.write(conn.send(h11.EndOfMessage()))
                await writer.drain()
        except Exception as exc:
            errors.append(type(exc).__name__)
            if not started:
                writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
        finally:
            writer.close()
            handlers.discard(asyncio.current_task())

    with TemporaryDirectory(prefix="friday-relay-") as tmp:
        path = Path(tmp) / "model.sock"
        async with await asyncio.start_unix_server(handle, path):
            try:
                yield path
            finally:
                for task in handlers:
                    task.cancel()
                await asyncio.gather(*handlers, return_exceptions=True)
