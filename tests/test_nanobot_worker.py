"""Run an actual offline nanobot tool round over the isolated OpenAI relay."""

import asyncio
import json

import pytest

from eval.e2e import isolated, relay


@pytest.mark.skipif(not isolated.SDK.exists(), reason="nanobot-ai comparison wheel not installed")
@pytest.mark.parametrize(("rounds", "status", "answer"), [
    (2, "completed", "Wrote the file."),
    (9, "max_iterations", "Wrote the file."),
    (9, "max_iterations", " "),
])
async def test_nanobot_native_tool_and_answer(tmp_path, rounds, status, answer):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    requests = []

    class Provider:
        async def stream(self, request):
            requests.append(request)
            if len(requests) == 1:
                delta = {"role": "assistant", "tool_calls": [{
                    "index": 0, "id": "call_A1", "type": "function",
                    "function": {"name": "write_file", "arguments": json.dumps({"path": "hello.py", "content": "ok"})}
                }]}
                finish = "tool_calls"
            elif len(requests) <= rounds:
                delta = {"role": "assistant", "tool_calls": [{
                    "index": 0, "id": f"call_A{len(requests)}", "type": "function",
                    "function": {"name": "exec", "arguments": json.dumps({
                        "command": f"python3 -c 'print({len(requests)} * 123)'",
                    })}
                }]}
                finish = "tool_calls"
            else:
                delta = {"role": "assistant", "content": answer}
                finish = "stop"
            yield {"id": "id1", "object": "chat.completion.chunk", "created": 100,
                   "model": request["model"], "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    errors = []
    async with relay.endpoint(Provider(), errors) as socket, asyncio.timeout(30):
        result = await isolated.launch(workspace, tmp_path, "Create hello.py", socket)
    assert not errors
    assert result == {"tools": rounds, "status": status, "completed": bool(answer.strip())}
    assert (workspace / "hello.py").read_text() == "ok"
    assert len(requests) == rounds + 1
    if rounds == 9:
        assert not requests[-1].get("tools")
    assert str(123 * rounds) in str(requests[-1]["messages"])
    assert any(m["role"] == "tool" for m in requests[1]["messages"])


def _reply(request, content=None, calls=()):
    delta = {"role": "assistant", "content": content}
    if calls:
        delta["tool_calls"] = [
            {"id": f"call_{i}", "index": i, "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(calls)
        ]
    return {"id": "id1", "object": "chat.completion.chunk", "created": 100, "model": request["model"],
            "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls" if calls else "stop"}]}


@pytest.mark.skipif(not isolated.SDK.exists(), reason="nanobot-ai comparison wheel not installed")
async def test_nanobot_native_background_roundtrip(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    requests = []
    errors = []
    waiting = asyncio.Event()
    (workspace / "north").write_text("SAPPHIRE")
    (workspace / "south").write_text("EMERALD")

    class Provider:
        async def stream(self, request):
            requests.append(request)
            history = str(request["messages"])
            if len(requests) == 1:
                yield _reply(request, calls=[
                    ("subagent", {"action": "create", "task": task, "wait": False})
                    for task in ("read north", "read south")
                ])
            elif not any(t["function"]["name"] == "subagent" for t in request.get("tools", [])):
                await asyncio.wait_for(waiting.wait(), 5)
                path = "north" if "read north" in history else "south"
                if not any(m["role"] == "tool" for m in request["messages"]):
                    yield _reply(request, calls=[("read_file", {"path": path})])
                else:
                    yield _reply(request, request["messages"][-1]["content"])
            elif "SAPPHIRE" in history and "EMERALD" in history:
                yield _reply(request, "Both reports available.")
            else:
                waiting.set()
                yield _reply(request, "Waiting for reports.")

    async with relay.endpoint(Provider(), errors) as socket, asyncio.timeout(30):
        result = await isolated.launch(workspace, tmp_path, "Delegate two tasks.", socket, limit=20)
    assert not errors
    assert result == {"completed": True, "status": "completed", "tools": 4, "parallel": True}
    assert all(token in str(requests[-1]["messages"]) for token in ("SAPPHIRE", "EMERALD"))
    children = json.loads((tmp_path / "result/children.json").read_text())
    assert len(children) == 2 and all(child["state"] == "done" for child in children)
    assert max(c["running_at"] for c in children) < min(c["finished_at"] for c in children)


@pytest.mark.skipif(not isolated.SDK.exists(), reason="nanobot-ai comparison wheel not installed")
async def test_nanobot_native_restart(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    requests = []
    errors = []
    interrupted = asyncio.Event()

    class Provider:
        async def stream(self, request):
            requests.append(request)
            if len(requests) == 1:
                yield _reply(request, calls=[("write_file", {"path": "note", "content": "ok"})])
            elif len(requests) == 2:
                interrupted.set()
                await asyncio.Event().wait()
            else:
                yield _reply(request, "Done.")

    async with asyncio.timeout(30):
        async with relay.endpoint(Provider(), errors) as socket:
            first = asyncio.create_task(isolated.launch(
                workspace, tmp_path, "Write a note for Lynx.", socket, limit=20))
            await interrupted.wait()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        assert (workspace / "note").read_text() == "ok"
        async with relay.endpoint(Provider(), errors) as socket:
            result = await isolated.launch(workspace, tmp_path, "Continue.", socket, limit=20, resume=True)
    assert not errors
    assert result["completed"] and not result["parallel"]
    assert len(requests) == 3
    assert "Lynx" in str(requests[-1]["messages"])
    assert "Continue." in str(requests[-1]["messages"])
