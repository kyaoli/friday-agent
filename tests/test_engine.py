import asyncio
import json

import httpx
import openai
import pytest

from friday_agent.engine import Engine
from friday_agent.projections import derive_messages, stats
from friday_agent.provider import OpenAIProvider, StreamFailure
from friday_agent.store import Store
from friday_agent.provider import complete_json
from friday_agent.tools import WorkspaceTools


def chunk(delta=None, finish=None):
    return {"choices": [{"delta": delta or {}, "finish_reason": finish, "index": 0}]}


def tool(index, *, call_id="", name="", arguments=""):
    return {"index": index, "id": call_id, "function": {"name": name, "arguments": arguments}}


def reply(text):
    return [chunk({"content": text}), chunk(finish="stop")]


def usage():
    return {"choices": [], "usage": {
        "prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
        "prompt_cache_hit_tokens": 3, "prompt_cache_miss_tokens": 7,
    }}


@pytest.mark.parametrize("host,native", [("api.deepseek.com", True), ("api.deepseek.com.example", False)])
async def test_structured_thinking_option_on_sdk_wire(monkeypatch, host, native):
    sent = []

    async def endpoint(request):
        sent.append(json.loads(request.content))
        chunks = reply('{"ok":true}')
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    factory = openai.AsyncOpenAI
    client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kw: factory(**kw, http_client=client))
    provider = OpenAIProvider(api_key="fixture", base_url=f"https://{host}/v1", model="deepseek-flash")
    try:
        assert await complete_json(provider, "Return JSON.", {}) == {"ok": True}
        async for _ in provider.stream({"model": provider.model, "messages": [], "stream": True}):
            pass
    finally:
        await provider.close()
    aux, foreground = sent
    assert aux["max_tokens"] == 4096 and aux["response_format"] == {"type": "json_object"}
    if native:
        assert aux["thinking"] == {"type": "disabled"}
    else:
        assert "thinking" not in aux
    assert "thinking" not in foreground


class ScriptedProvider:
    model = "test"

    def __init__(self, *scripts):
        self.requests = []
        self.scripts = iter(scripts)

    async def stream(self, request):
        self.requests.append(request)
        for item in next(self.scripts):
            if isinstance(item, Exception):
                raise item
            if isinstance(item, asyncio.Event):
                await item.wait()
            else:
                yield item


async def test_structured_retries_transient_failures_with_fresh_attempt():
    model = ScriptedProvider(
        [chunk({"content": "discard this partial reply"}), TimeoutError()],
        [httpx.RemoteProtocolError("connection closed")],
        reply('{"ok":true}'),
    )
    assert await complete_json(model, "Return JSON.", {}) == {"ok": True}
    assert len(model.requests) == 3
    assert all(request == model.requests[0] for request in model.requests)


async def test_structured_stops_after_retry_budget():
    model = ScriptedProvider(*([TimeoutError()] for _ in range(3)), reply('{"ok":true}'))
    with pytest.raises(TimeoutError):
        await complete_json(model, "Return JSON.", {})
    assert len(model.requests) == 3


async def test_structured_passes_through_length_without_retry():
    model = ScriptedProvider([chunk({"content": '{"ok":'}), chunk(finish="length")])
    with pytest.raises(StreamFailure) as failed:
        await complete_json(model, "Return JSON.", {})
    assert failed.value.kind == "length"
    assert len(model.requests) == 1




@pytest.fixture()
def workspace(tmp_path):
    store = Store(tmp_path / "sessions.db")
    return store, store.create_session()["id"], WorkspaceTools(tmp_path / "files")


def payloads(events, kind):
    return [e["data"] for e in events if e["type"] == kind]


async def test_multistep_fragmented_interleaved_calls(workspace):
    store, sid, tools = workspace
    model = ScriptedProvider([
        chunk({"reasoning_content": "planning"}),
        chunk({"tool_calls": [
            tool(0, call_id="a", name="write_", arguments='{"path":"a",'),
            tool(1, call_id="b", name="read_file", arguments='{"path":'),
        ]}),
        chunk({"tool_calls": [
            tool(1, arguments='"a"}'), tool(0, name="file", arguments='"content":"line"}'),
        ]}),
        chunk(finish="tool_calls"), usage(),
    ], reply("verified") + [usage()])
    observer = []

    async def receive(item):
        observer.append(item)

    with store.exclusive(sid):
        assert await Engine(store, model, tools).run(sid, "verify a file", receive) == "completed"
    events = store.events(sid)
    assert [e["seq"] for e in events] == [i["event"]["seq"] for i in observer if i["type"] == "event"]
    assert [i["text"] for i in observer if i["type"] == "delta"] == ["verified"]
    assert [m["role"] for m in model.requests[1]["messages"]] == ["system", "user", "assistant", "tool", "tool"]
    assistant, _, read = model.requests[1]["messages"][-3:]
    assert assistant["reasoning_content"] == "planning"
    assert assistant["tool_calls"][0]["function"] == {
        "name": "write_file", "arguments": '{"path":"a","content":"line"}'
    }
    assert read == {"role": "tool", "content": "line", "tool_call_id": "b"}
    assert [s["request"] for s in payloads(events, "step/start")] == model.requests
    totals = stats(events)
    assert (totals["turns"], totals["steps"], totals["total_tokens"], totals["cached_tokens"]) == (1, 2, 28, 6)
    assert totals["cache_miss_tokens"] == 14 and totals["ttft_samples"] == 2
    for model_event in payloads(events, "assistant/message"):
        timing = model_event["timing"]
        assert timing["llm_ms"] >= timing["ttft_ms"] >= 0
        assert timing["decode_ms"] >= 0 and len(model_event["stream"]) >= 2


async def test_retry_partial_prefix_excluded_and_request_unchanged(workspace):
    store, sid, tools = workspace
    model = ScriptedProvider([chunk({"content": "discarded"}), ConnectionError("private diagnostic")], reply("ok"))
    with store.exclusive(sid):
        assert await Engine(store, model, tools, retry_delay=0).run(sid, "hello") == "completed"
    events = store.events(sid)
    attempt, = payloads(events, "assistant/attempt")
    assert attempt["attempt"] == 1 and attempt["status"] == "retrying"
    assert attempt["error"]["kind"] == "connection" and attempt["partial"]["content"] == "discarded"
    assert attempt["stream"][0]["chunk"]["choices"][0]["delta"]["content"] == "discarded"
    assert model.requests[0] == model.requests[1]
    assert "discarded" not in str(derive_messages(events))
    assert "private diagnostic" not in str(events)
    assert payloads(events, "assistant/message")[0]["attempt"] == 2


async def test_retry_exhaustion_is_bounded(workspace):
    store, sid, tools = workspace
    model = ScriptedProvider([TimeoutError()], [TimeoutError()], reply("extra"))
    with store.exclusive(sid):
        assert await Engine(store, model, tools, max_attempts=2, retry_delay=0).run(sid, "x") == "failed"
    assert len(model.requests) == 2
    events = store.events(sid)
    assert [a["status"] for a in payloads(events, "assistant/attempt")] == ["retrying", "failed"]
    assert [a["error"]["kind"] for a in payloads(events, "assistant/attempt")] == ["timeout", "timeout"]
    assert [m["role"] for m in derive_messages(events)] == ["system", "user"]


@pytest.mark.parametrize("script,kind", [
    ([chunk({"content": "cut off"})], "incomplete_stream"),
    ([chunk({"content": "cut off"}, finish="length")], "length"),
    ([chunk({"tool_calls": [tool(0, name="read_file")]}, finish="tool_calls")], "invalid_tool_call"),
    ([chunk({"tool_calls": [tool(0, name="x", call_id="a"), tool(1, name="y", call_id="a")]},
            finish="tool_calls")], "invalid_tool_call"),
    ([chunk(finish="tool_calls")], "empty_response"),
])
async def test_invalid_streams_never_dispatch(workspace, script, kind):
    store, sid, tools = workspace
    with store.exclusive(sid):
        result = await Engine(store, ScriptedProvider(script), tools, max_attempts=1).run(sid, "x")
    events = store.events(sid)
    assert result == "failed" and not payloads(events, "tool/call")
    assert payloads(events, "assistant/attempt")[0]["error"]["kind"] == kind


async def test_cancel_mid_stream_records_partial_and_resumes_once(workspace):
    store, sid, tools = workspace
    blocked, started = asyncio.Event(), asyncio.Event()
    model = ScriptedProvider([chunk({"content": "partial"}), blocked], reply("recovered"))
    engine = Engine(store, model, tools)

    async def observe(item):
        if item["type"] == "delta":
            started.set()

    with store.exclusive(sid):
        task = asyncio.create_task(engine.run(sid, "continue this", observe))
        await asyncio.wait_for(started.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        events = store.events(sid)
        attempt, = payloads(events, "assistant/attempt")
        assert attempt["status"] == "cancelled" and attempt["partial"]["content"] == "partial"
        assert payloads(events, "turn/end")[-1]["status"] == "cancelled"
        assert await engine.run(sid, None) == "completed"
        with pytest.raises(ValueError):
            await engine.run(sid, None)
    assert model.requests[0] == model.requests[1]
    assert payloads(store.events(sid), "turn/start")[-1]["resumed_from"] == 1


async def test_cancel_mid_tool_persists_unknown_outcome_without_automatic_reexecution(workspace):
    store, sid, _ = workspace
    started = asyncio.Event()

    class BlockingTool:
        schemas = []
        invoked = 0

        async def execute(self, *_):
            self.invoked += 1
            started.set()
            await asyncio.Event().wait()

    tools = BlockingTool()
    model = ScriptedProvider([
        chunk({"tool_calls": [tool(0, call_id="a", name="read_file", arguments="{}")]}, finish="tool_calls")
    ], reply("checked"))
    engine = Engine(store, model, tools)
    with store.exclusive(sid):
        task = asyncio.create_task(engine.run(sid, "x"))
        await asyncio.wait_for(started.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        result, = payloads(store.events(sid), "tool/result")
        assert result["status"] == "cancelled" and result["synthetic"] and result["tool_ms"] is None
        assert await engine.run(sid, None) == "completed"
        assert tools.invoked == 1
        assert model.requests[1]["messages"][-1]["tool_call_id"] == "a"


async def test_default_budget_reserves_answer_after_twenty_tool_steps(workspace):
    from friday_agent.replay import replay

    store, sid, tools = workspace
    calls = [[chunk({"tool_calls": [tool(0, call_id=str(i), name="list_dir", arguments="{}")]},
                    finish="tool_calls")] for i in range(20)]
    model = ScriptedProvider(*calls, reply("No entries found."))
    with store.exclusive(sid):
        assert await Engine(store, model, tools).run(sid, "inspect") == "completed"
    events = store.events(sid)
    assert len(payloads(events, "tool/result")) == 20
    assert all("tools" in request for request in model.requests[:-1])
    for remaining, request in zip((3, 2, 1), model.requests[-4:-1]):
        assert f"{remaining} tool-enabled" in request["messages"][-1]["content"]
    final = model.requests[-1]
    assert "tools" not in final and "tool_choice" not in final
    assert final["messages"][-1]["tool_call_id"] == "19"
    assert "budget is exhausted" in final["messages"][-1]["content"]
    assert [event["type"] for event in events[-3:]] == ["assistant/message", "step/end", "turn/end"]
    assert events[-3]["data"]["message"]["content"] == "No entries found."
    assert [r["request"] for r in replay(events)["requests"]] == model.requests


async def test_final_answer_sees_tool_error_and_legacy_step_limit_can_resume(workspace):
    store, sid, tools = workspace
    model = ScriptedProvider([
        chunk({"tool_calls": [tool(0, call_id="a", name="read_file", arguments="invalid-json")]},
              finish="tool_calls")
    ], reply("Could not read the file."), reply("resumed"))
    engine = Engine(store, model, tools, max_steps=2)
    with store.exclusive(sid):
        with pytest.raises(ValueError):
            await engine.run(sid, "  ")
        assert await engine.run(sid, "x") == "completed"
        # Existing ledgers can still end at a tool result under the old cap.
        legacy = store.create_session()["id"]
        records = [(e["type"], e["data"]) for e in store.events(sid) if e["data"].get("step", 1) == 1
                   and e["type"] != "turn/end"]
    with store.exclusive(legacy):
        store.append_many(legacy, [*records, ("turn/end", {"turn": 1, "status": "step_limit"})])
        assert await engine.run(legacy, None) == "completed"
    assert payloads(store.events(sid), "tool/result")[0]["status"] == "error"
    assert "tools" not in model.requests[1]
    assert model.requests[2]["messages"][-1]["role"] == "tool"


async def test_auth_error_does_not_retry_or_disclose_provider_exception(workspace):
    store, sid, tools = workspace
    response = httpx.Response(401, request=httpx.Request("POST", "http://example.invalid"))
    error = openai.AuthenticationError("private diagnostic text", response=response, body=None)
    model = ScriptedProvider([error], reply("should not run"))
    with store.exclusive(sid):
        assert await Engine(store, model, tools).run(sid, "x") == "failed"
    events = store.events(sid)
    detail = payloads(events, "assistant/attempt")[0]["error"]
    assert detail["kind"] == "authentication" and detail["http_status"] == 401
    assert len(model.requests) == 1 and "private diagnostic text" not in str(events)


async def test_openai_sdk_adapter_consumes_trailing_usage(workspace, monkeypatch):
    store, sid, tools = workspace
    sent = []
    example = [
        {"id": "test", "object": "chat.completion.chunk", "created": 1, "model": "test", **part}
        for part in reply("hi") + [usage()]
    ]

    async def endpoint(request):
        sent.append(json.loads(request.content))
        data = "".join(f"data: {json.dumps(item)}\n\n" for item in example) + "data: [DONE]\n\n"
        return httpx.Response(200, text=data, headers={"content-type": "text/event-stream"})

    create_client = openai.AsyncOpenAI
    client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: create_client(**kwargs, http_client=client))
    provider = OpenAIProvider(api_key="unused", base_url="http://example.invalid", model="test")
    try:
        with store.exclusive(sid):
            assert await Engine(store, provider, tools).run(sid, "x") == "completed"
    finally:
        await provider.close()
    events = store.events(sid)
    assert sent == [payloads(events, "step/start")[0]["request"]]
    assert payloads(events, "assistant/message")[0]["usage"]["cached_tokens"] == 3
    assert client.is_closed
