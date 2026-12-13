from copy import deepcopy

from friday_agent.projections import can_resume, derive_messages, stats, trajectory


def test_same_log_drives_context_inspection_and_session_totals():
    turn = {"turn": 1}
    step = {**turn, "step": 1}
    next_step = {**turn, "step": 2}
    raw_args = '{ "path" : "./note" }'
    assistant = {
        "role": "assistant", "content": None, "reasoning_content": "read note",
        "tool_calls": [{"id": "a", "type": "function", "function": {"name": "read_file", "arguments": raw_args}}],
    }
    rows = [
        ("system/message", {"content": "Test instructions"}),
        ("turn/start", turn),
        ("user/message", {**turn, "content": "Read note"}),
        ("step/start", {**step, "request": {"model": "fixture", "stream": True}}),
        ("assistant/attempt", {
            **step, "attempt": 1, "status": "retrying", "error": {"kind": "timeout"},
            "partial": {"content": "discard me"}, "timing": {"llm_ms": 100, "ttft_ms": 99, "decode_ms": 1},
        }),
        ("assistant/message", {
            **step, "message": assistant, "timing": {"llm_ms": 900, "ttft_ms": 200, "decode_ms": 700},
            "usage": {"prompt_tokens": 10, "cached_tokens": 8, "cache_miss_tokens": 2,
                      "completion_tokens": 5, "total_tokens": 15},
        }),
        ("tool/call", {**step, "call_id": "a", "name": "read_file", "arguments": raw_args}),
        ("tool/result", {
            **step, "call_id": "a", "status": "completed", "content": "raw\noutput\n",
            "tool_ms": 20, "started_at": "2026-01-01T00:00:06.980Z",
        }),
        ("step/end", {**step, "status": "completed"}),
        ("step/start", next_step),
        ("assistant/message", {
            **next_step, "message": {"role": "assistant", "content": "Done"},
            "timing": {"llm_ms": 500, "ttft_ms": 250, "decode_ms": 243},
        }),
        ("step/end", {**next_step, "status": "completed"}),
        ("turn/end", {**turn, "status": "completed"}),
    ]
    events = [
        {"seq": i + 1, "ts": f"2026-01-01T00:00:{i:02d}Z", "type": kind, "data": data}
        for i, (kind, data) in enumerate(rows)
    ]
    original = deepcopy(events)
    messages = derive_messages(events)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert messages[2] == assistant
    assert messages[3]["content"] == "raw\noutput\n"
    assert "discard me" not in str(messages)
    (projected,) = trajectory(events)["turns"]
    first, second = projected["steps"]
    assert first["request"] == messages[:2]
    assert first["raw_request"] == rows[3][1]["request"]
    assert second["request"] == messages[:4]
    assert first["attempts"][0] == events[4]
    assert first["assistant"] == events[5]
    tool = first["tools"][0]
    assert tool["arguments"] == raw_args
    assert tool["duration_ms"] == 20
    assert tool["started_at"] == "2026-01-01T00:00:06.980Z"
    assert tool["result"] == events[7]
    assert projected["duration_ms"] == 11000
    assert stats(events) == {
        "turns": 1, "steps": 2, "llm_ms": 1500, "ttft_ms": 549, "decode_ms": 944,
        "tool_ms": 20, "prompt_tokens": 10, "cached_tokens": 8, "cache_miss_tokens": 2,
        "completion_tokens": 5, "total_tokens": 15, "failed_attempts": 1,
        "tool_calls": 1, "ttft_samples": 3, "usage_samples": 1,
    }
    assert events == original
    assert not can_resume(events)
    assert trajectory(events[:7])["turns"][0]["steps"][0]["tools"][0]["duration_ms"] is None
    assert stats(events[:7])["steps"] == 0


def test_resume_chain_does_not_duplicate_user_input(tmp_path):
    from friday_agent.store import Store

    store = Store(tmp_path / "state.db")
    sid = store.create_session()["id"]
    store.append_many(sid, [
        ("turn/start", {"turn": 1}),
        ("user/message", {"turn": 1, "content": "Continue until done."}),
        ("step/start", {"turn": 1, "step": 1}),
    ])
    events = store.snapshot(sid)
    assert can_resume(events)
    store.append_many(sid, [
        ("turn/start", {"turn": 2, "resumed_from": 1}),
        ("step/start", {"turn": 2, "step": 1}),
    ])
    events = store.snapshot(sid)
    assert can_resume(events)
    turns = trajectory(events)["turns"]
    assert turns[1]["resumed_from"] == 1
    assert turns[1]["steps"][0]["request"] == [{"role": "user", "content": "Continue until done."}]
    assert stats(events)["turns"] == stats(events)["steps"] == 2
    assert stats(events)["llm_ms"] == stats(events)["ttft_samples"] == 0
