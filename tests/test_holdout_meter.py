import asyncio
from datetime import datetime
from threading import Event
from types import SimpleNamespace

import pytest

from eval import holdout_meter
from eval.holdout_meter import HoldoutBudget, Meter, ZONE
from friday_agent.provider import StreamFailure


class ScriptedDeepSeek:
    model = "deepseek-flash"

    def __init__(self, chunks=(), error=None, on_dispatch=None):
        self.requests = []
        self.closed = False
        self.chunks = chunks
        self.error = error
        self.on_dispatch = on_dispatch

    def direct_answer_options(self):
        return {"extra_body": {"thinking": {"type": "disabled"}}}

    async def stream(self, request):
        self.requests.append(request)
        if self.on_dispatch:
            self.on_dispatch(request)
        for chunk in self.chunks:
            yield chunk
        if self.error:
            raise self.error

    async def close(self):
        self.closed = True


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(value=datetime(2026, 12, 8, 12, tzinfo=ZONE))
    monkeypatch.setattr(holdout_meter, "datetime", SimpleNamespace(now=lambda zone: clock.value.astimezone(zone)))
    return clock


async def drain(meter, request):
    return [chunk async for chunk in meter.stream(request)]


async def test_cap_is_shared_across_workers_and_resume(tmp_path, clock):
    path = tmp_path / "spend.sqlite3"
    request = {"messages": [{"role": "user", "content": "synthetic"}], "max_tokens": 10}
    workers = [Meter(ScriptedDeepSeek(), HoldoutBudget(path, 0.006), f"worker/{i}") for i in range(8)]
    results = await asyncio.gather(*(drain(worker, request) for worker in workers), return_exceptions=True)

    assert results.count([]) == 2
    for worker, result in zip(workers, results, strict=True):
        if isinstance(result, StreamFailure):
            assert result.kind == "budget_exhausted"
            assert worker.base.requests == worker.calls == []
        else:
            assert result == []
            assert worker.base.requests[0]["max_tokens"] == 10
            assert worker.calls[0]["usage"] == {}
            assert "estimated_cny" not in worker.calls[0]
    assert {call["ledger_id"] for worker in workers for call in worker.calls} == {1, 2}

    resumed = HoldoutBudget(path, ceiling=0.006)
    metered, guarded = resumed.totals()
    assert metered == 0
    assert 0 < guarded <= 600_000
    assert resumed.summary() == {"ceiling_cny": 0.006, "metered_cny": 0, "guarded_cny": guarded / 1e8}
    assert resumed.reserve("resume", workers[results.index([])].base.requests[0]) is None


@pytest.mark.parametrize(("hour", "units"), [(11, 23_100), (12, 11_550)])
async def test_meter_settles_exact_dispatch_rate_and_records_wire_settings(tmp_path, clock, hour, units):
    clock.value = clock.value.replace(hour=hour)
    path = tmp_path / "spend.sqlite3"
    budget = HoldoutBudget(path)
    chunks = [
        {"model": "returned-model", "choices": [{"finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                                  "prompt_cache_hit_tokens": 25, "prompt_cache_miss_tokens": 75}},
    ]

    def on_dispatch(request):
        assert budget.summary()["guarded_cny"] == holdout_meter.reservation_units(request, clock.value) / 1e8
        clock.value = clock.value.replace(hour=12 if hour == 11 else 14)

    base = ScriptedDeepSeek(chunks, on_dispatch=on_dispatch)
    meter = Meter(base, budget, "qa")
    request = {
        "messages": [{"role": "user", "content": "synthetic"}],
        "model": "different-model", "stream": False, "stream_options": {"include_usage": False},
        "temperature": 0.8, "max_completion_tokens": 4096,
        "extra_body": {"thinking": {"type": "enabled"}},
    }

    assert await drain(meter, request) == chunks
    await meter.close()
    assert base.closed
    assert meter.model == base.model
    assert request["max_completion_tokens"] == 4096
    assert base.requests == [{
        "messages": request["messages"], "model": meter.model, "stream": True,
        "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": 512,
        **meter.direct_answer_options(),
    }]
    entry, = meter.calls
    assert entry.pop("ms") >= 0
    assert entry == {
        "kind": "foreground", "returned_model": "returned-model", "finish_reason": "stop",
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                  "cached_tokens": 25, "cache_miss_tokens": 75},
        "ledger_id": 1, "estimated_cny": units / 1e8,
    }
    assert HoldoutBudget(path).totals() == (units, units)
    assert budget.summary() == {"ceiling_cny": 1.20, "metered_cny": units / 1e8, "guarded_cny": units / 1e8}


async def test_failed_judge_keeps_reservation_and_classified_receipt(tmp_path, clock):
    budget = HoldoutBudget(tmp_path / "spend.sqlite3")
    base = ScriptedDeepSeek(error=TimeoutError("private provider error"))
    meter = Meter(base, budget, "judge")

    with pytest.raises(TimeoutError):
        await drain(meter, {"max_tokens": 32})

    assert base.requests[0]["max_tokens"] == 32
    entry, = meter.calls
    assert entry.pop("ms") >= 0
    assert entry == {"kind": "foreground", "usage": {}, "error": "timeout", "ledger_id": 1}
    assert budget.totals() == (0, holdout_meter.reservation_units(base.requests[0], clock.value))


async def test_cancelled_waiter_releases_local_in_flight_count(tmp_path, clock, monkeypatch):
    budget = HoldoutBudget(tmp_path / "spend.sqlite3")
    base = ScriptedDeepSeek()
    meter = Meter(base, budget, "qa")
    reserve, settle = budget.reserve, budget.settle
    loop = asyncio.get_running_loop()
    entered, settled = asyncio.Event(), asyncio.Event()
    resume = Event()

    def delayed_reserve(scope, request):
        loop.call_soon_threadsafe(entered.set)
        assert resume.wait(timeout=5)
        return reserve(scope, request)

    def notify_settled(ticket, entry):
        settle(ticket, entry)
        settled.set()

    monkeypatch.setattr(budget, "reserve", delayed_reserve)
    monkeypatch.setattr(budget, "settle", notify_settled)
    pending = asyncio.create_task(drain(meter, {}))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        resume.set()
    await asyncio.wait_for(settled.wait(), timeout=5)

    assert base.requests == meter.calls == []
    assert budget.in_flight == 0
    assert budget.summary()["guarded_cny"] > 0
