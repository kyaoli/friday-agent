"""Durable DeepSeek spending reservations and streaming receipts for Holdout."""

import asyncio
from contextlib import aclosing, closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from threading import Condition
from time import perf_counter
from zoneinfo import ZoneInfo

from friday_agent.provider import StreamFailure, _usage, classify_error

CEILING = 1.20
ZONE = ZoneInfo("Asia/Shanghai")
QA_MAX_TOKENS = 512
DEFAULT_MAX_TOKENS = 8192


def _peak(now):
    if now.tzinfo is not None:
        now = now.astimezone(ZONE)
    return now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18)


def reservation_units(request, when, *, reserve_peak=False):
    # Preserve main's historical estimates in units of 10⁻⁸ CNY.
    prompt = len(json.dumps(request, ensure_ascii=False).encode()) + 2048
    output = request.get("max_tokens") or DEFAULT_MAX_TOKENS
    return (2 if reserve_peak or _peak(when) else 1) * (100 * prompt + 400 * output)


class HoldoutBudget:
    def __init__(self, path, ceiling=CEILING, *, reserve_peak=False, midday_only=False):
        self.path = Path(path)
        self.ceiling = round(ceiling * 10**8)
        self.reserve_peak = reserve_peak
        self.midday_only = midday_only
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.changed = Condition()
        self.in_flight = 0
        self.denied = False
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, started_at TEXT NOT NULL,
                reserved INTEGER NOT NULL, metered INTEGER
            )""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30, isolation_level="IMMEDIATE")

    def totals(self):
        with closing(self.connect()) as db:
            return db.execute("""SELECT COALESCE(sum(metered), 0),
                COALESCE(sum(COALESCE(metered, reserved)), 0) FROM calls""").fetchone()

    @property
    def spent(self):
        return self.totals()[0] / 1e8

    def summary(self):
        metered, guarded = self.totals()
        return {
            "ceiling_cny": self.ceiling / 1e8,
            "metered_cny": metered / 1e8,
            "guarded_cny": guarded / 1e8,
        }

    def reserve(self, scope, request):
        with self.changed:
            while not self.denied:
                now = datetime.now(ZONE)
                if self.midday_only and not 12 <= now.hour < 14:
                    raise RuntimeError("The Friday-only Holdout dispatch window is 12:00–14:00 Asia/Shanghai")
                reserve = reservation_units(request, now, reserve_peak=self.reserve_peak)
                with closing(self.connect()) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    used = db.execute(
                        "SELECT COALESCE(sum(COALESCE(metered, reserved)), 0) FROM calls",
                    ).fetchone()[0]
                    if used + reserve <= self.ceiling:
                        receipt = db.execute(
                            "INSERT INTO calls (scope, started_at, reserved) VALUES (?, ?, ?)",
                            (scope, now.isoformat(), reserve),
                        ).lastrowid
                    else:
                        receipt = None
                if receipt is not None:
                    self.in_flight += 1
                    return receipt, now
                if not self.in_flight:
                    self.denied = True
                    break
                self.changed.wait()
        return None

    def settle(self, ticket, entry):
        receipt, now = ticket
        entry["ledger_id"] = receipt
        counters = entry.get("usage") or {}
        try:
            if not all(key in counters for key in ("prompt_tokens", "completion_tokens")):
                return
            prompt = counters["prompt_tokens"]
            output = counters["completion_tokens"]
            hit = counters.get("cached_tokens") or 0
            if not (0 <= hit <= prompt and output >= 0):
                return
            actual = (2 if _peak(now) else 1) * (100 * (prompt - hit) + 2 * hit + 400 * output)
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                reserved = db.execute("SELECT reserved FROM calls WHERE id = ?", (receipt,)).fetchone()[0]
                db.execute("UPDATE calls SET metered = ? WHERE id = ?", (actual, receipt))
            entry["estimated_cny"] = actual / 1e8
            if actual > reserved:
                self.denied = True
                raise RuntimeError("DeepSeek usage exceeded its Holdout spending reservation")
        finally:
            with self.changed:
                self.in_flight -= 1
                self.changed.notify_all()


class Meter:
    """Meter an injected DeepSeek provider, including failed upstream attempts."""

    def __init__(self, base, budget, scope):
        self.base, self.model = base, base.model
        self.budget, self.scope = budget, scope
        self.calls = []

    def direct_answer_options(self):
        return self.base.direct_answer_options()

    async def _reserve(self, request):
        pending = asyncio.create_task(asyncio.to_thread(self.budget.reserve, self.scope, request))
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            # A reservation thread can finish after its caller is cancelled.
            def release_in_flight(task):
                if not task.cancelled() and task.exception() is None:
                    ticket = task.result()
                    if ticket is not None:
                        self.budget.settle(ticket, {})

            pending.add_done_callback(release_in_flight)
            raise

    async def stream(self, request):
        options = self.direct_answer_options()
        if not options:
            raise ValueError("This evaluation requires native DeepSeek thinking control")
        request = {**request, **options, "model": self.model, "temperature": 0, "stream": True}
        request["stream_options"] = {**(request.get("stream_options") or {}), "include_usage": True}
        output = request.pop("max_completion_tokens", None) or request.get("max_tokens") or DEFAULT_MAX_TOKENS
        if type(output) is not int or output < 1:
            raise ValueError("max_tokens must be a positive integer")
        auxiliary = "response_format" in request
        # Judge callers supply their shorter limit through max_tokens.
        request["max_tokens"] = output if auxiliary else min(output, QA_MAX_TOKENS)

        ticket = await self._reserve(request)
        if ticket is None:
            raise StreamFailure("budget_exhausted", "Holdout evaluation spend limit reached.")

        entry = {"kind": "aux" if auxiliary else "foreground", "usage": {}}
        self.calls.append(entry)
        start = perf_counter()
        try:
            async with aclosing(self.base.stream(request)) as chunks:
                async for chunk in chunks:
                    if chunk.get("model"):
                        entry["returned_model"] = chunk["model"]
                    for choice in chunk.get("choices", []):
                        if choice.get("finish_reason"):
                            entry["finish_reason"] = choice["finish_reason"]
                    if chunk.get("usage"):
                        entry["usage"] = _usage(chunk["usage"])
                    yield chunk
        except asyncio.CancelledError:
            entry["error"] = "cancelled"
            raise
        except Exception as exc:
            entry["error"] = classify_error(exc)["kind"]
            raise
        finally:
            entry["ms"] = round((perf_counter() - start) * 1000, 2)
            self.budget.settle(ticket, entry)

    async def close(self):
        await self.base.close()
