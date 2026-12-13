"""Process-safe reservations across both live suites, including retries and crashed workers."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3

from dotenv import dotenv_values

from friday_agent.provider import OpenAIProvider, _usage
from friday_agent.runtime import config_path

DEFAULT_LEDGER = Path(".friday/eval_v2/budget.sqlite3")
HARD_LIMIT = 65
LIVE_MODEL = "deepseek-flash"


def live_config():
    """Read evaluation credentials independently of the runtime's optional dotenv side effects."""
    config = dotenv_values(config_path(), interpolate=False)

    def setting(name):
        return (os.environ.get(name, config.get(name)) or "").strip()

    # Never forward a legacy DeepSeek key to an unrelated chat endpoint.
    key = setting("FRIDAY_API_KEY")
    if key:
        url = setting("FRIDAY_BASE_URL")
        if setting("FRIDAY_MODEL") not in ("", LIVE_MODEL):
            raise ValueError(f"Live evaluation requires FRIDAY_MODEL={LIVE_MODEL}.")
    else:
        key, url = setting("DEEPSEEK_API_KEY"), setting("DEEPSEEK_BASE_URL")
    if not key:
        raise ValueError("Set FRIDAY_API_KEY or DEEPSEEK_API_KEY in the environment or Friday's .env file.")
    return {"api_key": key, "model": LIVE_MODEL, "base_url": url or "https://api.deepseek.com"}


def check_live_config(parser):
    try:
        live_config()
    except ValueError as exc:
        parser.error(str(exc))


def live_provider():
    return OpenAIProvider(**live_config())


class BudgetProvider:
    ceiling = HARD_LIMIT
    phase_limit = None

    def __init__(self, base, ledger=DEFAULT_LEDGER, limit=HARD_LIMIT, *, reserved_phases=None):
        self.base, self.model = base, base.model
        self.ledger = Path(ledger)
        self.limit = min(limit, self.ceiling)
        self.reserved_phases = reserved_phases or {}
        self.phase = os.getenv("FRIDAY_EVAL_PHASE", "evaluation")
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.ledger)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, phase TEXT NOT NULL, prompt_tokens INTEGER,
                completion_tokens INTEGER, total_tokens INTEGER)""")

    def reserve(self):
        with closing(sqlite3.connect(self.ledger, timeout=15)) as db:
            db.execute("BEGIN IMMEDIATE")
            counts = dict(db.execute("SELECT phase,count(*) FROM calls GROUP BY phase"))
            held = sum(max(0, target - counts.get(phase, 0))
                       for phase, target in self.reserved_phases.items())
            if self.phase_limit is not None and counts.get(self.phase, 0) >= self.phase_limit:
                raise ValueError("Case API call budget exhausted.")
            if sum(counts.values()) + held >= self.limit:
                raise ValueError("Live API call budget exhausted.")
            ticket = db.execute("INSERT INTO calls(phase) VALUES (?)", (self.phase,)).lastrowid
            db.commit()
            return ticket

    def direct_answer_options(self):
        return {"extra_body": {"thinking": {"type": "disabled"}}}

    async def stream(self, request):
        ticket = self.reserve()
        request = {**request, "temperature": 0, **self.direct_answer_options()}
        async for chunk in self.base.stream(request):
            if chunk.get("usage"):
                usage = _usage(chunk["usage"])
                with closing(sqlite3.connect(self.ledger, timeout=15)) as db, db:
                    db.execute("UPDATE calls SET prompt_tokens=?,completion_tokens=?,total_tokens=? WHERE id=?",
                               (usage.get("prompt_tokens"), usage.get("completion_tokens"),
                                usage.get("total_tokens"), ticket))
            yield chunk

    async def close(self):
        await self.base.close()


def totals(ledger=DEFAULT_LEDGER, phase_prefix=""):
    with closing(sqlite3.connect(ledger)) as db:
        row = db.execute("""SELECT count(*),coalesce(sum(prompt_tokens),0),coalesce(sum(completion_tokens),0),
                         coalesce(sum(total_tokens),0),count(*)-count(total_tokens) FROM calls
                         WHERE substr(phase,1,length(?))=?""", (phase_prefix, phase_prefix)).fetchone()
    return dict(zip(("calls", "prompt_tokens", "completion_tokens", "total_tokens", "missing_usage"), row))
