"""UTC jobs with at-most-once dispatch. The queue has its own SQLite database."""

import asyncio
import math
import os
import re
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from .store import BusyError
from .tools import open_directory


def _directory_id(path):
    with open_directory(path) as fd:
        info = os.fstat(fd)
    return f"{info.st_dev}:{info.st_ino}"


def _field(source, low, high):
    if not re.fullmatch(r"[0-9*/,-]+", source):
        raise ValueError("Expected a numeric UTC cron field.")
    values = set()
    for piece in source.split(","):
        span, slash, stride = piece.partition("/")
        step = int(stride) if slash else 1
        if step < 1:
            raise ValueError("Cron step must be positive.")
        if span == "*":
            left, right = low, high
        else:
            start, dash, end = span.partition("-")
            left = int(start)
            right = int(end) if dash else (high if slash else left)
        if not low <= left <= right <= high:
            raise ValueError(f"Cron value outside {low}..{high}.")
        values.update(range(left, right + 1, step))
    return values


def next_cron(expr: str, after: float) -> float:
    """Five numeric fields, Sunday=0/7. Return the first matching UTC minute strictly after after."""
    if not isinstance(expr, str) or len(expr) > 256 or len(expr.split()) != 5:
        raise ValueError("Use five numeric UTC cron fields (minute hour day month weekday).")
    minute, hour, day, month, weekday = expr.split()
    minutes = sorted(_field(minute, 0, 59))
    hours = sorted(_field(hour, 0, 23))
    days, months = _field(day, 1, 31), _field(month, 1, 12)
    weekdays = {n % 7 for n in _field(weekday, 0, 7)}
    both_restricted = not day.startswith("*") and not weekday.startswith("*")
    midnight = datetime.fromtimestamp(after, UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    # A leap day repeats within eight years, including at a non-leap century.
    for offset in range(8 * 366 + 1):
        date = midnight + timedelta(days=offset)
        dom, dow = date.day in days, date.isoweekday() % 7 in weekdays
        if date.month not in months or not ((dom or dow) if both_restricted else (dom and dow)):
            continue
        base = date.timestamp()
        for h in hours:
            for m in minutes:
                when = base + h * 3600 + m * 60
                if when > after:
                    return when
    raise ValueError("Cron expression has no matching calendar date.")


class Scheduler:
    def __init__(self, runtime):
        self.runtime = runtime
        self.path = runtime.root / "scheduler.sqlite3"
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS cron_jobs (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL, prompt TEXT NOT NULL,
                cron TEXT, next_due REAL, last_status TEXT, last_due REAL,
                workspace TEXT, directory_id TEXT, mode TEXT)""")
            if not any(row["name"] == "workspace" for row in db.execute("PRAGMA table_info(cron_jobs)")):
                # A pre-migration job has no reliable workspace or permission ceiling.
                db.execute("ALTER TABLE cron_jobs ADD COLUMN workspace TEXT")
                db.execute("ALTER TABLE cron_jobs ADD COLUMN directory_id TEXT")
                db.execute("ALTER TABLE cron_jobs ADD COLUMN mode TEXT")
            db.commit()

    def _connect(self):
        db = sqlite3.connect(self.path, isolation_level=None, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add(self, sid, prompt, *, cron=None, delay=None):
        if (cron is None) == (delay is None) or not prompt.strip():
            raise ValueError("Supply a prompt and one cron expression or delay.")
        if delay is not None and (not math.isfinite(delay) or delay < 0):
            raise ValueError("Delay must be a finite nonnegative number of seconds.")
        if sid.startswith("sub_"):
            raise ValueError("Schedule work on the parent session.")
        self.runtime.store.events(sid)
        now = time.time()
        due = next_cron(cron, now) if cron is not None else now + delay
        self.runtime.prepare_workspace()
        root = self.runtime.workspace
        mode = "read-only" if self.runtime.policy.mode == "read-only" else "workspace-write"
        job = uuid4().hex
        with closing(self._connect()) as db:
            db.execute("""INSERT INTO cron_jobs
                          (id,session_id,prompt,cron,next_due,workspace,directory_id,mode) VALUES (?,?,?,?,?,?,?,?)""",
                       (job, sid, prompt, cron, due, str(root), _directory_id(root), mode))
        return job

    def list(self):
        with closing(self._connect()) as db:
            jobs = [dict(r) for r in db.execute("SELECT * FROM cron_jobs ORDER BY next_due,id")]
        for job in jobs:
            if job["workspace"] is None and job["next_due"] is not None:
                job["blocked_reason"] = "Unbound: delete and re-add in the intended workspace"
        return jobs

    def delete(self, job):
        with closing(self._connect()) as db:
            return bool(db.execute("DELETE FROM cron_jobs WHERE id=?", (job,)).rowcount)

    def _take(self, now):
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            job = db.execute("""SELECT * FROM cron_jobs WHERE workspace=? AND next_due<=?
                                ORDER BY next_due,id LIMIT 1""", (str(self.runtime.workspace), now)).fetchone()
            if job:
                following = next_cron(job["cron"], now) if job["cron"] else None
                db.execute("UPDATE cron_jobs SET last_due=next_due,next_due=?,last_status='dispatched' WHERE id=?",
                           (following, job["id"]))
            db.commit()
            return job

    async def tick(self):
        now = time.time()
        count = 0
        while job := self._take(now):
            try:
                same_directory = _directory_id(self.runtime.workspace) == job["directory_id"]
            except OSError:
                same_directory = False
            if not same_directory:
                with closing(self._connect()) as db:
                    db.execute("""UPDATE cron_jobs SET next_due=NULL,
                                  last_status='Workspace replaced or unavailable: delete and re-add'
                                  WHERE id=? AND last_due=?""", (job["id"], job["next_due"]))
                continue
            try:
                mode = "read-only" if self.runtime.policy.mode == "read-only" else job["mode"]
                status = await self.runtime.run_turn(job["session_id"], job["prompt"],
                                                     mode=mode, approval="never")
            except BusyError:
                with closing(self._connect()) as db:
                    db.execute("UPDATE cron_jobs SET next_due=?,last_status='busy' WHERE id=? AND last_due=?",
                               (now + 1, job["id"], job["next_due"]))
                continue
            except Exception as exc:
                status = type(exc).__name__
            with closing(self._connect()) as db:
                db.execute("UPDATE cron_jobs SET last_status=? WHERE id=? AND last_due=?",
                           (status, job["id"], job["next_due"]))
            count += 1
        return count

    async def serve(self):
        while True:
            await self.tick()
            await asyncio.sleep(1)
