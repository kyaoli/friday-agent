"""Single-user long-term memory. Session events remain the authoritative conversation log."""

from __future__ import annotations

import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from . import memory_observer, session_search
from .session_search import (
    MEMORY_QA_RESCUE as MEMORY_QA_RESCUE,
    MEMORY_SOURCE_WITHDRAWN as MEMORY_SOURCE_WITHDRAWN,
    blocked_memory_sources as blocked_memory_sources,
    safe_text as safe_text,
)
from .tools import _tool


SESSION_POLICY_SCHEMA = """
CREATE TABLE IF NOT EXISTS session_policy (
    sid TEXT PRIMARY KEY REFERENCES sessions(id),
    memory_mode TEXT NOT NULL CHECK(memory_mode='read_only')
) WITHOUT ROWID;
"""

OBSERVER_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_session_prefix(
    sid TEXT PRIMARY KEY REFERENCES sessions(id), sections TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS memory_observations (
    id INTEGER PRIMARY KEY, sid TEXT NOT NULL, session_label TEXT NOT NULL,
    start_seq INTEGER NOT NULL, end_seq INTEGER NOT NULL, display_at TEXT NOT NULL,
    observed_at REAL NOT NULL, body TEXT NOT NULL, created_at REAL NOT NULL,
    compacted_into INTEGER REFERENCES memory_observations(id)
);
CREATE INDEX IF NOT EXISTS memory_observations_chronology ON memory_observations(observed_at,id);
CREATE INDEX IF NOT EXISTS memory_observations_ranges ON memory_observations(sid,start_seq,end_seq);
CREATE TABLE IF NOT EXISTS memory_observer_cursor (
    sid TEXT PRIMARY KEY, through_seq INTEGER NOT NULL, session_label TEXT NOT NULL, updated_at REAL NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS memory_observation_sources (
    observation INTEGER NOT NULL REFERENCES memory_observations(id), sid TEXT NOT NULL,
    session_label TEXT NOT NULL, start_seq INTEGER NOT NULL, end_seq INTEGER NOT NULL,
    display_at TEXT NOT NULL, observed_at REAL NOT NULL,
    PRIMARY KEY(observation,sid,start_seq,end_seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS memory_observer_receipts (id INTEGER PRIMARY KEY, receipt TEXT NOT NULL);
"""


def _install(db):
    """Upgrade the memory projection atomically without rewriting past session events."""
    statement = ""
    for line in (SESSION_POLICY_SCHEMA + OBSERVER_SCHEMA).splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            db.execute(statement)
            statement = ""
    db.execute("DROP INDEX IF EXISTS memory_v2_event_types")
    for trigger in ("search_user", "search_answer", "memory_stop_on_taint",
                    "memory_turn_open", "memory_drop_low_value", "memory_turn_close"):
        db.execute(f"DROP TRIGGER IF EXISTS {trigger}")
    for table in ("memory_retry", "memory_jobs", "memory_watch", "memory_dream", "memory_auto",
                  "session_history_vocab", "session_history_fts", "memory_v2_fts", "memory_v2_entities",
                  "memory_v2_chunks", "memory_v2_cursor", "memory_v2_generation"):
        db.execute(f"DROP TABLE IF EXISTS {table}")

FROZEN_LIMITS = {"agents-md": 4000, "observational-memory": memory_observer.OBSERVATION_CHARS}


def observational_snapshot(db, data_dir, *, history_cutoff=None, exclude=None):
    cap = FROZEN_LIMITS["agents-md"]
    try:
        with (data_dir / "AGENTS.md").open(encoding="utf-8", newline="") as stream:
            rules = stream.read(cap + 1)
    except (FileNotFoundError, UnicodeError):
        rules = ""
    # A partial tag or line is never admitted as a standing rule.
    if len(rules) > cap:
        rules = rules[:cap].rpartition("\n")[0]
    rules = rules if rules.strip() and safe_text(rules) else ""
    read_only = exclude and db.execute("SELECT 1 FROM session_policy WHERE sid=?", (exclude,)).fetchone()
    observations, sources = ("", []) if read_only else memory_observer.render(db, history_cutoff=history_cutoff, exclude=exclude)
    return {"agents-md": rules, "observational-memory": observations, "observation_sources": sources}


def valid_frozen(profile):
    return (isinstance(profile, dict) and set(profile) == FROZEN_LIMITS.keys() | {"observation_sources"}
            and all(isinstance(profile[key], str) and len(profile[key]) <= cap and safe_text(profile[key])
                    for key, cap in FROZEN_LIMITS.items())
            and isinstance(profile["observation_sources"], list)
            and all(isinstance(sid, str) for sid in profile["observation_sources"]))



def freeze_in(db, sid, data_dir, *, history_cutoff=None):
    """Called after inserting the session in its creation transaction, including cold host writers."""
    if not db.in_transaction:
        raise RuntimeError("Freezing personal memory requires the session creation transaction.")
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_observations'").fetchone():
        return
    sections = observational_snapshot(db, data_dir, history_cutoff=history_cutoff, exclude=sid)
    db.execute("INSERT INTO memory_session_prefix(sid,sections) VALUES(?,?)",
               (sid, json.dumps(sections, ensure_ascii=False, separators=(",", ":"))))


MEMORY_SCHEMAS = [
    _tool("session_search", "Find raw historical turns with two to four distinctive keywords. Returns dated "
          "windows across sessions. Use read_session with a session label for exact details.",
          {"query": {"type": "string", "minLength": 1, "maxLength": 256},
           "limit": {"type": "integer", "minimum": 1, "maximum": 8}}, ["query"]),
    _tool("read_session", "Read complete raw historical turns, including recommendations, exact wording and "
          "captions. Select a session label such as s17 and optionally a range of logical turns.",
          {"session_label": {"type": "string", "maxLength": 96},
           "start_turn": {"type": "integer", "minimum": 1},
           "end_turn": {"type": "integer", "minimum": 1}}, ["session_label"]),
]


def _string(value, limit: int, name: str) -> str:
    if not isinstance(value, str) or len(value) > limit or not value.strip() or "\x00" in value:
        raise ValueError(f"{name} must be nonblank text of at most {limit} characters.")
    return value.strip()


class MemoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            _install(db)
            session_search.install(db)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    async def execute(self, name: str, params: dict, sid: str, *, question_date=None,
                      history_cutoff=None) -> tuple[str, str]:
        try:
            if name == "session_search":
                result = await asyncio.to_thread(self.session_search, sid, question_date=question_date,
                                                 history_cutoff=history_cutoff, **params)
            elif name == "read_session":
                result = await asyncio.to_thread(self.read_session, sid, history_cutoff=history_cutoff or question_date,
                                                 **params)
            else:
                raise ValueError("Unknown memory tool.")
        except (ValueError, TypeError) as exc:
            return "error", str(exc)
        return "completed", json.dumps(result, ensure_ascii=False, separators=(",", ":"))

    def index_history(self):
        with closing(self._connect()) as db, db:
            if not db.execute("SELECT 1 FROM memory_search_pending LIMIT 1").fetchone():
                return 0
            db.execute("BEGIN IMMEDIATE")
            return session_search.sync_index(db)

    def read_session(self, sid, *, session_label, start_turn=None, end_turn=None, history_cutoff=None):
        self.index_history()
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            return session_search.read_session(db, sid, session_label, start_turn, end_turn,
                                               history_cutoff=history_cutoff)

    def session_search(self, sid, *, query, limit=None, question_date=None, history_cutoff=None):
        query = _string(query, 256, "query")
        self.index_history()
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            return session_search.search(db, sid, query, 6 if limit is None else limit,
                                         history_cutoff=history_cutoff or question_date)

    def initial_prefix(self, sid):
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT sections FROM memory_session_prefix WHERE sid=?", (sid,)).fetchone()
            profile = json.loads(row[0]) if row else None
            return (profile if valid_frozen(profile) else
                    observational_snapshot(db, self.path.parent, exclude=sid))

    def current_prefix(self):
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            return observational_snapshot(db, self.path.parent)

    async def observe(self, provider, **options):
        return await memory_observer.observe_pending(self, provider, **options)

    async def reflect(self, provider, **options):
        return await memory_observer.reflect_if_needed(self, provider, **options)

    def pending_batches(self, *, history_cutoff=None):
        return memory_observer.pending_batches(self, history_cutoff=history_cutoff)

    def receipts(self):
        with closing(self._connect()) as db:
            return [json.loads(row[0]) for row in db.execute(
                "SELECT receipt FROM memory_observer_receipts ORDER BY id")]
