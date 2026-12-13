"""Durable session ledger. An execution holds exclusive() from recovery to turn/end."""

import fcntl
import json
import re
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

from .memory import SESSION_POLICY_SCHEMA, MEMORY_QA_RESCUE, freeze_in


class SessionEvent(TypedDict):
    seq: int
    type: str
    ts: str
    data: dict[str, Any]


Record = tuple[str, dict[str, Any]]
EVENT_TYPES = frozenset({
    "agent/spawned", "agent/started", "agent/message_sent", "agent/message_received",
    "agent/completed", "agent/failed", "agent/cancelled", "agent/closed",
    "turn/start", "step/start", "system/message", "user/message",
    "assistant/message", "assistant/attempt", "tool/call", "tool/result",
    "step/end", "turn/end", "mcp/discovery", "compaction/summary", "compaction/micro",
})
LEGACY_EVENT_TYPES = frozenset({
    "decision/result",
    "approval/request", "approval/decision", "cron/notification", "security/taint",
})


class BusyError(RuntimeError):
    """Another worker holds this session's execution lock."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_titles (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id),
    title TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    seq INTEGER NOT NULL CHECK(seq >= 1),
    type TEXT NOT NULL,
    ts TEXT NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY(session_id, seq)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS agent_inbox ON events(json_extract(data,'$.recipient'))
WHERE type='agent/message_sent';
CREATE UNIQUE INDEX IF NOT EXISTS agent_receipts ON events(session_id,json_extract(data,'$.message_id'))
WHERE type='agent/message_received';
CREATE INDEX IF NOT EXISTS agent_tree ON events(json_extract(data,'$.root_session_id'))
WHERE type='agent/spawned';
CREATE INDEX IF NOT EXISTS events_memory_qa ON events(session_id)
WHERE type='turn/start' AND json_extract(data,'$.memory_qa')=1;
CREATE TRIGGER IF NOT EXISTS events_contiguous BEFORE INSERT ON events
WHEN NEW.seq != (SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE session_id = NEW.session_id)
BEGIN SELECT RAISE(ABORT, 'session sequence gap'); END;
CREATE TRIGGER IF NOT EXISTS events_immutable_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'session events are immutable'); END;
CREATE TRIGGER IF NOT EXISTS events_immutable_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'session events are immutable'); END;
"""

_RETIRED_TRIGGERS = (
    "steering_turn_end", "cron_turn_open", "cron_turn_wait", "cron_turn_decided", "cron_turn_close",
    "cron_approval_closed", "inbox_turn_binding", "freeze_user_skills", "queue_procedure",
    "search_user", "search_answer", "memory_stop_on_taint", "memory_turn_open",
    "memory_drop_low_value", "memory_turn_close",
)


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_dir = self.path.with_name(self.path.name + ".locks")
        self._lock_dir.mkdir(mode=0o700, exist_ok=True)
        # Two connections switching a fresh database into WAL simultaneously can
        # deadlock during lock upgrade, even with a SQLite busy timeout.
        with (self._lock_dir / ".schema").open("ab") as init_lock:
            fcntl.flock(init_lock, fcntl.LOCK_EX)
            with closing(self._connect()) as conn, conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + SESSION_POLICY_SCHEMA)
                for name in _RETIRED_TRIGGERS:
                    conn.execute(f"DROP TRIGGER IF EXISTS {name}")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=FULL")
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _require(conn: sqlite3.Connection, sid: str) -> None:
        if not conn.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
            raise KeyError(sid)

    def create_session(self, *, sid: str | None = None, memory_mode="read_write", history_cutoff=None) -> dict[str, str]:
        if sid is not None and not re.fullmatch(r"sub_[0-9a-f]{32}", sid):
            raise ValueError("Invalid child session ID")
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            return self.create_session_in(conn, sid=sid, memory_mode=memory_mode, history_cutoff=history_cutoff)

    def create_session_in(self, conn, *, sid=None, memory_mode="read_write", history_cutoff=None):
        """Create the session with its memory mode and initial snapshot."""
        if not conn.in_transaction:
            raise RuntimeError("Session creation requires a transaction.")
        if sid is not None and not re.fullmatch(r"(?:sub_|fu_)?[0-9a-f]{32}", sid):
            raise ValueError("Invalid session ID")
        if memory_mode not in {"read_only", "read_write"}:
            raise ValueError("Unknown memory mode")
        session = {"id": sid or uuid4().hex, "created_at": _now()}
        conn.execute("INSERT INTO sessions(id,created_at) VALUES (:id,:created_at)", session)
        if memory_mode == "read_only":
            conn.execute("INSERT INTO session_policy VALUES (?,?)", (session["id"], memory_mode))
        if not session["id"].startswith("sub_"):
            freeze_in(conn, session["id"], self.path.parent, history_cutoff=history_cutoff)
        return session

    def memory_mode(self, sid):
        with closing(self._connect()) as conn:
            self._require(conn, sid)
            row = conn.execute("SELECT memory_mode FROM session_policy WHERE sid=?", (sid,)).fetchone()
            return row[0] if row else "read_write"

    def list_sessions(self) -> list[dict[str, str]]:
        with closing(self._connect()) as conn:
            return [dict(row) for row in conn.execute(
                "SELECT id, created_at FROM sessions ORDER BY created_at DESC, id"
            )]

    def session_previews(self):
        """Read only the opening prompt for each session, in list order."""
        with closing(self._connect()) as conn:
            return conn.execute("""
                SELECT id, created_at, title, EXISTS (
                    SELECT 1 FROM events WHERE session_id = sessions.id AND type = 'turn/end'
                        AND json_extract(data, '$.status') = 'completed'
                ) AS completed, (
                    SELECT substr(json_extract(data, '$.content'), 1, 256)
                    FROM events WHERE session_id = sessions.id AND type = 'user/message'
                        AND json_extract(data, '$.source') IS NOT 'host'
                    ORDER BY seq LIMIT 1
                ) AS prompt
                FROM sessions LEFT JOIN session_titles ON session_titles.session_id = sessions.id
                ORDER BY created_at DESC, id
            """).fetchall()

    def first_exchange(self, sid):
        """A continued turn uses the preceding user input, not tool or host messages."""
        with closing(self._connect()) as conn:
            ends = conn.execute("""
                SELECT seq FROM events WHERE session_id=? AND type='turn/end'
                    AND json_extract(data,'$.status')='completed' ORDER BY seq LIMIT 2
            """, (sid,)).fetchall()
            if len(ends) != 1:
                return None
            params = (sid, ends[0]["seq"])
            question = conn.execute("""
                SELECT substr(json_extract(data,'$.content'),1,1200) FROM events
                WHERE session_id=? AND seq<? AND type='user/message'
                    AND json_extract(data,'$.source') IS NOT 'host' ORDER BY seq DESC LIMIT 1
            """, params).fetchone()
            answer = conn.execute("""
                SELECT substr(json_extract(data,'$.message.content'),1,1200) FROM events
                WHERE session_id=? AND seq<? AND type='assistant/message' ORDER BY seq DESC LIMIT 1
            """, params).fetchone()
            if question and answer:
                return {"question": question[0], "answer": answer[0]}

    def save_title(self, sid, title):
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT INTO session_titles VALUES (?, ?) ON CONFLICT(session_id) DO NOTHING",
                         (sid, title))

    @contextmanager
    def exclusive(self, sid: str) -> Iterator[None]:
        with closing(self._connect()) as conn:
            self._require(conn, sid)
        # Keep lock files across releases. Unlinking lets a concurrent opener lock a
        # different inode. The kernel releases our lock on close, including SIGKILL.
        with (self._lock_dir / sid).open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BusyError("Session already running") from exc
            yield

    def append_many(self, sid: str, records: Sequence[Record]) -> list[SessionEvent]:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            return self.append_in(conn, sid, records)

    def append_in(self, conn: sqlite3.Connection, sid: str, records: Sequence[Record]) -> list[SessionEvent]:
        """Append under the caller's write transaction, including any dependent state update."""
        if not conn.in_transaction:
            raise RuntimeError("Event append requires a transaction.")
        committed: list[SessionEvent] = []
        self._require(conn, sid)
        last = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM events WHERE session_id=?", (sid,)
        ).fetchone()[0]
        for seq, (kind, data) in enumerate(records, last + 1):
            if kind not in EVENT_TYPES or not isinstance(data, dict):
                raise ValueError("Invalid session event")
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
            ts = _now()
            conn.execute(
                "INSERT INTO events (session_id,seq,type,ts,data) VALUES (?,?,?,?,?)",
                (sid, seq, kind, ts, payload),
            )
            committed.append(SessionEvent(seq=seq, type=kind, ts=ts, data=json.loads(payload)))
        return committed

    def events(self, sid: str) -> list[SessionEvent]:
        with closing(self._connect()) as conn:
            return self._events_in(conn, sid)

    def _events_in(self, conn, sid):
        self._require(conn, sid)
        rows = conn.execute("SELECT seq,type,ts,data FROM events WHERE session_id=? ORDER BY seq", (sid,))
        return [SessionEvent(seq=r["seq"], type=r["type"], ts=r["ts"], data=json.loads(r["data"])) for r in rows]

    def start_step(self, sid: str, turn: int, step: int,
                   build: Callable[[sqlite3.Connection], dict]) -> SessionEvent:
        """Validate current source access and freeze the request in one transaction."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            data = {"turn": turn, "step": step, **build(conn)}
            return self.append_in(conn, sid, [("step/start", data)])[0]

    def snapshot(self, sid: str) -> list[SessionEvent]:
        """Repair an abandoned tail under the lease, or read a live committed prefix."""
        try:
            with self.exclusive(sid):
                events = self.events(sid)
                records = _repair_records(events, "interrupted")
                return events + self.append_many(sid, records) if records else events
        except BusyError:
            return self.events(sid)

    def repair(self, sid: str, status: str = "interrupted") -> list[SessionEvent]:
        """Append missing settlements under the caller's exclusive execution lock."""
        if status not in {"interrupted", "cancelled", "timeout"}:
            raise ValueError("Unsupported repair status")
        records = _repair_records(self.events(sid), status)
        return self.append_many(sid, records) if records else []


def _repair_records(events: Sequence[SessionEvent], status: str) -> list[Record]:
    """Close the last durable turn. Outage wall time says nothing about active work."""
    start = next((i for i in reversed(range(len(events))) if events[i]["type"] == "turn/start"), None)
    if start is None:
        return []
    tail = events[start:]
    turn = tail[0]["data"]["turn"]
    if any(e["type"] == "turn/end" for e in tail):
        return []
    steps: dict[int, list[SessionEvent]] = {}
    for event in tail:
        step = event["data"].get("step")
        if step is not None:
            steps.setdefault(step, []).append(event)

    records: list[Record] = []
    final_answer = False
    tool_status = "unknown" if status == "interrupted" else status
    for step, entries in steps.items():
        scope = {"turn": turn, "step": step, "synthetic": True}
        kinds = {e["type"] for e in entries}
        if "step/start" not in kinds:
            continue
        assistant = next((e["data"]["message"] for e in entries if e["type"] == "assistant/message"), None)
        calls = {e["data"]["call_id"]: e["data"] for e in entries if e["type"] == "tool/call"}
        approved = {
            e["data"]["call_id"] for e in entries
            if e["type"] == "approval/decision" and e["data"]["decision"] == "approved"
        }
        legacy_requests = {e["data"]["call_id"] for e in entries if e["type"] == "approval/request"}
        results = {e["data"]["call_id"] for e in entries if e["type"] == "tool/result"}
        # Preserve the model's declaration order, including for partially saved imports.
        declared = (assistant or {}).get("tool_calls") or []
        call_ids = [call["id"] for call in declared]
        for call in declared:
            if call["id"] not in calls:
                records.append(("tool/call", {
                    **scope, "call_id": call["id"], "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }))
        call_ids.extend(sorted(calls.keys() - set(call_ids)))
        for call_id in call_ids:
            if call_id not in results:
                call = calls.get(call_id, {})
                # Old pending decisions have no executable continuation in v2.
                skipped = (not tail[0]["data"].get("ledger_version")
                           and (call.get("risk") == "approval" or call_id in legacy_requests)
                           and call_id not in approved)
                content = (
                    "Tool was not executed. No human approval was granted." if skipped else
                    "Tool execution was interrupted. Its outcome is unknown. "
                    "Check workspace state before repeating any action."
                )
                records.append(("tool/result", {
                    **scope, "call_id": call_id, "status": "skipped" if skipped else tool_status,
                    "tool_ms": None, "content": content,
                }))
        final_answer = bool(assistant and not call_ids and not any(
            e["type"] == "step/end" and e["data"].get("reason") == MEMORY_QA_RESCUE for e in entries))
        settled = assistant is not None and all(call_id in results for call_id in call_ids)
        step_status = "completed" if settled else status
        if "step/end" not in kinds:
            if assistant is None:
                attempts = [e["data"] for e in entries if e["type"] == "assistant/attempt"]
                if not attempts or attempts[-1]["status"] == "retrying":
                    records.append(("assistant/attempt", {
                        **scope, "attempt": len(attempts) + 1, "status": status,
                        "error": {"kind": status, "message": "Model attempt had no durable settlement."},
                        "partial": None, "stream": [], "timing": {}, "usage": {},
                    }))
            records.append(("step/end", {**scope, "status": step_status}))
    records.append(("turn/end", {
        "turn": turn, "synthetic": True, "status": "completed" if final_answer else status,
    }))
    return records
