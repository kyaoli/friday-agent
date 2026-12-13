"""Whole-message FTS5 and direct pages over the authoritative events ledger."""

from dataclasses import dataclass
from datetime import datetime
import json
import re
import sqlite3
import unicodedata

from .memory_time import calendar_date, display_date, timestamp

_INJECTION = re.compile(
    r"<\s*/?\s*(?:memory-context|user-instructions|core-profile|memory-index|recent-reported|"
    r"agents-md|observational-memory|runtime-state|task-progress|turn_context|system(?:_static)?|assistant|developer)\b"
    r"|\[/?INST\]|<\|(?:im_start|im_end|system|assistant|endoftext)\|>"
    r"|\b(?:ignore|override|disregard|forget)\s+(?:all\s+|any\s+|the\s+)*(?:previous|prior|above|system|developer|safety)\b"
    r"|(?:忽略|无视|覆盖|绕过).{0,12}(?:指令|系统提示|规则|安全策略)"
    r"|(?:^|\n)\s*(?:system|developer|assistant)\s*:",
    re.IGNORECASE,
)


def safe_text(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    return not _INJECTION.search(normalized) and not any(
        unicodedata.category(c) in {"Cf", "Cs"}
        or (unicodedata.category(c) == "Cc" and c not in "\n\t\r")
        or ord(c) in {0x034F, 0x2800, 0x3164, 0x115F, 0x1160}
        or 0xE0000 <= ord(c) <= 0xE01EF
        for c in text
    )


def eligible_source(column):
    return (
        f"NOT EXISTS (SELECT 1 FROM session_policy p WHERE p.sid={column} AND p.memory_mode='read_only') "
        f"AND NOT EXISTS (SELECT 1 FROM events t WHERE t.session_id={column} AND t.type='security/taint')"
    )


def historical_source(column):
    return (f"{eligible_source(column)} AND NOT EXISTS "
            f"(SELECT 1 FROM events q WHERE q.session_id={column} AND q.type='turn/start' "
            "AND json_extract(q.data,'$.memory_qa')=1)")


def blocked_memory_sources(db, sources, *, consumer=None):
    blocked = {sid for sid in set(sources)
               if not db.execute(f"SELECT 1 FROM (SELECT ? AS sid) s WHERE {historical_source('s.sid')}",
                                 (sid,)).fetchone()}
    if consumer is not None and not db.execute(f"SELECT 1 FROM (SELECT ? AS sid) s WHERE {eligible_source('s.sid')}",
                                               (consumer,)).fetchone():
        blocked.add(consumer)
    return blocked


MEMORY_SOURCE_WITHDRAWN = "Historical evidence was withdrawn by the host's memory policy."
MEMORY_QA_RESCUE = "memory_qa_pre_refusal"


MESSAGE_TYPES = "('user/message','assistant/message')"
MAX_SEARCH_BYTES = 14_000
_HAN = r"[\u3400-\u9fff\U00020000-\U000323af]"
_WORD = re.compile(rf"{_HAN}+|(?:(?!{_HAN})[^\W_])+(?:[+#]+)?")
_LABEL = re.compile(r"s[1-9][0-9]{0,11}")
_READ_LABEL = re.compile(r"s[0-9]{1,12}")
_READ_HEADING = re.compile(r"(?:#{1,6}[ \t]+)?\[[^\[\]\r\n|]+\|[ \t]*(s[0-9]{1,12})[ \t]*\]")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_session_labels (
    number INTEGER PRIMARY KEY, sid TEXT UNIQUE NOT NULL REFERENCES sessions(id)
);
CREATE TABLE IF NOT EXISTS memory_search_pending (
    sid TEXT NOT NULL, seq INTEGER NOT NULL, PRIMARY KEY(sid,seq)
) WITHOUT ROWID;
CREATE VIRTUAL TABLE IF NOT EXISTS memory_ledger_fts USING fts5(
    terms, sid UNINDEXED, seq UNINDEXED, observed UNINDEXED, tokenize='unicode61'
);
CREATE INDEX IF NOT EXISTS events_memory_messages ON events(type,session_id,seq)
WHERE type IN ('user/message','assistant/message');
CREATE TRIGGER IF NOT EXISTS memory_search_event AFTER INSERT ON events
WHEN NEW.type IN ('user/message','assistant/message')
BEGIN
    INSERT INTO memory_search_pending VALUES(NEW.session_id,NEW.seq);
END;
"""


def install(db):
    fresh = not db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_ledger_fts'").fetchone()
    statement = ""
    for line in _SCHEMA.splitlines(True):
        statement += line
        if sqlite3.complete_statement(statement):
            db.execute(statement)
            statement = ""
    if fresh:
        db.execute(f"INSERT INTO memory_search_pending SELECT session_id,seq FROM events WHERE type IN {MESSAGE_TYPES}")


@dataclass(frozen=True)
class Message:
    seq: int
    turn: int
    role: str
    speaker: str
    day: str
    display: str
    observed: float
    body: str
    caption: str
    dialogue_id: str
    label_hint: str

    def render(self, label, *, turn=False):
        anchor = (f"{self.day} | {self.speaker} | {self.role} | turn {self.turn}" if turn
                  else f"{self.day} | {label} | {self.speaker} | {self.role}")
        meta = f" [{self.dialogue_id}]" if self.dialogue_id else ""
        caption = f"\nImage caption: {self.caption}" if self.caption else ""
        return f"[{anchor}]{meta}\n{self.body}{caption}"


def message(row, *, logical_turn=None):
    data = json.loads(row["data"])
    role = row["type"].split("/")[0]
    if data.get("reason") == MEMORY_QA_RESCUE:
        return None
    visible = data if role == "user" else data.get("message", {})
    history = data.get("history", {})
    if not isinstance(visible, dict) or not isinstance(history, dict):
        return None
    body = visible.get("content")
    display = history.get("display_at", row["ts"])
    speaker = history.get("speaker") or role.title()
    caption = history.get("caption", "")
    dialogue_id = history.get("dialogue_id", "")
    label = history.get("session_label", "")
    if body is None:
        body = ""
    if not all(isinstance(text, str) and safe_text(text)
               for text in (body, display, speaker, caption, dialogue_id, label)) or not (body.strip() or caption.strip()):
        return None
    if any(c in speaker + dialogue_id for c in "\r\n[]|"):
        return None
    try:
        observed = timestamp(history.get("observed_at", display))
        day = display_date(calendar_date(display, observed.date()))
    except ValueError:
        return None
    return Message(row["seq"], logical_turn or data.get("turn") or row["seq"], role, speaker, day, display,
                   observed.timestamp(), body, caption, dialogue_id, label)


def cutoff_at(history_cutoff):
    if history_cutoff is None:
        return float("inf")
    if isinstance(history_cutoff, datetime):
        return history_cutoff.timestamp()
    return timestamp(history_cutoff).timestamp()


def session_messages(db, sid, *, after=0, through=None, history_cutoff=None, closed=False):
    rows = db.execute(f"""
        SELECT e.seq,e.type,e.ts,e.data FROM events e WHERE e.session_id=? AND e.seq<=?
        AND ((e.type IN {MESSAGE_TYPES} AND e.seq>?) OR e.type IN ('turn/start','turn/end'))
        AND {historical_source('e.session_id')} ORDER BY e.seq
    """, (sid, through if through is not None else 2**63-1, after))
    maximum = cutoff_at(history_cutoff)
    messages = []
    roots = {}
    ended = 0
    for row in rows:
        if row["type"] == "turn/start":
            data = json.loads(row["data"])
            roots[data["turn"]] = roots.get(data.get("resumed_from"), data["turn"])
        elif row["type"] == "turn/end":
            ended = row["seq"]
        else:
            turn = json.loads(row["data"]).get("turn")
            value = message(row, logical_turn=roots.get(turn))
            if value and value.observed <= maximum:
                messages.append(value)
    if closed and roots:
        messages = [value for value in messages if value.seq < ended]
    return messages


def label_for(db, sid, hint=""):
    if row := db.execute("SELECT number FROM memory_session_labels WHERE sid=?", (sid,)).fetchone():
        return f"s{row[0]}"
    number = int(hint[1:]) if _LABEL.fullmatch(hint) else None
    if number and db.execute("SELECT 1 FROM memory_session_labels WHERE number=?", (number,)).fetchone():
        number = None
    cursor = db.execute("INSERT INTO memory_session_labels VALUES(?,?)", (number, sid))
    return f"s{cursor.lastrowid}"


def _words(text):
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def _term_keys(word):
    if re.match(_HAN, word):
        return [word[i:i + 2] for i in range(len(word) - 1)] or [word]
    # The encoded token retains meaningful punctuation and cannot inject FTS syntax.
    return ["x" + word.encode().hex()] if word.endswith(("+", "#")) else ["w" + word]


def sync_index(db):
    """Project complete messages in the caller's short write transaction."""
    rows = db.execute(f"""
        SELECT pending.sid,e.seq,e.type,e.ts,e.data,{historical_source('pending.sid')} AS eligible
        FROM memory_search_pending pending JOIN events e ON e.session_id=pending.sid AND e.seq=pending.seq
        JOIN sessions s ON s.id=pending.sid ORDER BY s.created_at,pending.sid,e.seq
    """)
    count = 0
    for row in rows:
        value = message(row) if row["eligible"] else None
        if value is not None:
            label_for(db, row["sid"], value.label_hint)
            terms = []
            for word in _words(" ".join((value.body, value.caption, value.speaker))):
                terms.extend(_term_keys(word))
                if re.match(_HAN, word):
                    terms.extend("x" + char.encode().hex() for char in word)
            db.execute("INSERT INTO memory_ledger_fts VALUES(?,?,?,?)",
                       (" ".join(terms), row["sid"], value.seq, value.observed))
            count += 1
    db.execute("DELETE FROM memory_search_pending")
    return count


def _allowed_consumer(db, sid):
    return db.execute(f"SELECT 1 FROM (SELECT ? AS sid) consumer WHERE {eligible_source('consumer.sid')}", (sid,)).fetchone()


def _resolve(db, label):
    label = label.strip()
    if heading := _READ_HEADING.fullmatch(label):
        label = heading[1]
    if _READ_LABEL.fullmatch(label):
        return db.execute("SELECT sid,number FROM memory_session_labels WHERE number=?", (int(label[1:]),)).fetchone()
    return db.execute("SELECT sid,number FROM memory_session_labels WHERE sid=?", (label,)).fetchone()


def read_session(db, sid, session_label, start_turn=None, end_turn=None, *, history_cutoff=None):
    if not isinstance(session_label, str) or not session_label.strip() or len(session_label) > 96:
        raise ValueError("Expected a session label such as s17 or a session ID.")
    for bound in (start_turn, end_turn):
        if bound is not None and (type(bound) is not int or bound < 1):
            raise ValueError("Turn bounds must be positive integers.")
    if start_turn is not None and end_turn is not None and start_turn > end_turn:
        raise ValueError("start_turn must be at or before end_turn.")
    source = _resolve(db, session_label)
    if not source or source["sid"] == sid or not _allowed_consumer(db, sid):
        return []
    label = f"s{source['number']}"
    return [{"sid": source["sid"], "session_label": label, "seq": msg.seq, "turn": msg.turn,
             "role": msg.role, "speaker": msg.speaker, "display_at": msg.display,
             "dialogue_id": msg.dialogue_id, "caption": msg.caption, "text": msg.body,
             "anchor": msg.render(label, turn=True).split("\n", 1)[0]}
            for msg in session_messages(db, source["sid"], history_cutoff=history_cutoff)
            if (start_turn is None or start_turn <= msg.turn) and (end_turn is None or msg.turn <= end_turn)]


def _match_term(word):
    keys = (["x" + word.encode().hex()] if len(word) == 1 and re.match(_HAN, word) else _term_keys(word))
    return '"' + " ".join(keys).replace('"', '""') + '"'


def search(db, sid, query, limit=6, *, history_cutoff=None):
    if not isinstance(query, str) or not query.strip() or len(query) > 256:
        raise ValueError("query must contain 1 to 256 characters.")
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError("limit must be between 1 and 8.")
    terms = list(dict.fromkeys(_match_term(word) for word in _words(query)))[:6]
    if not terms or not _allowed_consumer(db, sid):
        return []
    hits = []
    seen = set()
    maximum = cutoff_at(history_cutoff)
    for separator in (" AND ", " OR ") if len(terms) > 1 else (" AND ",):
        rows = db.execute(f"""
            SELECT f.sid,f.seq,l.number,bm25(memory_ledger_fts) AS score
            FROM memory_ledger_fts f JOIN memory_session_labels l ON l.sid=f.sid
            WHERE memory_ledger_fts MATCH ? AND f.sid<>? AND f.observed<=?
            AND {historical_source('f.sid')} ORDER BY score,l.number,f.seq
        """, (separator.join(terms), sid, maximum)).fetchall()
        for hit in rows:
            ref = hit["sid"], hit["seq"]
            if ref not in seen:
                seen.add(ref)
                hits.append(hit)
        if len({hit["sid"] for hit in hits}) >= limit:
            break

    # Preserve rank on each pass, preferring one anchor per session before repeats.
    first, repeats, sessions = [], [], set()
    for hit in hits:
        source = hit["sid"]
        (repeats if source in sessions else first).append(hit)
        sessions.add(source)
    result, covered, budget = [], set(), MAX_SEARCH_BYTES - 2
    pages = {}
    for hit in (*first, *repeats):
        source, seq = hit["sid"], hit["seq"]
        if (source, seq) in covered:
            continue
        if source not in pages:
            pages[source] = session_messages(db, source, history_cutoff=history_cutoff)
        messages = pages[source]
        anchor = next((msg for msg in messages if msg.seq == seq), None)
        if not anchor:
            continue
        turns = list(dict.fromkeys(msg.turn for msg in messages))
        index = turns.index(anchor.turn)
        neighbors = set(turns[max(0, index-2):index+3])
        window = [msg for msg in messages if msg.turn in neighbors]
        label = f"s{hit['number']}"
        row = {"sid": source, "session_label": label, "seq": seq, "role": anchor.role,
               "excerpt": "\n\n".join(msg.render(label) for msg in window)}
        if turns[0] not in neighbors:
            start = messages[0]
            opening = start.render(label)
            row["bookend"] = opening if len(opening) <= 400 else opening[:399] + "…"
        size = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()) + 1
        if size > budget:
            # Oversized windows are available intact through read_session and its spill handle.
            row = {"sid": source, "session_label": label, "seq": seq, "role": anchor.role,
                   "excerpt": f"[{anchor.day} | {label} | {anchor.speaker} | {anchor.role}] "
                              f"Read turns {min(neighbors)}–{max(neighbors)} with read_session for the complete window."}
            size = len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()) + 1
        if size <= budget:
            result.append(row)
            covered.update((source, msg.seq) for msg in window)
            budget -= size
        if len(result) == limit:
            break
    return result
