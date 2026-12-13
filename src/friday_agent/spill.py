"""Private, session-scoped UTF-8 tool output. A handle never names a workspace path."""

from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from uuid import uuid4

from .memory import blocked_memory_sources
from .tools import FILE_FLAGS, _tool, open_directory

DEFAULT_READ = 4096
MAX_READ = 8192
READ_SPILL_SCHEMA = _tool(
    "read_spill", "Read part of a large tool result from this session by handle. Offsets count Unicode characters. "
    "Read only needed ranges; batch independent ranges in one step rather than paging serially.",
    {"handle": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
     "limit": {"type": "integer", "minimum": 1, "maximum": MAX_READ, "default": DEFAULT_READ}}, ["handle"],
)


class SpillStore:
    def __init__(self, data_root: Path, sid: str):
        if not re.fullmatch(r"(?:(?:cron|sub|fu)_)?[a-f0-9]{32}", sid):
            raise ValueError("Invalid spill session.")
        self.root = Path(data_root) / "spills" / sid
        self._ledger = Path(data_root) / "sessions.sqlite3"
        self._sid = sid

    def put(self, content: str, threshold: int) -> tuple[str, dict]:
        """Only return a handle after the bytes and directory entry are durable."""
        handle = "spill_" + uuid4().hex
        data = content.encode("utf-8")
        with open_directory(self.root, create=True) as parent:
            fd = os.open(handle, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.fsync(parent)
            except BaseException:
                os.unlink(handle, dir_fd=parent)
                raise
        meta = {"handle": handle, "chars": len(content), "sha256": sha256(data).hexdigest()}
        budget = min(1024, threshold // 2)
        preview = content[:budget]
        while len(json.dumps(preview, ensure_ascii=False)) - 2 > budget:
            preview = preview[:len(preview) // 2]
        message = json.dumps({"read_spill": handle, "chars": len(content), "preview": preview}, ensure_ascii=False)
        return message, meta

    def read(self, handle: str, offset: int = 0, limit: int = DEFAULT_READ) -> str:
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_READ:
            raise ValueError(f"Expected a nonnegative character offset and a limit of 1 to {MAX_READ}.")
        if isinstance(handle, str) and re.fullmatch(r"event_[1-9]\d{0,15}", handle, re.ASCII):
            try:
                with closing(sqlite3.connect(self._ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                    row = db.execute("""SELECT data FROM events
                        WHERE session_id=? AND seq=? AND type='tool/result'""",
                                     (self._sid, int(handle[6:]))).fetchone()
            except sqlite3.Error:
                row = None
            if row is None:
                raise ValueError("Tool result is unavailable in this session.")
            result = json.loads(row[0])
            if result.get("memory_sources"):
                raise ValueError("Use session_search to read bounded historical evidence.")
            return result["content"][offset:offset + limit]
        if not isinstance(handle, str) or not re.fullmatch(r"spill_[a-f0-9]{32}", handle):
            raise ValueError("Invalid spill handle.")
        if self._ledger.exists():
            with closing(sqlite3.connect(self._ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                row = db.execute("""SELECT data FROM events WHERE session_id=? AND type='tool/result'
                                    AND json_extract(data,'$.spill.handle')=?""", (self._sid, handle)).fetchone()
                sources = json.loads(row[0]).get("memory_sources") if row else None
                if sources and blocked_memory_sources(db, sources, consumer=self._sid):
                    raise ValueError("Historical evidence was withdrawn.")
        try:
            with open_directory(self.root) as parent:
                fd = os.open(handle, FILE_FLAGS, dir_fd=parent)
            with os.fdopen(fd, "r", encoding="utf-8", newline="") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Invalid spill file.")
                if offset >= info.st_size:
                    return ""
                while offset:
                    skipped = stream.read(min(offset, 8192))
                    if not skipped:
                        return ""
                    offset -= len(skipped)
                return stream.read(limit)
        except OSError:
            raise ValueError("Spill handle is unavailable in this session.") from None
