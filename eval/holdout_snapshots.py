"""Prepare private, QA-only copies of the frozen Route 2 SQLite histories."""

import asyncio
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from friday_agent.context import standing_rules, static_prefix
from friday_agent.memory import MemoryStore, observational_snapshot
from friday_agent.memory_time import timestamp
from friday_agent.replay import replay
from friday_agent.runtime import Runtime
from friday_agent.session_search import historical_source, read_session
from friday_agent.store import Store, _RETIRED_TRIGGERS

from .longmemeval_data import read_manifest


_COUNTS = {"locomo": 10, "longmemeval": 28}
_ARMS = ("friday_v2", "friday_memory_v2")
_DB = "sessions.sqlite3"
_AUDIT = "holdout-snapshot-audit.json"


def _discover(root):
    for dataset, count in _COUNTS.items():
        candidates = [root / dataset / arm for arm in _ARMS if (root / dataset / arm).is_dir()]
        if len(candidates) != 1:
            raise ValueError(f"Expected one cached Friday arm for {dataset} in {root}.")
        arm, = candidates
        paths = sorted(arm.glob(f"*/route2/{_DB}"))
        if len(paths) != count or any(not path.is_file() for path in paths):
            raise ValueError(f"Expected {count} cached {dataset} databases under {arm}, found {len(paths)}.")
        yield dataset, arm.name, paths


def _metadata(stat):
    return stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _stamp(path):
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return None
    with stream:
        before = _metadata(os.fstat(stream.fileno()))
        digest = file_digest(stream, "sha256").hexdigest()
        if before != _metadata(path.stat()):
            raise ValueError(f"Source file changed while reading {path}.")
        return before, digest


def _source_files(database):
    names = (_DB, f"{_DB}-wal", f"{_DB}-shm", f"{_DB}-journal", "AGENTS.md")
    return {name: _stamp(database.with_name(name)) for name in names}


def _copy_checked(source, target, stamp):
    shutil.copyfile(source, target)
    if _stamp(target)[1] != stamp[1]:
        raise ValueError(f"Source file changed during copy of {source}.")


@contextmanager
def _source_db(database, stamps, scratch):
    wal = stamps[f"{_DB}-wal"]
    journal = stamps[f"{_DB}-journal"]
    if journal and journal[0][3]:
        raise ValueError(f"Unexpected rollback journal next to frozen source {database}.")
    with TemporaryDirectory(dir=scratch) as temporary:
        if wal and wal[0][3]:
            # SQLite can create or update SHM even when opening a WAL database in
            # mode=ro. Give it a private DB/WAL pair and let it rebuild SHM there.
            staged = Path(temporary) / _DB
            for path in (database, database.with_name(f"{_DB}-wal")):
                _copy_checked(path, staged.with_name(path.name), stamps[path.name])
            uri = staged.as_uri() + "?mode=ro"
        else:
            uri = database.as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            yield db


def _retired(db):
    return {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='trigger'")} & set(_RETIRED_TRIGGERS)


def _receipts(db):
    return [tuple(row) for row in db.execute("SELECT id, CAST(receipt AS BLOB) FROM memory_observer_receipts ORDER BY id")]


def _qa_turns(db):
    return db.execute("""
        SELECT session_id, json_extract(data,'$.history_cutoff') AS cutoff FROM events
        JOIN (SELECT session_id, min(seq) AS seq FROM events
              WHERE type='turn/start' AND json_extract(data,'$.memory_qa')=1
              GROUP BY session_id) qa USING (session_id,seq)
        ORDER BY session_id
    """).fetchall()


def _historical_cutoff(db, dataset, history_id):
    if dataset == "locomo":
        dates = db.execute("SELECT DISTINCT json_extract(data,'$.history.observed_at') FROM events "
                           "WHERE type IN ('user/message','assistant/message') "
                           "AND json_type(data,'$.history.observed_at')='text'")
        return max(timestamp(date) for date, in dates).isoformat()
    date, = [case["question_date"] for case in read_manifest("holdout")["questions"]
             if case["question_id"] == history_id]
    return timestamp(date).replace(hour=23, minute=59, second=59, microsecond=999999).isoformat()


def _frozen_bytes(db, sid):
    row = db.execute("SELECT CAST(sections AS BLOB) FROM memory_session_prefix WHERE sid=?", (sid,)).fetchone()
    if row is None:
        raise ValueError("A QA session is missing its retained startup memory.")
    return row[0]


def _historical_profiles(db, qa_turns, dataset, history_id):
    fallback = _historical_cutoff(db, dataset, history_id) if any(cutoff is None for _, cutoff in qa_turns) else None
    profiles = {}
    for sid, cutoff in qa_turns:
        profiles.setdefault(cutoff or fallback, []).append((sid, _frozen_bytes(db, sid)))
    return profiles


def _cutoffs(db, historical):
    # Zone 1's historical filter uses observed_at <= cutoff on each observation.
    # Check every interval boundary, even for legacy QA turns with no cutoff saved.
    cutoffs = {datetime.min.replace(tzinfo=UTC).isoformat()}
    cutoffs.update(historical)
    for observed, in db.execute("SELECT DISTINCT observed_at FROM memory_observations"):
        # Round up when this database's timestamp falls between datetime's microseconds.
        whole = datetime.fromtimestamp(observed, UTC)
        if whole.timestamp() < observed:
            whole += datetime.resolution
        cutoffs.add(whole.isoformat())
    return [*sorted(cutoffs), None]


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _digest(chunks):
    digest = sha256()
    for chunk in chunks:
        digest.update(len(chunk).to_bytes(8, "big"))
        digest.update(chunk)
    return digest.hexdigest()


def _verify_qa_isolation(db, old_qa, consumer):
    old_qa = set(old_qa)
    for table in ("memory_ledger_fts", "memory_observations", "memory_observation_sources", "memory_observer_cursor"):
        if old_qa.intersection(row[0] for row in db.execute(f"SELECT DISTINCT sid FROM {table}")):
            raise ValueError(f"A prior QA session was projected into {table}.")
    for sid in old_qa:
        if db.execute(f"SELECT 1 FROM (SELECT ? AS sid) s WHERE {historical_source('s.sid')}", (sid,)).fetchone():
            raise ValueError("A prior QA session remains eligible as historical memory.")
        if read_session(db, consumer, sid):
            raise ValueError("A prior QA session remains readable via history tools.")


class _ScriptedProvider:
    model = "offline-snapshot-probe"

    def __init__(self):
        self.prefixes = []

    async def stream(self, request):
        self.prefixes.append(request["messages"][0]["content"])
        yield {"choices": [{"delta": {"content": "Offline snapshot probe."}, "finish_reason": "stop"}]}


async def _runtime_probe(target, cutoff, profile, receipts):
    # Run and replay a committed QA turn on a disposable copy of the audited clone.
    with TemporaryDirectory(dir=target.parent) as temporary:
        root = Path(temporary)
        with closing(sqlite3.connect(target.as_uri() + "?mode=ro", uri=True)) as clone, \
                closing(sqlite3.connect(root / _DB)) as probe:
            clone.backup(probe)
        rules = target.with_name("AGENTS.md")
        if rules.is_file():
            shutil.copyfile(rules, root / rules.name)
        provider = _ScriptedProvider()
        runtime = Runtime(root, provider=provider, model=provider.model, workspace=root / "probe-workspace")
        try:
            sid = runtime.store.create_session(history_cutoff=cutoff)["id"]
            base = standing_rules(root, runtime.workspace_for(sid)) or None
            prefix = static_prefix(profile, base)
            status = await runtime.run_turn(sid, "Offline snapshot probe.", memory_qa=1, history_cutoff=cutoff)
            events = runtime.store.events(sid)
            if (status != "completed" or provider.prefixes != [prefix]
                    or runtime.memory.initial_prefix(sid) != profile or not replay(events)["verified"]):
                raise ValueError("The v2 QA runtime could not start with the verified frozen prefix and replay its turn.")
            with closing(runtime.store._connect()) as db:
                if _receipts(db) != receipts:
                    raise ValueError("Observer receipts changed during the QA runtime probe.")
        finally:
            await runtime.close()


def _audit(source, original, target, dataset):
    store = Store(target)
    memory = MemoryStore(target)
    memory.index_history()
    source_receipts = _receipts(original)
    qa_turns = _qa_turns(original)
    old_qa = {row["session_id"] for row in qa_turns}
    historical = _historical_profiles(original, qa_turns, dataset, source.parent.parent.name)
    cutoffs = _cutoffs(original, historical)

    zone1_bytes = []
    with closing(store._connect()) as db:
        if _retired(db):
            raise ValueError("Retired event triggers remain on the clone.")
        if _receipts(db) != source_receipts:
            raise ValueError("Observer receipts changed while opening the clone.")
        if _qa_turns(db) != qa_turns:
            raise ValueError("Prior QA sessions changed while opening the clone.")
        db.execute("BEGIN IMMEDIATE")
        try:
            for cutoff in cutoffs:
                profile = observational_snapshot(original, source.parent, history_cutoff=cutoff)
                sid = store.create_session_in(db, history_cutoff=cutoff)["id"]
                frozen = _frozen_bytes(db, sid)
                if frozen != _bytes(profile) or old_qa.intersection(profile["observation_sources"]):
                    raise ValueError("Frozen Zone 1 bytes or source eligibility differ from the frozen history.")
                for old_sid, saved in historical.get(cutoff, ()):
                    if _frozen_bytes(db, old_sid) != saved or frozen != saved:
                        raise ValueError("Frozen Zone 1 bytes differ from a retained historical QA startup profile.")
                zone1_bytes.append(static_prefix(json.loads(frozen), base="").encode())
            _verify_qa_isolation(db, old_qa, sid)
        finally:
            db.rollback()

    cutoff = next(iter(historical), None)
    profile = observational_snapshot(original, source.parent, history_cutoff=cutoff)
    asyncio.run(_runtime_probe(target, cutoff, profile, source_receipts))

    return {
        "zone1_cutoffs_verified": len(cutoffs),
        "zone1_sha256": _digest(zone1_bytes),
        "historical_zone1_profiles_verified": sum(len(profiles) for profiles in historical.values()),
        "observer_receipts_verified": len(source_receipts),
        "observer_receipts_sha256": _digest(_bytes([rid, body.hex()]) for rid, body in source_receipts),
        "old_qa_sessions_isolated": len(old_qa),
        "retired_triggers_removed": len(_retired(original)),
        "runtime_startups_verified": 1,
        "qa_writes_verified": 1,
    }


def prepare(source_root: str | Path, run_root: str | Path) -> dict:
    """Clone and verify 38 frozen histories before publishing the new QA run paths."""
    source_root, run_root = Path(source_root).resolve(), Path(run_root).resolve()
    if source_root == run_root or source_root in run_root.parents or run_root in source_root.parents:
        raise ValueError("Source and evaluation run must have disjoint roots.")
    groups = list(_discover(source_root))
    audit_path = run_root / _AUDIT
    for path in [audit_path, *(run_root / dataset / arm for dataset, arm, _ in groups)]:
        if path.exists() or path.is_symlink() or path.parent.is_symlink():
            raise FileExistsError(f"Snapshot destination already in use: {path}.")

    rows, states = [], {}
    run_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".holdout-snapshots-", dir=run_root) as temporary:
        stage = Path(temporary)
        for dataset, arm, paths in groups:
            (stage / dataset / arm).mkdir(mode=0o700, parents=True)
            for source in paths:
                rel = source.relative_to(source_root)
                target = stage / rel
                target.parent.mkdir(mode=0o700, parents=True)
                stamps = states[source] = _source_files(source)
                if stamps["AGENTS.md"]:
                    _copy_checked(source.with_name("AGENTS.md"), target.with_name("AGENTS.md"), stamps["AGENTS.md"])
                with _source_db(source, stamps, stage) as original:
                    target.touch(mode=0o600, exist_ok=False)
                    with closing(sqlite3.connect(target)) as clone:
                        original.backup(clone)
                    rows.append({"database": str(rel), **_audit(source, original, target, dataset)})

        for source, stamps in states.items():
            if _source_files(source) != stamps:
                raise ValueError(f"The frozen source changed during preparation: {source}.")

        totals = {key: sum(row[key] for row in rows) for key in rows[0] if isinstance(rows[0][key], int)}
        proof = {
            "histories": len(rows),
            "datasets": {dataset: len(paths) for dataset, _, paths in groups},
            "arms": {dataset: arm for dataset, arm, _ in groups},
            "source_files_unchanged": True,
            "paid_calls": 0,
            **totals,
            "audit_path": str(audit_path),
        }
        staged_audit = stage / _AUDIT
        staged_audit.touch(mode=0o600)
        staged_audit.write_text(json.dumps({"preflight": proof, "histories": rows}, indent=2) + "\n", encoding="utf-8")
        published = []
        try:
            for dataset, arm, _ in groups:
                destination = run_root / dataset / arm
                destination.parent.mkdir(mode=0o700, exist_ok=True)
                (stage / dataset / arm).rename(destination)
                published.append(destination)
            staged_audit.rename(audit_path)
        except OSError:
            for destination in published:
                shutil.rmtree(destination)
            raise
    return proof
