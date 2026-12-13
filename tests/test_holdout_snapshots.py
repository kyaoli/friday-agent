"""Exercise snapshot preparation with synthetic histories and an offline QA provider."""

import asyncio
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from eval import holdout_snapshots
from friday_agent.memory import MemoryStore
from friday_agent.memory_time import timestamp
from friday_agent.runtime import Runtime
from friday_agent.store import Store


FIRST = "2025-01-01T00:00:00Z"
CUTOFF = "2025-01-02T00:00:00Z"
SECOND = "2025-01-03T00:00:00Z"
RECEIPT = '{ "provider": "离线", "usage": { "input": 12 } }'


def _history(db_path, qa_cutoff):
    store = Store(db_path)
    memory = MemoryStore(db_path)
    for number, (at, body) in enumerate(((FIRST, "Cobalt compass."), (SECOND, "Tourmaline pendant.")), 1):
        sid = store.create_session()["id"]
        label = f"s{number}"
        history = {"display_at": at, "observed_at": at, "session_label": label}
        store.append_many(sid, [("user/message", {"content": body, "history": history})])
        observed = timestamp(at).timestamp()
        with closing(store._connect()) as db, db:
            db.execute("INSERT INTO memory_observations VALUES (?, ?, ?, 1, 1, ?, ?, ?, 1, NULL)",
                       (number, sid, label, at, observed, body))
            db.execute("INSERT INTO memory_observation_sources VALUES (?, ?, ?, 1, 1, ?, ?)",
                       (number, sid, label, at, observed))
            db.execute("INSERT INTO memory_observer_cursor VALUES (?, 1, ?, 1)", (sid, label))
    qa = store.create_session(history_cutoff=qa_cutoff)["id"]
    store.append_many(qa, [("turn/start", {"turn": 1, "memory_qa": 1}),
                           ("user/message", {"content": "Previousqasecret."})])
    memory.index_history()
    with closing(store._connect()) as db, db:
        db.execute("INSERT INTO memory_observer_receipts VALUES (1, ?)", (RECEIPT,))
        db.execute("""CREATE TRIGGER memory_turn_open AFTER INSERT ON events
                      BEGIN SELECT RAISE(ABORT, 'legacy trigger'); END""")
        db.execute("CREATE TRIGGER custom_audit AFTER INSERT ON events BEGIN SELECT 1; END")
    return qa


@pytest.fixture
def fixture_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout_snapshots, "_COUNTS", {"locomo": 1, "longmemeval": 1})
    source = tmp_path / "source"
    paths = {
        "locomo": Path("locomo/friday_v2/history-a/route2/sessions.sqlite3"),
        "longmemeval": Path("longmemeval/friday_memory_v2/history-b/route2/sessions.sqlite3"),
    }
    monkeypatch.setattr(holdout_snapshots, "read_manifest", lambda split: {
        "questions": [{"question_id": "history-b", "question_date": CUTOFF}],
    })
    rules = (source / paths["locomo"]).with_name("AGENTS.md")
    rules.parent.mkdir(parents=True)
    rules.write_bytes(b"Follow the synthetic fixture.\r\n")
    cutoffs = {"locomo": SECOND, "longmemeval": "2025-01-02T23:59:59.999999+00:00"}
    old_qa = {dataset: _history(source / rel, cutoffs[dataset]) for dataset, rel in paths.items()}
    return source, tmp_path / "run", paths, old_qa


def _files(root):
    return {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ctime_ns)
            for p in root.rglob("*") if p.is_file()}


class _OfflineProvider:
    model = "offline-fixture"

    async def stream(self, request):
        assert "Cobalt compass." in request["messages"][0]["content"]
        assert "Tourmaline pendant." not in request["messages"][0]["content"]
        assert "Previousqasecret" not in request["messages"][0]["content"]
        yield {"choices": [{"delta": {"content": "Offline response."}, "finish_reason": "stop"}]}


async def test_prepare_preserves_frozen_state_and_allows_v2_qa(fixture_roots):
    source, run, paths, old_qa = fixture_roots
    locomo = source / paths["locomo"]
    locomo.with_name("sessions.sqlite3-wal").touch()
    locomo.with_name("sessions.sqlite3-shm").write_bytes(b"untouched old sidecar")
    for name in ("build.json", "qa.json", "question-1.json"):
        (locomo.parent.parent / name).write_text("private fixture payload")
    before = _files(source)

    proof = await asyncio.to_thread(holdout_snapshots.prepare, source, run)
    assert proof["datasets"] == {"locomo": 1, "longmemeval": 1}
    assert proof["arms"] == {"locomo": "friday_v2", "longmemeval": "friday_memory_v2"}
    assert proof["zone1_cutoffs_verified"] == 9
    assert proof["historical_zone1_profiles_verified"] == proof["runtime_startups_verified"] == 2
    assert proof["observer_receipts_verified"] == proof["old_qa_sessions_isolated"] == 2
    assert proof["retired_triggers_removed"] == proof["qa_writes_verified"] == 2
    assert proof["source_files_unchanged"] and proof["paid_calls"] == 0
    audit = Path(proof["audit_path"])
    assert audit.stat().st_mode & 0o777 == 0o600
    assert list(run.rglob("*.json")) == [audit]
    report = json.loads(audit.read_text())
    assert {row["database"] for row in report["histories"]} == {str(path) for path in paths.values()}
    assert all(len(row["zone1_sha256"]) == 64 for row in report["histories"])
    assert not any(secret in audit.read_text() for secret in ("Cobalt", "Previousqasecret", RECEIPT, "private fixture payload"))

    runtime = Runtime((run / paths["locomo"]).parent, provider=_OfflineProvider())
    assert len(runtime.store.list_sessions()) == 3  # No write probes survived preparation.
    assert runtime.store.events(old_qa["locomo"])[-1]["data"]["content"] == "Previousqasecret."
    sid = runtime.store.create_session(history_cutoff=CUTOFF)["id"]
    assert runtime.memory.initial_prefix(sid)["agents-md"] == "Follow the synthetic fixture.\r\n"
    assert runtime.memory.read_session(sid, session_label=old_qa["locomo"]) == []
    assert runtime.memory.session_search(sid, query="Previousqasecret") == []
    assert runtime.memory.session_search(sid, query="Cobalt", history_cutoff=CUTOFF)
    assert runtime.memory.session_search(sid, query="Tourmaline", history_cutoff=CUTOFF) == []
    assert await runtime.run_turn(sid, "Synthetic question.", memory_qa=1, history_cutoff=CUTOFF) == "completed"
    with closing(runtime.store._connect()) as db:
        assert db.execute("SELECT receipt FROM memory_observer_receipts").fetchone()[0] == RECEIPT
        triggers = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='trigger'")}
    assert "memory_turn_open" not in triggers and "custom_audit" in triggers
    assert _files(source) == before
    with pytest.raises(FileExistsError):
        holdout_snapshots.prepare(source, run)


@pytest.mark.parametrize("with_shm", [True, False])
def test_prepare_includes_committed_wal_without_touching_source(fixture_roots, tmp_path, with_shm):
    source, run, paths, _ = fixture_roots
    path = source / paths["longmemeval"]
    writer_path = path if with_shm else tmp_path / path.name
    if not with_shm:
        shutil.copyfile(path, writer_path)
    with closing(sqlite3.connect(writer_path)) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("UPDATE memory_observer_receipts SET receipt=?", (RECEIPT + " ",))
        writer.execute("UPDATE memory_observations SET body='Committed WAL observation.' WHERE id=2")
        writer.commit()
        wal = path.with_name("sessions.sqlite3-wal")
        if not with_shm:
            shutil.copyfile(writer_path.with_name(wal.name), wal)
        assert wal.stat().st_size
        assert path.with_name("sessions.sqlite3-shm").exists() is with_shm
        before = _files(source)
        proof = holdout_snapshots.prepare(source, run)
        assert proof["observer_receipts_verified"] == 2
        assert _files(source) == before
        with closing(sqlite3.connect(run / paths["longmemeval"])) as clone:
            assert clone.execute("SELECT receipt FROM memory_observer_receipts").fetchone()[0] == RECEIPT + " "
            assert clone.execute("SELECT body FROM memory_observations WHERE id=2").fetchone()[0] == "Committed WAL observation."


def test_prepare_rejects_qa_in_the_history_projection(fixture_roots):
    source, run, paths, old_qa = fixture_roots
    path = source / paths["longmemeval"]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO memory_ledger_fts VALUES ('wpreviousqasecret', ?, 2, 1)", (old_qa["longmemeval"],))
    before = _files(source)
    with pytest.raises(ValueError, match="prior QA session was projected"):
        holdout_snapshots.prepare(source, run)
    assert not list(run.iterdir())
    assert _files(source) == before


def test_prepare_rejects_drift_from_actual_historical_startup(fixture_roots):
    source, run, paths, old_qa = fixture_roots
    with closing(sqlite3.connect(source / paths["longmemeval"])) as db, db:
        db.execute("""UPDATE memory_session_prefix SET sections=json_set(sections, '$.observational-memory', 'Drift')
                      WHERE sid=?""", (old_qa["longmemeval"],))
    before = _files(source)
    with pytest.raises(ValueError, match="differ from a retained historical QA startup"):
        holdout_snapshots.prepare(source, run)
    assert not list(run.iterdir())
    assert _files(source) == before
