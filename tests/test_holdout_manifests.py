"""Check split isolation with local pinned caches and credential-free scorers."""

import json
import re
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from eval import locomo_data as locomo
from eval import longmemeval_data as longmemeval
from eval import longmemeval_score, score

ROOT = locomo.IDS.parent.parent
CACHE = ROOT / ".friday/eval_cache"
BUCKETS = {
    "knowledge-update", "multi-session", "temporal-reasoning", "single-session-user",
    "single-session-assistant", "single-session-preference", "abstention",
}
ARMS = {"B0_recent", "B1_flat_rag", "friday_v2", "Hermes_0.19.0", "nanobot_0.4.2"}


@pytest.fixture(scope="module")
def cache():
    if not CACHE.exists():
        pytest.skip("Local eval cache is absent")
    return CACHE


def test_locomo_holdout_strata_and_hygiene():
    dev = locomo.read_manifest()
    holdout = locomo.read_manifest("holdout")
    assert set(holdout) == {"commit", "sha256", "seed", "sample_ids", "questions"}
    assert (holdout["commit"], holdout["sha256"]) == (dev["commit"], dev["sha256"])
    assert holdout["seed"] == "friday-locomo-holdout-v1"
    assert len(set(holdout["sample_ids"])) == 10
    assert all(re.fullmatch(r"conv-\d+", sid) for sid in holdout["sample_ids"])
    questions = holdout["questions"]
    assert all(set(q) == {"sample_id", "index", "category"} and type(q["index"]) is int for q in questions)
    keys = {(q["sample_id"], q["index"]) for q in questions}
    assert len(keys) == len(questions) == 100
    assert keys.isdisjoint((dev["sample_id"], q["index"]) for q in dev["questions"])
    assert Counter(q["category"] for q in questions) == {1: 25, 2: 25, 4: 25, 5: 25}
    assert Counter(q["sample_id"] for q in questions) == dict.fromkeys(holdout["sample_ids"], 10)
    for category in (1, 2, 4, 5):
        counts = Counter(q["sample_id"] for q in questions if q["category"] == category)
        assert sorted(counts.values()) == [2] * 5 + [3] * 5




def test_longmemeval_holdout_strata_and_hygiene():
    holdout = longmemeval.read_manifest("holdout")
    assert set(holdout) == {"url", "sha256", "seed", "session_limit", "questions"}
    assert (holdout["url"], holdout["sha256"]) == (longmemeval.URL, longmemeval.SHA256)
    assert holdout["seed"] == "friday-longmemeval-holdout-v1"
    assert holdout["session_limit"] is None
    questions = holdout["questions"]
    keys = {q["question_id"] for q in questions}
    assert len(keys) == len(questions) == 28
    assert keys.isdisjoint(q["question_id"] for q in longmemeval.read_manifest()["questions"])
    assert Counter(q["category"] for q in questions) == dict.fromkeys(BUCKETS, 4)
    date_pattern = r"\d{4}/\d{2}/\d{2} \([A-Za-z]{3}\) \d{2}:\d{2}"
    for q in questions:
        assert set(q) == {"question_id", "question_type", "question_date", "category", "sessions"}
        assert re.fullmatch(r"(?:gpt4_)?[0-9a-f]{8}(?:_abs)?", q["question_id"])
        assert q["category"] == longmemeval.category(q)
        assert q["question_type"] in BUCKETS - {"abstention"}
        assert re.fullmatch(date_pattern, q["question_date"])
        for session in q["sessions"]:
            assert set(session) == {"index", "session_id", "date", "evidence"}
            assert type(session["index"]) is int and type(session["evidence"]) is bool
            assert re.fullmatch(r"[a-zA-Z0-9_-]+", session["session_id"])
            assert re.fullmatch(date_pattern, session["date"])


def test_longmemeval_regenerates_and_retains_all_sessions(cache):
    root = cache / "longmemeval"
    dataset = longmemeval.read_dataset(root)
    expected = longmemeval.HOLDOUT.read_text(encoding="utf-8")
    assert json.dumps(longmemeval.freeze_holdout(dataset), indent=2) + "\n" == expected
    assert json.dumps(longmemeval.freeze_holdout(list(reversed(dataset))), indent=2) + "\n" == expected
    cases = longmemeval.load_cases(smoke=False, split="holdout", root=root, download=False)
    dev_ids = {q["question_id"] for q in longmemeval.read_manifest()["questions"]}
    dev_prompts = {q["question"].strip().casefold() for q in dataset if q["question_id"] in dev_ids}
    for case, source in cases:
        assert source["question"].strip().casefold() not in dev_prompts
        ids, dates, sessions = (source[k] for k in ("haystack_session_ids", "haystack_dates", "haystack_sessions"))
        evidence = set(source["answer_session_ids"])
        indices = sorted(range(len(sessions)), key=lambda i: (dates[i][:10], dates[i][-5:], i))
        assert 38 <= len(sessions) == len(case["sessions"]) <= 62
        assert case["sessions"] == [
            {"index": i, "session_id": ids[i], "date": dates[i], "evidence": ids[i] in evidence}
            for i in indices
        ]
        assert {s["session_id"] for s in case["sessions"] if s["evidence"]} == evidence
    with pytest.raises(ValueError, match="Smoke runs require the Dev split"):
        longmemeval.load_cases(smoke=True, split="holdout", root=root, download=False)


def run_scorer(module, path, split):
    cli = subprocess.run(
        [sys.executable, "-S", "-m", module, "--input", str(path), "--split", split],
        cwd=ROOT, env={"PYTHON_DOTENV_DISABLED": "1"}, check=True, capture_output=True, text=True,
    )
    return json.loads(cli.stdout)






@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_locomo_offline_scoring_uses_sample_and_index(split, tmp_path):
    manifest = locomo.read_manifest(split)
    rows = [
        {
            "id": q["index"], "category": q["category"], "prediction": ["hash"], "gold": ["hash"],
            "refusal": q["category"] == 5, "error": None, "usage": {}, "recall_ms": 1,
            "gate_ms": None, "source": None, "allow": None,
            **({"sample_id": q["sample_id"]} if split == "holdout" else {}),
        }
        for q in manifest["questions"]
    ]
    arm = {
        "questions": rows, "value_gates": [], "active": 0, "profile_chars": 0, "build_usage": [],
    }
    data = {"B0_truncate": arm}
    path = tmp_path / "locomo.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    summary = score.memory(data, split=split)
    assert run_scorer("eval.score", path, split) == {"memory": summary}
    assert summary["B0_truncate"]["n"] == (40 if split == "dev" else 100)
    assert summary["B0_truncate"]["score"] == summary["B0_truncate"]["em"] == 1
    if split == "holdout":
        assert len({r["id"] for r in rows}) < len(rows)
        rows[0]["sample_id"] = "conv-unknown"
        with pytest.raises(ValueError, match="frozen set"):
            score.memory(data, split=split)
    other = "dev" if split == "holdout" else "holdout"
    with pytest.raises(ValueError, match="frozen set"):
        score.memory(data, split=other)


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_longmemeval_offline_scoring_covers_frozen_buckets(split, tmp_path):
    cases = longmemeval.read_manifest(split)["questions"]
    arm = longmemeval_score.ARMS[0]
    rows = [
        {
            "question_id": q["question_id"], "category": q["category"], "input_sha256": "0" * 64,
            "sessions": len(q["sessions"]), "evidence_sessions": sum(s["evidence"] for s in q["sessions"]),
            "status": "completed", "answer": ["hash"], "reference": ["hash"],
            "strict_unknown": q["category"] == "abstention", "update": q.get("update"),
            "build": {"gate": None}, "calls": {p: [] for p in longmemeval_score.PHASES},
            "judge": {"label": "yes"}, "tools": dict.fromkeys(longmemeval_score.TOOLS, 0), "replay": None,
        }
        for q in cases
    ]
    artifact = {
        "schema": longmemeval_score.SCHEMA, "dataset_sha256": longmemeval.SHA256, "mode": "full",
        "arms": {arm: rows}, **({"split": split} if split == "holdout" else {}),
    }
    path = tmp_path / "longmemeval.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    summary = longmemeval_score.summarize(artifact, split=split)
    assert run_scorer("eval.longmemeval_score", path, split) == summary
    buckets = BUCKETS if split == "holdout" else set(longmemeval.COUNTS)
    assert set(summary[arm]["rules"]) == set(summary[arm]["official_judge"]) == buckets | {"all"}
    assert summary[arm]["rules"]["abstention"]["strict_abstention"]["mean"] == 1
    assert summary[arm]["rules"]["all"]["token_f1"]["mean"] == 1
    if split == "holdout":
        assert summary[arm]["rules"]["knowledge-update"]["new_fact_hit"]["n"] == 0
        rows[0]["sessions"] -= 1
        with pytest.raises(ValueError, match="Session counts"):
            longmemeval_score.summarize(artifact, split=split)
        rows[0]["sessions"] += 1
    other = "dev" if split == "holdout" else "holdout"
    with pytest.raises(ValueError, match="split"):
        longmemeval_score.summarize(artifact, split=other)
    rows[0]["question_id"] = longmemeval.read_manifest(other)["questions"][0]["question_id"]
    with pytest.raises(ValueError, match="frozen set"):
        longmemeval_score.summarize(artifact, split=split)


def test_committed_locomo_holdout_rescores():
    path = score.RESULTS / "memory_v2_holdout_locomo.json"
    data = json.loads(path.read_text())
    assert set(data) == ARMS
    results = run_scorer("eval.score", path, "holdout")["memory"]
    assert set(results) == ARMS
    for arm, summary in results.items():
        assert summary["n"] == 100
        assert sum(build["sessions"] for build in data[arm]["builds"].values()) == 272
    friday = data["friday_v2"]
    for build in friday["builds"].values():
        assert build["index"]["backend"] == "fts5:unicode61"
        assert 0 < build["index"]["messages"] == build["indexed"] <= build["index"]["imported"]
    assert all(q["replay"]["verified"] for q in friday["questions"])


def test_committed_longmemeval_holdout_rescores():
    path = score.RESULTS / "memory_v2_holdout_longmemeval.json"
    data = json.loads(path.read_text())
    summary = run_scorer("eval.longmemeval_score", path, "holdout")
    assert set(summary) == set(data["arms"]) == ARMS
    assert summary == data["summary"]
    for arm, rows in data["arms"].items():
        assert len(rows) == 28
        assert sum(row["sessions"] for row in rows) == 1370
        assert {row["category"] for row in rows} == BUCKETS
        assert all(summary[arm]["official_judge"][bucket]["n"] == 4 for bucket in BUCKETS)
        assert all(row["calls"]["judge"] and row["judge"]["label"] in {"yes", "no", None} for row in rows)
    assert summary["friday_v2"]["replay_verified"] == 28
    for row in data["arms"]["friday_v2"]:
        build = row["build"]
        assert build["index"]["backend"] == "fts5:unicode61"
        assert 0 < build["index"]["messages"] == build["indexed"] <= build["index"]["imported"] == row["messages"]
