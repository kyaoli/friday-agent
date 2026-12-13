"""Credential-free checks for the benchmark handoff and scoring contract."""

import json
import re
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from eval.longmemeval_data import (
    COUNTS, DATA_DIR, FILENAME, MANIFEST, SHA256, URL, check_digest, freeze_questions, read_dataset, slice_sessions,
)
from eval.longmemeval_score import ARMS, PHASES, SCHEMA, TOOLS, fingerprint, score_row, summarize


ROOT = MANIFEST.parent.parent
RESULT = ROOT / "eval/results/longmemeval_smoke.json"


def test_fingerprint_accepts_numeric_official_reference():
    assert fingerprint("example", 14) == fingerprint("example", "14")


def test_frozen_manifest_and_cached_official_source():
    manifest = json.loads(MANIFEST.read_text())
    questions = manifest["questions"]
    assert (manifest["url"], manifest["sha256"]) == (URL, SHA256)
    assert Counter(q["category"] for q in questions) == COUNTS
    assert Counter(q["category"] for q in questions if q["smoke"]) == dict.fromkeys(COUNTS, 1)
    assert len({q["question_id"] for q in questions}) == 30
    assert all(q["question_id"].endswith("_abs") == (q["category"] == "abstention") for q in questions)
    assert all(len(q["sessions"]) <= 10 and len({s["index"] for s in q["sessions"]}) == len(q["sessions"])
               for q in questions)
    assert all(bool(q.get("update", {}).get("new")) == (q["category"] == "knowledge-update") for q in questions)

    if (ROOT / DATA_DIR / FILENAME).exists():
        dataset = read_dataset(ROOT / DATA_DIR)
        frozen = [{k: v for k, v in q.items() if k != "update"} for q in questions]
        assert freeze_questions(dataset) == frozen
        original = {q["question_id"]: q for q in dataset}
        for q in frozen:
            source = original[q["question_id"]]
            assert set(source["answer_session_ids"]) <= {s["session_id"] for s in q["sessions"]}
            assert len(q["sessions"]) == min(10, len(source["haystack_sessions"]))
            assert [s["date"] for s in q["sessions"]] == sorted(s["date"] for s in q["sessions"])


def test_slice_keeps_all_evidence_positions_with_duplicate_ids_and_stable_ties():
    source = {
        "question_id": "test",
        "answer_session_ids": ["repeat"],
        "haystack_session_ids": ["repeat", *[str(i) for i in range(11)], "repeat"],
        "haystack_dates": ["2023/08/02 (Wed) 01:00", *(["2023/08/01 (Tue) 03:00"] * 12)],
        "haystack_sessions": [[]] * 13,
    }
    frozen = slice_sessions(source)
    assert len(frozen) == 10
    assert [s["index"] for s in frozen if s["evidence"]] == [12, 0]
    assert [s["index"] for s in frozen[:-1]] == sorted(s["index"] for s in frozen[:-1])
    assert slice_sessions(source) == frozen
    assert len(slice_sessions({
        **source, "haystack_session_ids": ["repeat"], "haystack_dates": source["haystack_dates"][:1],
        "haystack_sessions": [[]],
    })) == 1
    with pytest.raises(ValueError, match="missing evidence"):
        slice_sessions({**source, "answer_session_ids": ["missing"]})
    with pytest.raises(ValueError, match="exceeds"):
        slice_sessions({**source, "answer_session_ids": source["haystack_session_ids"]})




def test_digest_rejects_stale_or_corrupt_cache(tmp_path):
    path = tmp_path / FILENAME
    path.write_bytes(b"fixture")
    digest = sha256(b"fixture").hexdigest()
    check_digest(path, digest)
    path.write_bytes(b"Fixture")
    with pytest.raises(ValueError, match="SHA-256"):
        check_digest(path, digest)


def test_rules_distinguish_overlap_mentions_and_strict_abstention():
    fp = lambda t: fingerprint("example", t)
    row = {
        "category": "knowledge-update", "status": "completed", "answer": fp("two hundred and twenty"),
        "reference": fp("Two hundred and twenty."), "strict_unknown": False,
        "update": {"new": [fp("two hundred and twenty")], "old": [fp("two hundred")]},
    }
    assert score_row(row) == {"token_f1": 1., "exact_match": 1., "strict_abstention": None,
                              "new_fact_hit": True, "old_fact_mentioned": False}
    mixed = score_row({**row, "answer": fp("formerly two hundred, now two hundred and twenty")})
    assert mixed["new_fact_hit"] and mixed["old_fact_mentioned"]
    assert 0 < mixed["token_f1"] < 1
    assert mixed["exact_match"] == 0
    assert score_row({**row, "update": {**row["update"], "old": []}})["old_fact_mentioned"] is None
    assert score_row({**row, "status": "failed"})["new_fact_hit"] is False
    refusal = {**row, "category": "abstention", "answer": fp("UNKNOWN, perhaps 220")}
    assert score_row(refusal)["strict_abstention"] is False
    assert score_row({**refusal, "answer": fp("UNKNOWN"), "strict_unknown": True})["strict_abstention"] is True
    assert score_row({**refusal, "answer": fp("UNKNOWN"), "strict_unknown": True})["token_f1"] is None


def test_saved_smoke_is_paired_redacted_and_recomputable():
    artifact = json.loads(RESULT.read_text())
    assert artifact["schema"] == SCHEMA and artifact["mode"] == "smoke"
    assert tuple(artifact["arms"]) == ARMS
    manifest = {q["question_id"]: q for q in json.loads(MANIFEST.read_text())["questions"] if q["smoke"]}
    for arm, rows in artifact["arms"].items():
        assert {r["question_id"] for r in rows} == manifest.keys()
        for row in rows:
            case = manifest[row["question_id"]]
            assert row["sessions"] == len(case["sessions"])
            assert row["evidence_sessions"] == sum(s["evidence"] for s in case["sessions"])
            assert row["messages"] >= row["sessions"]
            assert row["category"] == case["category"]
            assert row["update"] == case.get("update")
            assert set(row) == {
                "question_id", "category", "input_sha256", "sessions", "messages", "evidence_sessions", "answer",
                "reference", "strict_unknown", "update", "build", "calls", "judge", "status", "qa_errors", "qa_steps",
                "tools", "recall", "prefix_chars", "replay",
            }
            assert all(len(t) == 32 and int(t, 16) >= 0 for field in ("answer", "reference") for t in row[field])
            assert set(row["calls"]) == set(PHASES)
            assert set(row["tools"]) == set(TOOLS)
            assert row["status"] in {"completed", "step_limit", "failed"}
            if row["status"] != "completed":
                assert row["answer"] == [] and not row["strict_unknown"]
            assert row["judge"]["label"] in {"yes", "no"}
            for calls in row["calls"].values():
                for call in calls:
                    assert set(call) <= {"kind", "usage", "returned_model", "finish_reason", "ms"}
                    assert all(type(n) is int and n >= 0 for n in call["usage"].values())
            if arm == ARMS[-1]:
                assert row["replay"]["verified"]
                assert row["replay"]["recorded_requests_checked"] == row["qa_steps"]
                assert set(row["prefix_chars"]) == {
                    "user-instructions", "core-profile", "memory-index", "recent-reported",
                }
                assert row["build"]["gate"]["evaluated"] >= row["build"]["gate"]["admitted"]
            else:
                assert row["replay"] is None and row["build"]["gate"] is None
                assert sum(row["tools"].values()) == 0
                assert row["calls"]["build"] == []
    recalculated = summarize(artifact)
    assert recalculated == artifact["summary"]
    mismatch = json.loads(RESULT.read_text())
    mismatch["arms"][ARMS[1]][0]["input_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="same unique questions and inputs"):
        summarize(mismatch)
    cli = subprocess.run(
        [sys.executable, "-S", "-m", "eval.longmemeval_score", "--input", str(RESULT)],
        cwd=ROOT, env={"PYTHON_DOTENV_DISABLED": "1"}, check=True, capture_output=True, text=True,
    )
    assert json.loads(cli.stdout) == recalculated


def test_saved_full_run_covers_frozen_questions_and_recomputes_without_credentials():
    path = RESULT.with_name("longmemeval.json")
    artifact = json.loads(path.read_text())
    assert artifact["schema"] == SCHEMA and artifact["mode"] == "full"
    assert tuple(artifact["arms"]) == ARMS
    frozen = json.loads(MANIFEST.read_text())["questions"]
    assert Counter(case["category"] for case in frozen) == COUNTS
    for arm, rows in artifact["arms"].items():
        assert [row["question_id"] for row in rows] == [case["question_id"] for case in frozen]
        for row, case in zip(rows, frozen, strict=True):
            assert row["category"] == case["category"]
            assert row["update"] == case.get("update")
            assert row["sessions"] == len(case["sessions"])
            assert row["evidence_sessions"] == sum(s["evidence"] for s in case["sessions"])
            assert all(len(token) == 32 and int(token, 16) >= 0
                       for field in ("answer", "reference") for token in row[field])
            assert set(row["calls"]) == set(PHASES)
            assert set(row["tools"]) == set(TOOLS)
            assert row["judge"]["label"] in {"yes", "no", None}
            if row["judge"]["label"] is None:
                assert row["judge"]["error"]
            if arm == ARMS[-1]:
                assert row["replay"]["verified"]
                assert row["replay"]["recorded_requests_checked"] == row["qa_steps"]
                assert row["status"] != "step_limit"
            else:
                assert row["replay"] is None and not any(row["tools"].values())

    cli = subprocess.run(
        [sys.executable, "-S", "-m", "eval.longmemeval_score", "--input", str(path)],
        cwd=ROOT, env={"PYTHON_DOTENV_DISABLED": "1"}, check=True, capture_output=True, text=True,
    )
    assert json.loads(cli.stdout) == summarize(artifact) == artifact["summary"]


@pytest.mark.parametrize("filename", ["longmemeval_f1_after.json", "longmemeval_f1_v2.json"])
def test_saved_f1_retests_identical_inputs_and_recomputes_without_credentials(filename):
    path = RESULT.with_name(filename)
    artifact = json.loads(path.read_text())
    baseline = json.loads(RESULT.with_name("longmemeval.json").read_text())
    assert artifact["schema"] == SCHEMA and artifact["mode"] == "full"
    arm = ARMS[-1]
    assert set(artifact["arms"]) == {arm}
    retest = artifact["arms"][arm]
    assert Counter(row["category"] for row in retest) == COUNTS
    for before, after in zip(baseline["arms"][arm], retest, strict=True):
        for field in ("question_id", "input_sha256", "category", "sessions", "messages", "evidence_sessions",
                      "update", "reference"):
            assert after[field] == before[field]
        assert after["judge"]["label"] in {"yes", "no", None}
        if after["judge"]["label"] is None:
            assert after["judge"]["error"]
        assert after["replay"]["verified"]
        assert after["replay"]["recorded_requests_checked"] == after["qa_steps"]
        assert after["replay"]["tool_results_replayed"] == sum(after["tools"].values())
        assert all(len(token) == 32 and int(token, 16) >= 0 for token in after["answer"])

    cli = subprocess.run(
        [sys.executable, "-S", "-m", "eval.longmemeval_score", "--input", str(path)],
        cwd=ROOT, env={"PYTHON_DOTENV_DISABLED": "1"}, check=True, capture_output=True, text=True,
    )
    assert json.loads(cli.stdout) == summarize(artifact) == artifact["summary"]


def test_phase_d_operations_and_transient_failures_are_redacted():
    artifact = json.loads(RESULT.with_name("longmemeval_f1_v2.json").read_text())
    for row in artifact["arms"][ARMS[-1]]:
        build = row["build"]
        operations = build["validated_operations"]
        assert all(op in {"ADD", "UPDATE", "DELETE", "NOOP"} or re.fullmatch(r"error_[A-Za-z][A-Za-z0-9]*", op)
                   for op in operations)
        assert all(type(n) is int and n >= 0 for n in operations.values())
        assert set(build["gate"]["transient_failures"]) <= {"timeout", "transport"}
        assert all(type(n) is int and n >= 0 for n in build["gate"]["transient_failures"].values())
        assert build["evolution"]["applied"] <= sum(operations.get(op, 0) for op in ("ADD", "UPDATE", "DELETE"))
