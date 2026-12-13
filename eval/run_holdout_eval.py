"""Prepare, run, or independently verify the locked 128-question Route 2 reuse benchmark."""

import argparse
import asyncio
from collections import Counter
from contextlib import closing
from datetime import datetime
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter

from friday_agent.memory_time import timestamp
from friday_agent.replay import read_session_events, replay
from friday_agent.runtime import Runtime

from . import locomo_data, longmemeval_data, longmemeval_score, score
from .holdout_meter import HoldoutBudget, Meter, ZONE
from .holdout_qa import answer
from .longmemeval_judge import judge
from .holdout_snapshots import prepare
from .live_budget import check_live_config, live_provider

SOURCE = Path(".friday/route2-holdout/run")
PRIVATE = Path(".friday/v2-holdout-reuse")
RUN = PRIVATE / "run"
ARM = longmemeval_score.V2_ARM
RESULTS = Path(__file__).parent / "results"
PROTOCOL = {"split": "holdout", "model": "deepseek-flash", "thinking": "disabled", "temperature": 0,
            "search_calls": 4, "qa_prompt_sha256": "59503d1dfa8af9df7588f53fdbdeba678db754d2e591424a4ac1ffb9777b8d2e"}


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def groups():
    for case, question in longmemeval_data.load_cases(smoke=False, split="holdout", download=False):
        yield "longmemeval", case["question_id"], [(case, question)]
    samples, manifest = locomo_data.load_samples(split="holdout", download=False)
    for sample_id, sample in samples.items():
        yield "locomo", sample_id, [(pick, sample["qa"][pick["index"]]) for pick in manifest["questions"]
                                    if pick["sample_id"] == sample_id]


def inherited(dataset, history_id):
    directory = SOURCE / dataset / ARM / history_id
    if dataset == "longmemeval":
        return read(directory / "result.json")["build"]
    return {k: v for k, v in read(directory / "build.json").items() if k != "state"}


async def run_question(dataset, history_id, pick, question, root, build, budget):
    qid = str(pick.get("index", history_id))
    state = root / "questions" / qid
    if (state / "result.json").exists():
        return
    date = question.get("question_date")
    cutoff = build["latest_observed_at"]
    if date:
        cutoff = timestamp(date).replace(hour=23, minute=59, second=59, microsecond=999999).isoformat()
    phase = f"{dataset}/{history_id}/{qid}"
    if not (state / "qa.json").exists():
        # This marker prevents an abrupt death after model completion from silently submitting the question twice.
        if (state / "session.json").exists():
            raise RuntimeError(f"Inspect the existing QA journal before restarting {phase}")
        meter = Meter(live_provider(), budget, phase + "/qa")
        rt = Runtime(root / "route2", provider=meter, model=PROTOCOL["model"], workspace=state / "workspace")
        rt.observe_at_end = False
        try:
            sid = rt.store.create_session(history_cutoff=cutoff)["id"]
            save(state / "session.json", sid)
            prediction, metadata = await answer(rt, sid, dataset, question["question"], cutoff, question_date=date)
            if budget.denied:
                raise RuntimeError("Holdout budget exhausted during QA")
            save(state / "qa.json", {"prediction": prediction, "metadata": metadata, "calls": meter.calls})
        finally:
            await rt.close()
    checkpoint = read(state / "qa.json")
    prediction, meta, calls = checkpoint["prediction"], checkpoint["metadata"], checkpoint["calls"]
    base = {k: meta[k] for k in ("status", "qa_steps", "qa_errors", "qa_ms", "tools", "prefix_chars", "recall", "replay")}
    if dataset == "locomo":
        row = {**base, "sample_id": history_id, "id": pick["index"], "category": pick["category"],
               "prediction": score.fingerprints(prediction),
               "gold": score.fingerprints(str(question.get("answer", ""))) if pick["category"] != 5 else [],
               "refusal": prediction.strip() == "UNKNOWN", "error": meta["error"],
               "usage": {k: sum(c.get("usage", {}).get(k, 0) for c in calls)
                         for k in {k for c in calls for k in c.get("usage", {})}},
               "recall_ms": None, "gate_ms": None, "source": None, "allow": None,
               "qa": {"ms": meta["qa_ms"], "calls": calls}}
    else:
        meter = Meter(live_provider(), budget, phase + "/judge")
        start = perf_counter()
        try:
            grade = await judge(meter, question, prediction)
            if budget.denied:
                raise RuntimeError("Holdout budget exhausted during judging")
        finally:
            await meter.close()
        sessions = [(s["date"], [{k: m[k] for k in ("role", "content")}
                                  for m in question["haystack_sessions"][s["index"]]]) for s in pick["sessions"]]
        row = {**base, "question_id": history_id, "category": pick["category"],
               "input_sha256": sha256(json.dumps(sessions, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
               "sessions": len(sessions), "messages": sum(len(pair[1]) for pair in sessions),
               "evidence_sessions": sum(s["evidence"] for s in pick["sessions"]),
               "answer": longmemeval_score.fingerprint(history_id, prediction),
               "reference": longmemeval_score.fingerprint(history_id, question["answer"])
                            if pick["category"] != "abstention" else [],
               "strict_unknown": prediction.strip() == "UNKNOWN", "update": pick.get("update"),
               "build": build, "calls": {"build": build["calls"], "qa": calls, "judge": meter.calls},
               "judge": grade, "judge_ms": round((perf_counter() - start) * 1000, 3)}
    save(state / "result.json", row)


async def execute(cases, budget):
    if budget.midday_only and not 12 <= datetime.now(ZONE).hour < 14:
        raise ValueError("Locked dispatch window is 12:00–14:00 Asia/Shanghai.")
    provider = live_provider()
    try:
        if provider.model != PROTOCOL["model"] or not provider.direct_answer_options():
            raise ValueError("Expected native DeepSeek endpoint and frozen model.")
    finally:
        await provider.close()
    async def lane():
        for dataset, hid, items in queue:
            root = RUN / dataset / ARM / hid
            build = inherited(dataset, hid)
            for pick, question in items:
                await run_question(dataset, hid, pick, question, root, build, budget)
            print(f"{dataset}/{hid}: {len(items)} checkpointed", flush=True)
    # Keep each history's QA sessions sequential. Jobs share the same persistent CNY guard.
    for dataset in ("longmemeval", "locomo"):
        queue = iter(group for group in cases if group[0] == dataset)
        async with asyncio.TaskGroup() as workers:
            for _ in range(4):
                workers.create_task(lane())


def phase_meter(calls):
    calls = list(calls)
    usage = [c["usage"] for c in calls if c.get("usage")]
    cache = [u for u in usage if u.get("cached_tokens") is not None]
    hits = sum(u["cached_tokens"] for u in cache)
    prompt = sum(u["prompt_tokens"] for u in cache)
    return {"requests": len(calls), "metered_requests": len(usage),
            **{k: sum(u[k] for u in usage) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "cached_tokens": hits, "cache_measured_requests": len(cache), "cache_rate": hits / prompt if prompt else None,
            "estimated_cny": round(sum(c.get("estimated_cny", 0) for c in calls), 8),
            "failed_requests": sum(bool(c.get("error")) for c in calls)}


def spend(dataset):
    uri = (PRIVATE / "spend.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        calls, metered, actual, guarded = db.execute(
            "SELECT count(*), count(metered), sum(metered), sum(coalesce(metered,reserved)) "
            "FROM calls WHERE scope LIKE ?", (dataset + "/%",)).fetchone()
    return {"admissions": calls, "metered_calls": metered, "metered_cny": actual / 1e8,
            "guarded_cny": guarded / 1e8, "shared_ceiling_cny": 1.20}


def verify_and_export(cases):
    local, long_rows, builds = [], [], {}
    verified = Counter()
    for dataset, history_id, group in cases:
        root = RUN / dataset / ARM / history_id
        original_build = inherited(dataset, history_id)
        if dataset == "locomo":
            builds[history_id] = original_build
        db = root / "route2" / "sessions.sqlite3"
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            count = conn.execute("SELECT count(*) FROM memory_observer_receipts").fetchone()[0]
            if count != len(original_build["calls"]):
                raise ValueError("Observation receipt count differs from inherited build")
        for pick, _ in group:
            state = root / "questions" / str(pick.get("index", history_id))
            session = read(state / "session.json")
            row = read(state / "result.json")
            events = read_session_events(db, session)
            projected = replay(events)
            if not projected["verified"] or not row["replay"]["verified"] or projected["recorded_requests_checked"] < 1:
                raise ValueError("Session replay failed")
            final = next((e["data"]["message"].get("content", "") for e in reversed(events)
                          if e["type"] == "assistant/message"), "") if row["status"] == "completed" else ""
            if dataset == "locomo":
                if row["prediction"] != score.fingerprints(final):
                    raise ValueError("LoCoMo export differs from recorded answer")
                local.append(row)
            else:
                if row["answer"] != longmemeval_score.fingerprint(history_id, final):
                    raise ValueError("LongMemEval export differs from recorded answer")
                long_rows.append(row)
            verified[dataset] += 1
    if verified != {"locomo": 100, "longmemeval": 28}:
        raise ValueError("Expected 128 independently replayed QA sessions")
    locomo = {ARM: {"questions": local, "builds": builds, "value_gates": [], "profile_chars": 0,
                    "active": sum(b["active"] for b in builds.values()),
                    "build_usage": [c["usage"] for b in builds.values() for c in b["calls"]], "protocol": PROTOCOL}}
    longmemeval = {**PROTOCOL, "schema": longmemeval_score.SCHEMA, "dataset_sha256": longmemeval_data.SHA256,
                   "mode": "full", "arms": {ARM: long_rows}}
    local_arm = locomo[ARM]
    local_arm["summary"] = score.memory(locomo, split="holdout")[ARM]
    local_arm["meter"] = {"build": phase_meter(c for b in builds.values() for c in b["calls"]),
                          "qa": phase_meter(c for r in local for c in r["qa"]["calls"])}
    local_arm["live_spend"] = spend("locomo")
    longmemeval["meter"] = {ARM: {p: phase_meter(c for row in long_rows for c in row["calls"][p])
                                  for p in longmemeval_score.PHASES}}
    longmemeval["live_spend"] = spend("longmemeval")
    locked = read(RESULTS / "memory_v2_holdout_longmemeval.json")["arms"][ARM]
    if {r["question_id"]: r["input_sha256"] for r in locked} != {
            r["question_id"]: r["input_sha256"] for r in long_rows}:
        raise ValueError("Full-haystack input digests differ from the locked comparison")

    longmemeval["summary"] = longmemeval_score.summarize(longmemeval, split="holdout")
    save(RESULTS / "v2_holdout_locomo.json", locomo)
    save(RESULTS / "v2_holdout_longmemeval.json", longmemeval)
    return dict(verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--allow-peak", action="store_true",
                        help="Allow explicitly authorized dispatch outside the locked midday window at current rates.")
    args = parser.parse_args()
    if args.action == "run":
        check_live_config(parser)
    os.umask(0o077)
    os.environ.update(FRIDAY_OBSERVER="0", FRIDAY_MCP_CONFIG="", PYTHON_DOTENV_DISABLED="1")
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (PRIVATE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight = PRIVATE / "preflight.json"
        if args.action == "prepare":
            proof = prepare(SOURCE, RUN)
            save(preflight, proof)
            return
        if not preflight.exists() or read(preflight)["datasets"] != {"locomo": 10, "longmemeval": 28}:
            parser.error("Prepare the 38 history snapshots before running or verifying")
        cases = list(groups())
        if args.action == "run":
            asyncio.run(execute(cases, HoldoutBudget(PRIVATE / "spend.sqlite3", ceiling=1.20, midday_only=not args.allow_peak)))
        print(verify_and_export(cases))


if __name__ == "__main__":
    main()
