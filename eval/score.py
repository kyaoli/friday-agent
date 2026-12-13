"""Recalculate benchmark scores using only the Python standard library."""

import argparse
import json
import re
import string
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .fixtures import CASES, EXPECTED
from .locomo_data import CATEGORIES, MANIFESTS, question_key, read_manifest

RESULTS = Path(__file__).with_name("results")


def words(text):
    lowered = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", lowered).split()


def fingerprints(text):
    return [sha256(w.encode()).hexdigest()[:16] for w in words(text)]


def answer_score(pred, gold, refusal, category, error):
    if error:
        return 0.0, 0.0
    if category == 5:
        return float(refusal), float(refusal)
    overlap = (Counter(pred) & Counter(gold)).total()
    return (2 * overlap / (len(pred) + len(gold)) if overlap else 0.0, float(bool(pred) and pred == gold))


def avg(values):
    values = list(values)
    return round(mean(values), 4) if values else None


def ratio(numerator, denominator):
    return round(numerator / denominator, 5) if denominator else None


def usage(calls):
    """Missing metering stays unknown. Hit rate is a token-weighted ratio."""
    fields = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")
    totals = {
        f: sum(c[f] for c in calls) if all(isinstance(c.get(f), int) for c in calls) else None for f in fields
    }
    p, c = totals["prompt_tokens"], totals["cached_tokens"]
    totals["hit_rate"] = ratio(c, p) if p and c is not None else None
    totals["unmetered"] = sum("total_tokens" not in c for c in calls)
    totals["reported_total"] = sum(c["total_tokens"] for c in calls if "total_tokens" in c)
    return totals


def memory(data, *, split="dev"):
    manifest = read_manifest(split)
    frozen = {question_key(manifest, row): row["category"] for row in manifest["questions"]}
    summary = {}
    for name, arm in data.items():
        rows = arm["questions"]
        actual = {(r.get("sample_id", manifest.get("sample_id")), r["id"]): r["category"] for r in rows}
        if len(rows) != len(frozen) or actual != frozen:
            raise ValueError("Question IDs or categories do not match the frozen set")
        scores = [
            answer_score(r["prediction"], r["gold"], r["refusal"], r["category"], r["error"]) for r in rows
        ]
        groups = {
            label: avg(scores[i][0] for i, r in enumerate(rows) if r["category"] == c)
            for c, label in CATEGORIES.items()
        }
        gates = arm["value_gates"]
        tagged = [g for g in gates if g["evidence"]]
        other = [g for g in gates if not g["evidence"]]
        measured = [g for g in gates if g["ms"] is not None]
        metrics = usage([r["usage"] for r in rows])
        summary[name] = dict(
            n=len(rows),
            score=avg(v[0] for v in scores),
            em=avg(v[1] for v in scores),
            **groups,
            answerable_refusals=sum(r["refusal"] and r["category"] != 5 for r in rows),
            reported_tokens_per_q=ratio(metrics["reported_total"], len(rows)-metrics["unmetered"]),
            active=arm["active"],
            admitted=sum(g["admit"] for g in gates),
            filter_rate=avg(not g["admit"] for g in gates) if name != "B0_truncate" else None,
            untagged_filter=avg(not g["admit"] for g in other) if name != "B0_truncate" else None,
            evidence_pairs=len(tagged),
            untagged_pairs=len(other),
            tagged_kept=sum(g["admit"] for g in tagged),
            value_ms=avg(g["ms"] for g in measured),
            recall_ms=avg(r["recall_ms"] for r in rows if r["recall_ms"] is not None),
            gate_ms=avg(r["gate_ms"] for r in rows if r["gate_ms"] is not None),
            value_sources=dict(Counter(g["source"] for g in measured)),
            recall_sources=dict(Counter(r["source"] for r in rows if r["source"])),
            recall_allowed=sum(r["allow"] is True for r in rows),
            errors=dict(Counter(r["error"] for r in rows if r["error"])),
            build_tokens=usage(arm["build_usage"]),
            tokens_per_q=ratio(metrics["total_tokens"], len(rows))
            if metrics["total_tokens"] is not None
            else None,
            profile_chars=arm["profile_chars"],
            usage=metrics,
        )
    return summary


def memory_m65(arms):
    baseline = json.loads((RESULTS / "memory.json").read_text())
    if arms.keys() != baseline.keys():
        raise ValueError("Missing or unexpected M6.5 arm")
    results = memory(arms)
    for name, arm in arms.items():
        before, after = baseline[name]["questions"], arm["questions"]
        if [(r["id"], r["gold"]) for r in before] != [(r["id"], r["gold"]) for r in after]:
            raise ValueError("M6.5 question order or gold differs from M6")
        if any(r["thinking"] != "disabled" for r in after):
            raise ValueError("Inconsistent M6.5 QA thinking setting")
        if len(arm["build_finishes"]) != len(arm["build_usage"]):
            raise ValueError("Missing build finish or metering record")
        results[name]["qa_finishes"] = dict(Counter(r["finish_reason"] for r in after))
        results[name]["build_finishes"] = dict(Counter(arm["build_finishes"]))
        results[name]["consolidation"] = arm["consolidation"]
        changes = Counter()
        for old, new in zip(before, after, strict=True):
            old_score, new_score = (
                answer_score(r["prediction"], r["gold"], r["refusal"], r["category"], r["error"])[0]
                for r in (old, new)
            )
            group = "previous_error" if old["error"] else "previous_answer"
            changes[group] += (new_score - old_score) * 100 / len(after)
        results[name]["paired_score_delta_points"] = {
            group: round(changes[group], 2) for group in ("previous_error", "previous_answer")
        }
    return results


def m2_backlog_m65(backlog):
    baseline = json.loads((RESULTS / "memory.json").read_text())
    turns = [i for i, g in enumerate(baseline["M2_friday_jev"]["value_gates"], 1) if g["admit"]]
    stats = backlog["consolidation"]
    if (turns != backlog["turns"] or stats["selected"] != len(turns)
            or stats["processed"] + backlog["pending"] != len(turns)
            or stats["deferred"] != backlog["pending"]):
        raise ValueError("M2 paired recovery does not account for the original evidence")
    return {
        **{k: backlog[k] for k in ("consolidation", "active", "pending", "profile_chars")},
        "finishes": dict(Counter(c.get("finish_reason") for c in backlog["calls"])),
        "usage": usage([c["usage"] for c in backlog["calls"]]),
        "completion_per_call": [c["usage"].get("completion_tokens") for c in backlog["calls"]],
    }


def final_json(text):
    value = (text or "").strip()
    try:
        parsed = json.loads(value)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def assert_fields(obj):
    return {
        group: {key: type(obj.get(key)) is type(want) and obj[key] == want for key, want in expected.items()}
        for group, expected in EXPECTED.items()
    }


def context(data):
    out = {}
    for arm, run in data.items():
        turns = run["turns"]
        if [t["turn"] for t in turns] != list(range(1, 19)):
            raise ValueError("Missing or duplicated context turn")
        calls = [c for t in turns for c in t["calls"]]
        actual = final_json(turns[-1]["final"])
        checks = assert_fields(actual)
        complete = all(t["status"] == "completed" for t in turns)
        counts = {group: sum(items.values()) for group, items in checks.items()}
        checkpoint_turns = [t["turn"] for t in turns if t["checkpoints"]]
        measured = [c["usage"] for c in calls]
        out[arm] = {
            "usage": usage(measured),
            "aux": usage([c["usage"] for c in calls if c["kind"] == "aux"]),
            "ms": round(sum(t["ms"] for t in turns), 2),
            "counts": counts,
            "passed": complete
            and sum(counts.values()) == sum(map(len, EXPECTED.values()))
            and len(actual) == sum(map(len, EXPECTED.values())),
            "missed": [k for group in checks.values() for k, ok in group.items() if not ok],
            "spills": sum(len(t["spills"]) for t in turns),
            "large_reads": sum(len(t["large_reads"]) for t in turns),
            "folds": sum(len(ids) for t in turns for ids in t["micro"]),
            "checkpoint_turns": checkpoint_turns,
            "replay": run["replay"],
            "foreground": usage([c["usage"] for c in calls if c["kind"] == "foreground"]),
            "by_turn": [
                {"turn": t["turn"], **usage([c["usage"] for c in t["calls"] if c["kind"] == "foreground"])}
                for t in turns
            ],
        }
    return out


def skill_pass(row):
    case = row["case"]
    obj = row["artifact"]
    if not (
        type(obj) is dict and set(obj) == {"net"} and type(obj["net"]) is int and obj["net"] == CASES[case][2]
    ):
        return False
    ledger = row["ledger"]
    complete = [c for c in ledger if c[2] == "completed"]
    reads = {path for tool, path, _ in complete if tool == "read_file"}
    writes = [i for i, c in enumerate(ledger) if c == ["write_file", "result.json", "completed"]]
    return bool(
        row["status"] == "completed"
        and reads >= {"first.csv", "second.csv"}
        and writes
        and ["read_file", "result.json", "completed"] in ledger[writes[-1] + 1 :]
        and row["readback"]
    )


def skills(data):
    out = {}
    training = data["training"]
    expected = {"cold", "warm"} if training["review"] == "approved" else {"cold"}
    if set(data["arms"]) != expected:
        raise ValueError("Holdout arms do not match the published skill status")
    for arm, rows in data["arms"].items():
        ids = [r["case"] for r in rows]
        if len(ids) != len(set(ids)) or set(ids) != set(CASES) - {"seed"}:
            raise ValueError("Incomplete skill holdout")
        for row in rows:
            receipt = row["replay"]
            if not receipt["verified"] or receipt["recorded_requests_checked"] != row["steps"]:
                raise ValueError("Incomplete skill request replay")
            if receipt["tool_results_replayed"] != len(row["ledger"]):
                raise ValueError("Incomplete skill tool replay")
            if arm == "warm":
                load = row["approved_load"]
                if bool(load) != row["loaded_approved_body"] or (load and (
                    load["body_sha256"] != training["digest"]
                    or not 1 <= load["load_step"] < load["request_step"] <= row["steps"]
                )):
                    raise ValueError("Invalid approved skill load receipt")
        out[arm] = {
            "n": len(rows),
            "passes": sum(map(skill_pass, rows)),
            "steps": avg(r["steps"] for r in rows),
            "tools": avg(len(r["ledger"]) for r in rows),
            "total_tokens": usage([c["usage"] for r in rows for c in r["calls"]])["total_tokens"],
            "ms": avg(r["ms"] for r in rows),
            "loaded": sum(r.get("loaded_approved_body", False) for r in rows),
            "cases": {
                r["case"]: {"passed": skill_pass(r), "artifact": r["artifact"], "steps": r["steps"],
                            "tools": len(r["ledger"]), "ms": r["ms"],
                            "tokens": usage([c["usage"] for c in r["calls"]])["total_tokens"]}
                for r in rows
            },
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=MANIFESTS, default="dev")
    parser.add_argument("--input", type=Path, help="redacted LoCoMo artifact to score")
    args = parser.parse_args()
    if args.input:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        print(json.dumps({"memory": memory(data, split=args.split)}, indent=2))
        return
    if args.split != "dev":
        parser.error("--split holdout requires --input")
    for name, function in (
        ("memory", memory), ("memory_m65", memory_m65), ("m2_backlog_m65", m2_backlog_m65),
        ("context", context), ("skills", skills),
    ):
        data = json.loads((RESULTS / f"{name}.json").read_text())
        print(json.dumps({name: function(data)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
