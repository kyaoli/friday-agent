"""Recompute both scoring views from a redacted artifact using only the standard library."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .longmemeval_data import MANIFESTS, SHA256, read_manifest
from .score import answer_score, avg, ratio, usage, words

ARMS = ("B0_recent", "B1_flat_rag", "F1_friday")
V2_ARM = "friday_v2"
COMPETITOR_ARMS = ("Hermes_0.19.0", "nanobot_0.4.2")
PHASES = ("build", "qa", "judge")
TOOLS = ("memory_read", "session_search")
SCHEMA = 1


def fingerprint(qid, text):
    # A question-scoped equality encoding. This does not protect against guessing
    # a candidate word, so only benchmark responses and references may be encoded.
    return [sha256(f"{qid}\0{word}".encode()).hexdigest()[:32] for word in words(str(text))]


def phrase_spans(tokens, signatures):
    return {
        (start, start + len(phrase))
        for phrase in signatures if phrase
        for start in range(len(tokens) - len(phrase) + 1)
        if tokens[start : start + len(phrase)] == phrase
    }


def score_row(row):
    answer, target = row["answer"], row["reference"]
    refusal = row["category"] == "abstention"
    failed = row["status"] != "completed"
    f1, em = answer_score(answer, target, row["strict_unknown"], 5 if refusal else 0, failed)
    result = {"token_f1": None if refusal else f1, "exact_match": None if refusal else em,
              "strict_abstention": bool(em) if refusal else None,
              "new_fact_hit": None, "old_fact_mentioned": None}
    update = row.get("update")
    if row["category"] == "knowledge-update" and update is not None:
        new = phrase_spans(answer, update["new"]) if not failed else set()
        result["new_fact_hit"] = bool(new)
        if update["old"]:
            old = phrase_spans(answer, update["old"]) if not failed else set()
            # An old alias can be a substring of a longer new value, e.g. number words.
            result["old_fact_mentioned"] = any(
                not any(left <= start and end <= right for left, right in new)
                for start, end in old
            )
    return result


def _rules(scores):
    summary = {}
    for field in scores[0]:
        values = [score[field] for score in scores if score[field] is not None]
        summary[field] = {"mean": avg(values), "n": len(values)}
    return summary


def _judge(rows):
    labels = [r["judge"]["label"] for r in rows if r["judge"]["label"] is not None]
    if any(label not in ("yes", "no") for label in labels):
        raise ValueError("Invalid recorded judge label")
    yes = labels.count("yes")
    return {"yes": yes, "judged": len(labels), "n": len(rows), "accuracy": ratio(yes, len(labels))}


def _phase_usage(rows, phase):
    calls = [c.get("usage") or {} for row in rows for c in row["calls"][phase]]
    metered = [c for c in calls if "prompt_tokens" in c and isinstance(c.get("cached_tokens"), int)]
    prompt = sum(c["prompt_tokens"] for c in metered)
    hit = sum(c["cached_tokens"] for c in metered)
    return {
        **usage(calls),
        "calls": len(calls),
        "cache_metered_calls": len(metered),
        "cache_metered_prompt_tokens": prompt,
        "cache_metered_hit_tokens": hit,
        "cache_metered_hit_rate": ratio(hit, prompt),
    }


def summarize(artifact, *, split="dev"):
    if artifact["schema"] != SCHEMA or artifact["dataset_sha256"] != SHA256:
        raise ValueError("Unsupported artifact or dataset version")
    if artifact.get("split", "dev") != split:
        raise ValueError("Artifact split does not match the requested split")
    mode = artifact["mode"]
    if mode != "full" and not (mode == "smoke" and split == "dev"):
        raise ValueError("Invalid benchmark mode for this split")
    cases = read_manifest(split)["questions"]
    frozen = {case["question_id"]: case for case in cases if mode == "full" or case["smoke"]}
    categories = {qid: case["category"] for qid, case in frozen.items()}
    session_counts = {
        qid: (len(case["sessions"]), sum(s["evidence"] for s in case["sessions"]))
        for qid, case in frozen.items()
    }
    arms = artifact["arms"]
    if not arms or set(arms) - set((*ARMS, V2_ARM, *COMPETITOR_ARMS)):
        raise ValueError("Unknown benchmark arm")
    summary = {}
    shared_questions = None
    for arm, rows in arms.items():
        questions = {r["question_id"]: (r["category"], r["input_sha256"]) for r in rows}
        if not rows or len(questions) != len(rows) or (shared_questions is not None and questions != shared_questions):
            raise ValueError("Arms must contain the same unique questions and inputs")
        if {qid: kind for qid, (kind, _) in questions.items()} != categories:
            raise ValueError("Question IDs or categories do not match the frozen set")
        if split == "holdout" and any(
            (row.get("sessions"), row.get("evidence_sessions")) != session_counts[row["question_id"]]
            for row in rows
        ):
            raise ValueError("Session counts do not match the frozen Holdout")
        shared_questions = questions
        scopes = {kind: [r for r in rows if r["category"] == kind] for kind in sorted({r["category"] for r in rows})}
        scores = {kind: [score_row(r) for r in subset] for kind, subset in scopes.items()}
        gates = Counter()
        sources = Counter()
        for row in rows:
            if row["build"]["gate"]:
                gate = row["build"]["gate"]
                gates.update({"evaluated": gate["evaluated"], "admitted": gate["admitted"]})
                sources.update(gate["sources"])
        tool_names = ("read_session", "session_search") if arm == V2_ARM and "read_session" in rows[0]["tools"] else TOOLS
        summary[arm] = {
            "questions": len(rows),
            "qa_status": dict(Counter(r["status"] for r in rows)),
            "rules": {"all": _rules([s for group in scores.values() for s in group]),
                      **{kind: _rules(group) for kind, group in scores.items()}},
            "official_judge": {"all": _judge(rows), **{kind: _judge(group) for kind, group in scopes.items()}},
            "tokens": {phase: _phase_usage(rows, phase) for phase in PHASES},
            "gate": {"evaluated": gates["evaluated"], "admitted": gates["admitted"],
                     "filtered_rate": ratio(gates["evaluated"] - gates["admitted"], gates["evaluated"]),
                     "sources": dict(sources)},
            "tools": {name: sum(r["tools"][name] for r in rows) for name in tool_names},
            "replay_verified": sum(bool(r["replay"] and r["replay"]["verified"]) for r in rows),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", choices=MANIFESTS, default="dev")
    args = parser.parse_args()
    artifact = json.loads(args.input.read_text(encoding="utf-8"))
    recalculated = summarize(artifact, split=args.split)
    if "summary" in artifact and artifact["summary"] != recalculated:
        raise SystemExit("Saved summary differs from offline recomputation")
    print(json.dumps(recalculated, indent=2))


if __name__ == "__main__":
    main()
