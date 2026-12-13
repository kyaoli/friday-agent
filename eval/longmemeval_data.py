"""Load and verify frozen LongMemEval-S question sets from the pinned dataset."""

import argparse
import json
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("longmemeval_ids.json")
HOLDOUT = MANIFEST.with_name("longmemeval_holdout_28.json")
MANIFESTS = {"dev": MANIFEST, "holdout": HOLDOUT}
DATA_DIR = Path(".friday/eval_cache/longmemeval")
FILENAME = "longmemeval_s_cleaned.json"
URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
    "98d7416c24c778c2fee6e6f3006e7a073259d48f/" + FILENAME
)
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
SEED = "friday-longmemeval-v1"
HOLDOUT_SEED = "friday-longmemeval-holdout-v1"
COUNTS = {"knowledge-update": 12, "single-session-preference": 10, "abstention": 8}
HOLDOUT_COUNTS = dict.fromkeys((
    "knowledge-update", "multi-session", "temporal-reasoning", "single-session-user",
    "single-session-assistant", "single-session-preference", "abstention",
), 4)
SESSION_LIMIT = 10


def read_manifest(split="dev"):
    return json.loads(MANIFESTS[split].read_text(encoding="utf-8"))


def check_digest(path, expected=SHA256):
    with path.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("LongMemEval dataset SHA-256 mismatch")


def read_dataset(root=DATA_DIR, *, download=False):
    path = root / FILENAME
    if download and not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, delete=False) as tmp:
            target = Path(tmp.name)
        try:
            with target.open("wb") as out, urlopen(URL, timeout=60) as response:
                copyfileobj(response, out)
            check_digest(target)
            target.replace(path)
        finally:
            target.unlink(missing_ok=True)
    check_digest(path)
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def category(question):
    return "abstention" if question["question_id"].endswith("_abs") else question["question_type"]


def order_key(*parts, seed=SEED):
    return sha256("/".join((seed, *parts)).encode()).hexdigest()


def slice_sessions(question, *, limit=SESSION_LIMIT):
    ids, dates, sessions = (question[k] for k in ("haystack_session_ids", "haystack_dates", "haystack_sessions"))
    evidence = set(question["answer_session_ids"])
    if not (len(ids) == len(dates) == len(sessions)) or not evidence <= set(ids):
        raise ValueError("Invalid official session alignment or missing evidence")
    indices = list(range(len(ids)))
    if limit is not None:
        required = [i for i, sid in enumerate(ids) if sid in evidence]
        if len(required) > limit:
            raise ValueError("The evidence alone exceeds the session budget")
        distractors = sorted(
            (i for i, sid in enumerate(ids) if sid not in evidence),
            key=lambda i: (order_key("session", question["question_id"], ids[i], str(i)), i),
        )
        indices = required + distractors[: limit - len(required)]
    # The source weekday is retained verbatim. Date and clock order the slices, with
    # source array position breaking timestamp ties (including duplicate session IDs).
    indices.sort(key=lambda i: (dates[i][:10], dates[i][-5:], i))
    return [{"index": i, "session_id": ids[i], "date": dates[i], "evidence": ids[i] in evidence} for i in indices]


def freeze_questions(dataset, *, split="dev"):
    if split == "dev":
        counts, seed, limit, excluded = COUNTS, SEED, SESSION_LIMIT, set()
    elif split == "holdout":
        counts, seed, limit = HOLDOUT_COUNTS, HOLDOUT_SEED, None
        excluded = {case["question_id"] for case in read_manifest()["questions"]}
    else:
        raise ValueError(f"Unknown split {split!r}")
    frozen = []
    ids = [q["question_id"] for q in dataset]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate official question ID")
    for kind, count in counts.items():
        questions = sorted(
            (q for q in dataset if q["question_id"] not in excluded and category(q) == kind),
            key=lambda q: (order_key("question", q["question_id"], seed=seed), q["question_id"]),
        )
        if len(questions) < count:
            raise ValueError(f"Insufficient questions for {kind}")
        for i, q in enumerate(questions[:count]):
            frozen.append({
                "question_id": q["question_id"],
                "category": kind,
                "question_type": q["question_type"],
                "question_date": q["question_date"],
                **({"smoke": i == 0} if split == "dev" else {}),
                "sessions": slice_sessions(q, limit=limit),
            })
    return frozen


def freeze_holdout(dataset):
    return {
        "url": URL, "sha256": SHA256, "seed": HOLDOUT_SEED, "session_limit": None,
        "questions": freeze_questions(dataset, split="holdout"),
    }


def load_cases(*, smoke, root=DATA_DIR, split="dev", download=True):
    if split == "holdout" and smoke:
        raise ValueError("Smoke runs require the Dev split")
    manifest = read_manifest(split)
    if split == "dev" and (manifest["url"], manifest["sha256"], manifest["seed"]) != (URL, SHA256, SEED):
        raise ValueError("Manifest source or sampling metadata differs from the pinned values")
    dataset = read_dataset(root, download=download)
    picks = manifest["questions"]
    if split == "holdout":
        matches = manifest == freeze_holdout(dataset)
    else:
        matches = freeze_questions(dataset) == [{k: v for k, v in q.items() if k != "update"} for q in picks]
    if not matches:
        raise ValueError("Frozen question or session selection differs from the pinned dataset")
    by_id = {q["question_id"]: q for q in dataset}
    return [(case, by_id[case["question_id"]]) for case in picks if not smoke or case["smoke"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=MANIFESTS, default="dev")
    parser.add_argument("--cache", type=Path, default=DATA_DIR)
    parser.add_argument("--regenerate", action="store_true", help="print the regenerated Holdout manifest")
    args = parser.parse_args()
    if args.regenerate:
        if args.split != "holdout":
            parser.error("--regenerate requires --split holdout")
        print(json.dumps(freeze_holdout(read_dataset(args.cache)), indent=2))
    else:
        cases = load_cases(smoke=False, root=args.cache, split=args.split, download=False)
        print(f"Verified {len(cases)} LongMemEval {args.split} questions")


if __name__ == "__main__":
    main()
