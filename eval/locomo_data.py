"""Load and verify frozen LoCoMo question sets from the pinned dataset."""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

IDS = Path(__file__).with_name("locomo_ids.json")
HOLDOUT = IDS.with_name("locomo_holdout_100.json")
MANIFESTS = {"dev": IDS, "holdout": HOLDOUT}
DATA_DIR = Path(".friday/eval_cache")
FILENAME = "locomo10.json"
SEED = "friday-locomo-holdout-v1"
CATEGORIES = {1: "multi", 2: "temporal", 4: "single", 5: "adversarial"}
QUESTIONS_PER_CATEGORY = 25


def read_manifest(split="dev"):
    return json.loads(MANIFESTS[split].read_text(encoding="utf-8"))


def read_dataset(root=DATA_DIR, *, download=False):
    dev = read_manifest()
    path = root / FILENAME
    if download and not path.exists():
        url = f"https://raw.githubusercontent.com/snap-research/locomo/{dev['commit']}/data/{FILENAME}"
        with urlopen(url, timeout=60) as response:
            body = response.read()
        if sha256(body).hexdigest() != dev["sha256"]:
            raise ValueError("LoCoMo download digest mismatch")
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(body)
        Path(tmp.name).replace(path)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != dev["sha256"]:
        raise ValueError("LoCoMo cache digest mismatch")
    return json.loads(raw)


def question_key(manifest, row):
    """Dev rows use their manifest's single sample ID."""
    return (row["sample_id"] if "sample_id" in row else manifest["sample_id"], row["index"])


def order_key(*parts):
    return sha256("/".join((SEED, *map(str, parts))).encode()).hexdigest()


def freeze_holdout(dataset):
    dev = read_manifest()
    excluded = {question_key(dev, q) for q in dev["questions"]}
    samples = {s["sample_id"]: s for s in dataset}
    if len(samples) != 10 or len(samples) != len(dataset):
        raise ValueError("Expected 10 unique LoCoMo samples")
    sample_ids = sorted(samples)
    totals = Counter()
    questions = []
    for category in CATEGORIES:
        eligible = {
            sid: sorted(
                (i for i, q in enumerate(samples[sid]["qa"])
                 if q["category"] == category and (sid, i) not in excluded),
                key=lambda i: (order_key("question", sid, i), i),
            )
            for sid in sample_ids
        }
        if sum(map(len, eligible.values())) < QUESTIONS_PER_CATEGORY:
            raise ValueError(f"Insufficient LoCoMo holdout questions for category {category}")
        counts = Counter()
        for _ in range(QUESTIONS_PER_CATEGORY):
            # Minimize imbalance in the current category first, then across categories.
            sid = min(
                (sid for sid in sample_ids if counts[sid] < len(eligible[sid])),
                key=lambda sid: (counts[sid], totals[sid], order_key("sample", category, sid), sid),
            )
            questions.append({"sample_id": sid, "index": eligible[sid][counts[sid]], "category": category})
            counts[sid] += 1
            totals[sid] += 1
    return {
        "commit": dev["commit"], "sha256": dev["sha256"], "seed": SEED,
        "sample_ids": sample_ids,
        "questions": sorted(questions, key=lambda row: (row["sample_id"], row["index"])),
    }


def load_samples(root=DATA_DIR, *, split="dev", download=False):
    manifest = read_manifest(split)
    dataset = read_dataset(root, download=download)
    if split == "holdout" and manifest != freeze_holdout(dataset):
        raise ValueError("LoCoMo Holdout differs from the pinned selection")
    sample_ids = manifest["sample_ids"] if split == "holdout" else [manifest["sample_id"]]
    by_id = {s["sample_id"]: s for s in dataset}
    samples = {sid: by_id[sid] for sid in sample_ids}
    for row in manifest["questions"]:
        sid, index = question_key(manifest, row)
        questions = samples[sid]["qa"]
        if not 0 <= index < len(questions) or questions[index]["category"] != row["category"]:
            raise ValueError("LoCoMo question differs from the pinned dataset")
    return samples, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=MANIFESTS, default="dev")
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("FRIDAY_EVAL_CACHE", DATA_DIR)))
    parser.add_argument("--regenerate", action="store_true", help="print the regenerated Holdout manifest")
    args = parser.parse_args()
    if args.regenerate:
        if args.split != "holdout":
            parser.error("--regenerate requires --split holdout")
        print(json.dumps(freeze_holdout(read_dataset(args.cache)), indent=2))
    else:
        samples, manifest = load_samples(args.cache, split=args.split)
        print(f"Verified {len(manifest['questions'])} LoCoMo {args.split} questions across {len(samples)} samples")


if __name__ == "__main__":
    main()
