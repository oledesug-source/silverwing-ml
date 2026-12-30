#!/usr/bin/env python3
"""Create the small, deterministic SW-R03 synthetic adaptation/benchmark release."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from benchmarks.dataset import BenchmarkItem
from benchmarks.guard import audit_contamination

VERSION = "swr03-synthetic-v1"
PROMPT_TEMPLATE = "Question: {prompt}\nAnswer: "


def _arithmetic(split: str, index: int, a: int, b: int, operation: str, heldout: bool = False) -> dict:
    if operation == "add":
        instruction = f"Compute {a} + {b}." if heldout or index % 2 else f"Add {a} and {b}."
        response = a + b
    elif operation == "sub":
        instruction = f"Compute {a} - {b}." if heldout or index % 2 else f"Subtract {b} from {a}."
        response = a - b
    elif operation == "mul":
        instruction = f"Compute {a} * {b}." if heldout or index % 2 else f"Multiply {a} and {b}."
        response = a * b
    else:
        raise ValueError(operation)
    row = {
        "id": f"{split}-{index:02d}",
        "instruction": instruction,
        "response": str(response),
        "track": "arithmetic",
    }
    if split == "test":
        row.update({
            "prompt": instruction,
            "reference": str(response),
            "task_type": "numeric",
            "category": "arithmetic",
            "verification": "exact integer arithmetic",
        })
        row.pop("instruction")
        row.pop("response")
    else:
        row["split"] = split
    return row


def _classification(split: str, index: int, text: str, response: str) -> dict:
    instruction = f"Classify the sentiment: {text}"
    if split == "test":
        return {
            "id": f"{split}-{index:02d}", "prompt": instruction, "reference": response,
            "task_type": "classification", "category": "sentiment", "track": "classification",
            "labels": ["positive", "negative"], "verification": "exact normalized label",
        }
    return {"id": f"{split}-{index:02d}", "split": split, "instruction": instruction, "response": response, "track": "classification"}


def _exact(split: str, index: int, word: str) -> dict:
    instruction = f"Repeat the code word: {word}"
    if split == "test":
        return {
            "id": f"{split}-{index:02d}", "prompt": instruction, "reference": word,
            "task_type": "exact_match", "category": "copying", "track": "exact_text",
            "verification": "exact text after NFKC/whitespace normalization",
        }
    return {"id": f"{split}-{index:02d}", "split": split, "instruction": instruction, "response": word, "track": "exact_text"}


def _json(split: str, index: int, a: int, b: int) -> dict:
    instruction = f"Return the answer as JSON for {a} times {b}."
    answer = {"answer": a * b}
    if split == "test":
        return {
            "id": f"{split}-{index:02d}", "prompt": instruction, "reference": answer,
            "task_type": "json", "category": "structured", "track": "json",
            "verification": "exact decoded JSON equality",
        }
    return {
        "id": f"{split}-{index:02d}", "split": split, "instruction": instruction,
        "response": json.dumps(answer, sort_keys=True), "track": "json",
    }


def _records() -> tuple[list[dict], list[dict]]:
    train = []
    validation = []
    test = []
    train_arithmetic = [
        (7, 5, "add"), (11, 8, "add"), (20, 9, "sub"), (6, 7, "mul"),
        (14, 13, "add"), (18, 4, "sub"), (3, 9, "mul"), (21, 16, "add"),
        (30, 12, "sub"), (4, 8, "mul"), (25, 17, "add"), (25, 7, "sub"),
        (5, 6, "mul"), (32, 19, "add"), (40, 15, "sub"), (7, 8, "mul"),
    ]
    validation_arithmetic = [(10, 19, "add"), (27, 8, "sub"), (5, 7, "mul"), (33, 14, "add"), (45, 21, "sub"), (4, 9, "mul")]
    test_arithmetic = [(13, 17, "add"), (50, 23, "sub"), (6, 11, "mul"), (28, 16, "add"), (36, 18, "sub"), (3, 13, "mul"), (45, 27, "add"), (60, 24, "sub")]
    for index, (a, b, op) in enumerate(train_arithmetic, 1):
        train.append(_arithmetic("train", index, a, b, op))
    for index, (a, b, op) in enumerate(validation_arithmetic, 1):
        validation.append(_arithmetic("validation", index, a, b, op))
    for index, (a, b, op) in enumerate(test_arithmetic, 1):
        test.append(_arithmetic("test", index, a, b, op, heldout=True))
    for index, (text, response) in enumerate([
        ("The result is correct.", "positive"), ("The result is wrong.", "negative"),
        ("This answer is clear.", "positive"), ("This answer is confusing.", "negative"),
    ], 1):
        train.append(_classification("train", index, text, response))
    for index, (text, response) in enumerate([("The solution is sound.", "positive"), ("The solution is unsound.", "negative")], 1):
        validation.append(_classification("validation", index, text, response))
    for index, (text, response) in enumerate([("The explanation is accurate.", "positive"), ("The explanation is inaccurate.", "negative")], 1):
        test.append(_classification("test", index, text, response))
    for index, word in enumerate(["silver", "river", "orbit"], 1):
        train.append(_exact("train", index, word))
    validation.append(_exact("validation", 1, "compass"))
    test.append(_exact("test", 1, "lantern"))
    for index, (a, b) in enumerate([(6, 7), (8, 9)], 1):
        train.append(_json("train", index, a, b))
    validation.append(_json("validation", 1, 5, 8))
    test.append(_json("test", 1, 7, 6))
    # IDs are namespaced by track as well as split; the initial helper IDs
    # are local to each fixture family.
    for split, rows in (("train", train), ("validation", validation), ("test", test)):
        counters: Counter[str] = Counter()
        for row in rows:
            track = row["track"]
            counters[track] += 1
            row["id"] = f"{split}-{track}-{counters[track]:02d}"
    return train + validation, test


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    train_validation, test = _records()
    train = [row for row in train_validation if row["split"] == "train"]
    validation = [row for row in train_validation if row["split"] == "validation"]
    training_path = root / "benchmarks/swr03/training.jsonl"
    heldout_path = root / "benchmarks/swr03/heldout.jsonl"
    _write_jsonl(training_path, train_validation)
    _write_jsonl(heldout_path, test)

    all_rows = train_validation + test
    normalized = [_normalize(row.get("instruction", row.get("prompt", ""))) for row in all_rows]
    duplicates = [value for value, count in Counter(normalized).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate prompts across SW-R03 splits: {duplicates}")
    train_prompts = {_normalize(row["instruction"]) for row in train}
    validation_prompts = {_normalize(row["instruction"]) for row in validation}
    test_prompts = {_normalize(row["prompt"]) for row in test}
    pairwise_overlaps = {
        "train_validation_overlap": sorted(train_prompts & validation_prompts),
        "train_heldout_overlap": sorted(train_prompts & test_prompts),
        "validation_heldout_overlap": sorted(validation_prompts & test_prompts),
    }
    if any(pairwise_overlaps.values()):
        raise ValueError(f"SW-R03 split prompt overlap: {pairwise_overlaps}")

    existing_benchmark_overlap = []
    for path in sorted((root / "benchmarks/swr02").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = _normalize(str(row.get("prompt", "")))
            if prompt in test_prompts:
                existing_benchmark_overlap.append({"benchmark": str(path.relative_to(root)), "prompt": prompt})

    audit_items = [
        BenchmarkItem(item_id=row["id"], prompt=row["prompt"], reference=str(row["reference"]), task_type="exact_match")
        for row in test
    ]
    corpus_audits = {}
    for relative in (
        "experiments/swr02/training-corpus",
        "experiments/corpus",
        "experiments/swr02/math-corrected-corpus",
    ):
        corpus = root / relative
        if not corpus.exists():
            corpus_audits[relative] = {"available": False}
            continue
        result = audit_contamination(audit_items, corpus, n=8, threshold=0.6)
        corpus_audits[relative] = {
            "available": True,
            "ok": result["ok"],
            "items_checked": result["items_checked"],
            "flagged_count": result["flagged_count"],
            "flagged_items": result["flagged_items"],
            "method": result["method"],
            "corpus_records": result["corpus_records"],
        }

    manifest = {
        "schema_version": "swr03-dataset-manifest-v1",
        "version": VERSION,
        "source": "new synthetic SW-R03 fixtures; not recovered historical training data",
        "seed": 42,
        "prompt_template": PROMPT_TEMPLATE,
        "training_path": str(training_path.relative_to(root)),
        "training_sha256": _hash(training_path),
        "heldout_path": str(heldout_path.relative_to(root)),
        "heldout_sha256": _hash(heldout_path),
        "counts": {
            "train": len(train), "validation": len(validation), "heldout": len(test),
            "train_tracks": dict(sorted(Counter(row["track"] for row in train).items())),
            "validation_tracks": dict(sorted(Counter(row["track"] for row in validation).items())),
            "heldout_tracks": dict(sorted(Counter(row["track"] for row in test).items())),
        },
        "split_disjointness": {
            "duplicate_normalized_prompts": duplicates,
            **pairwise_overlaps,
            "ok": not duplicates and not any(pairwise_overlaps.values()),
        },
        "existing_swr02_exact_prompt_overlap": existing_benchmark_overlap,
        "corpus_contamination_audits": corpus_audits,
        "limitations": [
            "Exact/n-gram audits do not establish semantic independence or generalization.",
            "Synthetic fixtures are for bounded engineering evaluation, not a claim of native intelligence.",
        ],
    }
    manifest_path = root / "benchmarks/swr03/manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "training_sha256": manifest["training_sha256"],
        "heldout_sha256": manifest["heldout_sha256"],
        "counts": manifest["counts"],
        "split_disjointness_ok": manifest["split_disjointness"]["ok"],
        "existing_swr02_exact_prompt_overlap": existing_benchmark_overlap,
        "corpus_audits": {key: value.get("flagged_count", "unavailable") for key, value in corpus_audits.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
