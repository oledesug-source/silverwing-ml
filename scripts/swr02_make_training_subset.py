#!/usr/bin/env python3
"""Create a deterministic, hashed bounded subset for the SW-R02 CPU run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from foundation.corpus.schema import DocumentRecord
from foundation.corpus.storage import ShardWriter
from foundation.corpus.verify import verify_dataset
from foundation.tokenizer import TokenizerV2

SOURCE = ROOT / "experiments/swr02/math-corrected-corpus"
OUTPUT = ROOT / "experiments/swr02/training-corpus"
COUNTS = {"train": 256, "validation": 32, "test": 16}


def load_records() -> dict[str, list[DocumentRecord]]:
    result: dict[str, list[DocumentRecord]] = {}
    for split in COUNTS:
        records = []
        for path in sorted(SOURCE.glob(f"{split}.*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(DocumentRecord.from_dict(json.loads(line)))
        result[split] = records
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace only files in the SW-R02-owned subset directory")
    args = parser.parse_args()
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        if not args.force:
            raise SystemExit(f"refusing to overwrite {OUTPUT}; use --force for this generated subset")
        for path in OUTPUT.iterdir():
            if path.is_file() or path.is_symlink():
                path.unlink()
            else:
                raise SystemExit(f"refusing to remove directory {path}")
    source_manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = TokenizerV2.load(ROOT / "experiments/tokenizer")
    selected: dict[str, list[DocumentRecord]] = {}
    selection_evidence = {}
    for split, count in COUNTS.items():
        records = load_records()[split]
        ordered = sorted(records, key=lambda record: hashlib.sha256((record.document_id + ":swr02-subset-v1").encode()).hexdigest())
        chosen = ordered[:count]
        if len(chosen) != count:
            raise SystemExit(f"not enough {split} records")
        for record in chosen:
            record.split = split
            record.flags = dict(record.flags)
            record.flags["subset_of"] = source_manifest["dataset_hash"]
            record.flags["subset_selection"] = "sha256(document_id + ':swr02-subset-v1')"
        selected[split] = chosen
        selection_evidence[split] = [{"document_id": r.document_id, "content_hash": r.content_hash} for r in chosen]
    manifest = ShardWriter(OUTPUT, dataset_name="silverwing-swr02-bounded-training-v1").write(selected)
    manifest["created_at"] = "2026-12-30T00:00:00+00:00"
    manifest["swr02_subset"] = {
        "source_dataset": str(SOURCE.relative_to(ROOT)),
        "source_dataset_hash": source_manifest["dataset_hash"],
        "selection": "per-split stable SHA-256 ordering by document_id + ':swr02-subset-v1'",
        "counts": COUNTS,
        "tokenizer_hash": tokenizer.digest(),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    verification = verify_dataset(OUTPUT, expected_dataset_hash=manifest["dataset_hash"])
    if not verification.ok:
        raise SystemExit(json.dumps(verification.to_dict(), indent=2))
    report = {
        "schema_version": "swr02-training-subset-v1",
        "source_dataset_hash": source_manifest["dataset_hash"],
        "subset_dataset_hash": manifest["dataset_hash"],
        "subset_manifest": str(OUTPUT.relative_to(ROOT) / "manifest.json"),
        "counts": {split: len(records) for split, records in selected.items()},
        "tokens": {split: manifest["splits"][split]["tokens"] for split in selected},
        "verification": verification.to_dict(),
        "selected_records": selection_evidence,
    }
    path = ROOT / "experiments/eval/swr02-training-subset.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"subset_dataset_hash": manifest["dataset_hash"], "counts": report["counts"], "tokens": report["tokens"], "verification": verification.ok}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
