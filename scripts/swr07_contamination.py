#!/usr/bin/env python3
"""Audit exact SW-R07 held-out overlap without claiming semantic independence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from foundation.swr07.artifacts import ROOT, load_json, write_json
from foundation.swr07.benchmark import normalize_text, read_jsonl


def _rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    value = load_json(path)
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        items = value.get("items", [])
        return [row for row in items if isinstance(row, dict)]
    return []


def _prompt(row: dict[str, Any]) -> str:
    return normalize_text(row.get("prompt", row.get("instruction", "")))


def _answer(row: dict[str, Any]) -> str:
    return normalize_text(row.get("answer", row.get("response", "")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-out", type=Path, default=ROOT / "benchmarks/swr07/held_out.jsonl")
    parser.add_argument("--training", type=Path, action="append", default=[])
    parser.add_argument("--reference", type=Path, action="append", default=[])
    args = parser.parse_args()
    held_out = _rows(args.held_out)
    training_paths = args.training or [ROOT / "benchmarks/swr05/training.jsonl"]
    reference_paths = args.reference or sorted((ROOT / "benchmarks/swr05").glob("*.json")) + sorted((ROOT / "benchmarks/swr05").glob("*.jsonl"))
    training_rows = [row for path in training_paths if path.exists() for row in _rows(path)]
    reference_rows = [row for path in reference_paths if path.exists() and path.resolve() != args.held_out.resolve() for row in _rows(path)]
    train_prompts = {_prompt(row) for row in training_rows if _prompt(row)}
    train_answers = {_answer(row) for row in training_rows if _answer(row)}
    reference_prompts = {_prompt(row) for row in reference_rows if _prompt(row)}
    prompt_overlap: list[str] = []
    response_overlap: list[str] = []
    short_answer_collisions: list[str] = []
    for row in held_out:
        prompt = _prompt(row)
        answer = _answer(row)
        if prompt in train_prompts or prompt in reference_prompts:
            prompt_overlap.append(str(row["id"]))
        if answer and len(answer) >= 16 and answer in train_answers:
            response_overlap.append(str(row["id"]))
        elif answer and answer in train_answers:
            short_answer_collisions.append(str(row["id"]))
    report = {
        "schema_version": "swr07-contamination-audit-v1",
        "status": "not_cleared_semantic_audit_incomplete",
        "held_out": str(args.held_out),
        "training_files_examined": [str(path) for path in training_paths if path.exists()],
        "reference_files_examined": [str(path) for path in reference_paths if path.exists()],
        "exact_prompt_overlap": prompt_overlap,
        "substantive_complete_response_overlap": response_overlap,
        "short_generic_answer_collisions_not_determinative": short_answer_collisions,
        "exact_checks_passed": not prompt_overlap and not response_overlap,
        "semantic_independence": "unverified",
        "required_next_step": "Independent near-duplicate/paraphrase and external-corpus review; no training or qualification claim until cleared.",
        "production_ready": False,
    }
    write_json(ROOT / "experiments/eval/swr07-contamination-audit.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["exact_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
