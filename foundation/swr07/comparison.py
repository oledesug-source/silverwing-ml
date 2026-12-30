"""Matched baseline/adapted comparison for SW-R07.

The comparison verifies protocol and lineage before calculating deltas.  It does
not promote a checkpoint or convert a score improvement into capability qualification.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from foundation.swr07.artifacts import load_json, write_json


def _raw(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _correct(row: dict[str, Any]) -> bool:
    if "score" in row:
        return bool(row["score"].get("correct"))
    return bool(row.get("correct"))


def compare_runs(baseline_dir: str | Path, adapted_dir: str | Path, output_path: str | Path) -> dict[str, Any]:
    baseline_dir = Path(baseline_dir)
    adapted_dir = Path(adapted_dir)
    baseline = load_json(baseline_dir / "summary.json")
    adapted = load_json(adapted_dir / "summary.json")
    for label, report in (("baseline", baseline), ("adapted", adapted)):
        if report.get("status") != "completed_native_text_only_unpromoted":
            raise ValueError(f"{label} summary is not a completed native-text unpromoted run")
        if report.get("capability_qualified") is not False or report.get("production_ready") is not False:
            raise ValueError(f"{label} summary has an invalid qualification state")
    if adapted.get("adapter", {}).get("lineage_verified") is not True:
        raise ValueError("adapted run lacks verified adapter lineage")
    if baseline.get("adapter") is not None:
        raise ValueError("baseline must be unadapted")
    b_runtime = baseline["runtime"]
    a_runtime = adapted["runtime"]
    for key in ("model", "base_revision", "device", "transformers_version", "torch_version", "torch_cuda_version"):
        if b_runtime.get(key) != a_runtime.get(key):
            raise ValueError(f"runtime mismatch: {key}")
    if baseline.get("seed") != adapted.get("seed") or baseline.get("max_new_tokens") != adapted.get("max_new_tokens"):
        raise ValueError("generation seed/token budget differs")
    if Path(baseline["items_path"]).resolve() != Path(adapted["items_path"]).resolve():
        raise ValueError("baseline and adapted items differ")
    b_raw = _raw(baseline_dir / "raw-generations.jsonl")
    a_raw = _raw(adapted_dir / "raw-generations.jsonl")
    if len(b_raw) != len(a_raw) or not b_raw:
        raise ValueError("raw generation counts differ or are empty")
    deltas = []
    regressions = []
    for b_row, a_row in zip(b_raw, a_raw):
        for key in ("item_id", "domain", "prompt", "rendered_prompt", "seed", "decoding"):
            if b_row.get(key) != a_row.get(key):
                raise ValueError(f"matched protocol mismatch for {b_row.get('item_id')}: {key}")
        b_correct = _correct(b_row)
        a_correct = _correct(a_row)
        delta = int(a_correct) - int(b_correct)
        deltas.append({"item_id": b_row["item_id"], "domain": b_row["domain"], "baseline_correct": b_correct, "adapted_correct": a_correct, "delta": delta})
        if delta < 0:
            regressions.append(b_row["item_id"])
    b_correct = sum(_correct(row) for row in b_raw)
    a_correct = sum(_correct(row) for row in a_raw)
    report = {
        "schema_version": "swr07-controlled-comparison-v1",
        "status": "completed_fixed_runtime_comparison_not_qualified",
        "baseline": str(baseline_dir), "adapted": str(adapted_dir),
        "items": len(b_raw), "baseline_correct": b_correct, "adapted_correct": a_correct,
        "baseline_accuracy": b_correct / len(b_raw), "adapted_accuracy": a_correct / len(b_raw),
        "absolute_correct_delta": a_correct - b_correct,
        "accuracy_delta": (a_correct - b_correct) / len(b_raw),
        "regressed_item_ids": regressions,
        "per_item": deltas,
        "controlled_protocol_verified": True,
        "capability_qualified": False,
        "production_ready": False,
        "checkpoint_promoted": False,
        "note": "A score delta in this fixed runtime is not a capability qualification or production promotion decision.",
    }
    write_json(output_path, report)
    return report


__all__ = ["compare_runs"]
