#!/usr/bin/env python3
"""Verify SW-R06 foundation/adapter lineage and reload execution."""
from __future__ import annotations

import argparse
import gc
import json
import platform
from pathlib import Path
from typing import Any

import torch

from foundation.swr06.adapter import HFAdapter, file_sha256, memory_usage, now

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf"
DATA = ROOT / "benchmarks/swr05/training.jsonl"
PROTOCOL = ROOT / "configs/swr06_protocol.json"


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="experiments/checkpoints/swr06-smollm2-lora-run1/adapter.pt")
    args = parser.parse_args()
    adapter_path = ROOT / args.adapter
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    training_path = ROOT / "experiments/eval/swr06-adapted-training-report.json"
    training = json.loads(training_path.read_text(encoding="utf-8")) if training_path.exists() else {}
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"id": name, "passed": bool(passed), "detail": detail})

    base_hash = file_sha256(MODEL)
    expected_base = "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53"
    check("original_foundation_unchanged", base_hash == expected_base, {"path": str(MODEL.relative_to(ROOT)), "sha256": base_hash, "expected": expected_base, "bytes": MODEL.stat().st_size})
    adapter_hash = file_sha256(adapter_path) if adapter_path.exists() else None
    check("adapter_present_and_hashed", adapter_path.exists() and adapter_hash is not None, {"path": str(adapter_path.relative_to(ROOT)), "sha256": adapter_hash, "bytes": adapter_path.stat().st_size if adapter_path.exists() else 0})
    payload = torch.load(adapter_path, map_location="cpu", weights_only=False) if adapter_path.exists() else {}
    tensors = payload.get("tensors", {})
    nonzero = sum(int(torch.count_nonzero(value)) for value in tensors.values())
    check("adapter_lineage_and_nonzero_tensors", payload.get("format") == "swr06-lora-v1" and payload.get("base_gguf_sha256") == base_hash and nonzero > 0, {
        "format": payload.get("format"), "base_gguf_sha256": payload.get("base_gguf_sha256"),
        "tensor_count": len(tensors), "nonzero_values": nonzero,
    })
    check("training_data_hash_unchanged", file_sha256(DATA) == protocol["adaptation"]["training_data_sha256"], {"path": str(DATA.relative_to(ROOT)), "sha256": file_sha256(DATA)})
    selected = training.get("config", {}).get("selected_training_ids", [])
    rows = {row["id"]: row for row in (json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip())}
    check("training_split_only", bool(selected) and all(rows.get(item, {}).get("split") == "train" for item in selected), {"selected_ids": len(selected), "all_train": all(rows.get(item, {}).get("split") == "train" for item in selected)})
    check("fixed_final_step_report", training.get("steps_done") == protocol["adaptation"]["steps"] and not training.get("validation", {}).get("used_for_checkpoint_selection", True), {"steps_done": training.get("steps_done"), "expected": protocol["adaptation"]["steps"]})
    messages = [{"role": "user", "content": "Reply with only the code word: silver."}]
    responses = []
    for index in range(2):
        adapter = HFAdapter(MODEL, adapter_path=adapter_path, n_ctx=protocol["generation"]["context_tokens"], n_threads=2)
        response = adapter.generate(messages, max_new_tokens=32, seed=protocol["generation"]["seed"])
        responses.append(response)
        adapter.close()
        del adapter
        gc.collect()
    check("adapted_checkpoint_executed", bool(responses[0].get("raw_output")) and int(responses[0].get("generated_token_count") or 0) > 0, {"raw_output": responses[0].get("raw_output"), "generated_token_count": responses[0].get("generated_token_count")})
    check("adapted_reload_deterministic", responses[0].get("raw_output") == responses[1].get("raw_output") and responses[0].get("generated_token_ids") == responses[1].get("generated_token_ids"), {"first": responses[0].get("raw_output"), "second": responses[1].get("raw_output")})
    check("adapter_hash_stable_after_reload", file_sha256(adapter_path) == adapter_hash, {"before": adapter_hash, "after": file_sha256(adapter_path)})
    result = {
        "schema_version": "swr06-checkpoint-integrity-v1", "created_at": now(),
        "checkpoint_type": "LoRA adapter plus immutable external GGUF base; not a standalone native checkpoint",
        "lineage": {
            "native_silverwing": False, "base_foundation": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "base_revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            "quantization": "QuantFactory Q4_1 GGUF", "base_gguf_sha256": base_hash,
            "adaptation": "LoRA q_proj/v_proj, rank 4, alpha 8", "adapter_sha256": adapter_hash,
            "training_data_sha256": file_sha256(DATA), "training_split": "train",
            "hardware": "CPU, 2 threads", "duration_seconds": training.get("duration_seconds"),
            "validation": training.get("validation"), "platform": platform.platform(),
        },
        "checks": checks, "checks_passed": sum(item["passed"] for item in checks), "checks_total": len(checks),
        "all_checks_passed": all(item["passed"] for item in checks),
        "capability_qualified": False, "production_ready": False,
        "raw_reload_responses": [{"raw_output": row.get("raw_output"), "generated_token_ids": row.get("generated_token_ids"), "finish_reason": row.get("finish_reason")} for row in responses],
        "memory": memory_usage(),
    }
    _write(ROOT / "experiments/eval/swr06-checkpoint-integrity.json", result)
    _write(ROOT / "SW-R06-CHECKPOINT-INTEGRITY.json", result)
    print(json.dumps({"checks_passed": result["checks_passed"], "checks_total": result["checks_total"], "all_checks_passed": result["all_checks_passed"], "production_ready": False}, indent=2), flush=True)
    return 0 if result["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
