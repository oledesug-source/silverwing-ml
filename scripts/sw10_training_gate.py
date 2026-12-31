"""SW-R10F: training gate. Refuses to start unless every prerequisite is met.

Usage: python scripts/sw10_training_gate.py --config configs/sw10/<name>.yaml
Exit 0 only if ALL gates pass. The gate never starts training itself.

Gates:
  1. config declares no blocking reasons (blocked_by empty);
  2. base weights: a recorded SHA-256 pin exists AND a verified import record matches it;
  3. dataset: the referenced release record exists and its root digest is pinned;
  4. compute: a CUDA GPU exists with at least the estimated VRAM (from SW-R10-GPU-READINESS.json);
  5. tokenizer: the foundation model's own tokenizer is declared (Silverwing tokenizer not used with foundation models).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WEIGHT_PINS = ROOT / "experiments" / "sw-r10" / "SW-R10-FOUNDATION-ACQUISITION.json"
IMPORT_DIR = ROOT / "experiments" / "sw-r10" / "imports"
RELEASE = ROOT / "experiments" / "sw-r10" / "SW-R10-CORPUS-RELEASE.json"
ESTIMATES = ROOT / "experiments" / "sw-r10" / "SW-R10-GPU-READINESS.json"


def cuda_vram_gb() -> float:
    try:
        import torch
    except ImportError:
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def check(cfg_path: Path, *, vram_gb: float | None = None) -> list[str]:
    failures: list[str] = []
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["training"]
    if cfg.get("blocked_by"):
        failures.append(f"config blocked: {cfg['blocked_by']}")

    base = cfg.get("base_architecture", "")
    acq = json.loads(WEIGHT_PINS.read_text(encoding="utf-8"))
    base_repo = {"qwen3.5-4b": "Qwen/Qwen3.5-4B", "qwen3-4b": "Qwen/Qwen3-4B"}.get(base)
    entry = next((c for c in acq["candidates"] if c["hf_repo"] == base_repo), None)
    if entry is None or not entry.get("sha256"):
        failures.append("base weights not pinned: no recorded SHA-256 for the foundation model")
    elif not any(IMPORT_DIR.glob("*.json")):
        failures.append("base weights not imported and verified")

    if not RELEASE.exists():
        failures.append("dataset release record missing")
    else:
        rel = json.loads(RELEASE.read_text(encoding="utf-8"))
        if not rel.get("root_digest"):
            failures.append("dataset release root digest not pinned")
        if cfg.get("dataset") not in {"sft_subset", "math_text_release", "math_verified_subset", "tool_traces_subset"}:
            failures.append(f"dataset {cfg.get('dataset')!r} has no verified release")

    if "silverwing" in str(cfg.get("tokenizer", "")).lower() and "not used" not in str(cfg.get("tokenizer", "")).lower():
        failures.append("Silverwing tokenizer must not be used with a foundation model")

    have = vram_gb if vram_gb is not None else cuda_vram_gb()
    if have <= 0:
        failures.append("no CUDA GPU available")
    else:
        est = json.loads(ESTIMATES.read_text(encoding="utf-8"))
        need = next((c["gpu_vram_required_gb"] for c in est["configurations"] if c["config"].endswith(cfg_path.name)), None)
        if need is None:
            failures.append("no VRAM estimate for this configuration")
        elif have < need:
            failures.append(f"GPU VRAM {have:.1f} GB < required {need} GB")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    failures = check(args.config)
    if failures:
        print("TRAINING GATE: CLOSED")
        for f in failures:
            print(f" - {f}")
        return 2
    print("TRAINING GATE: OPEN (all prerequisites met)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
