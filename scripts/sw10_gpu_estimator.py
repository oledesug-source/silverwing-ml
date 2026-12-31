"""SW-R10F: analytic memory and storage estimates for the SW-R10 training configurations.

Estimates only; they are not measurements. Each run is labelled with its formula.
Output: experiments/sw-r10/SW-R10-GPU-READINESS.json
"""

from __future__ import annotations

import glob
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "sw-r10" / "SW-R10-GPU-READINESS.json"

ARCH = {
    # Qwen3.5-4B: card values (layers 32, hidden 2560, intermediate 9216, vocab 248320)
    "qwen3.5-4b": {"params": 4.7e9, "layers": 32, "hidden": 2560, "ffn": 9216, "vocab": 248320,
                   "params_source": "4.7B third-party; card says 4B (range given)", "card_dims": True},
    # Qwen3-4B: layers 36, heads 32/8, head_dim 128 (card); intermediate 9728 assumed (unverified)
    "qwen3-4b": {"params": 4.0e9, "layers": 36, "hidden": 2560, "ffn": 9728, "vocab": 151936,
                 "params_source": "4.0B card", "card_dims": False},
}


def lora_params(arch: dict, rank: int) -> int:
    h, f, L = arch["hidden"], arch["ffn"], arch["layers"]
    q_out, kv_out = 4096, 1024  # 32 q heads / 8 kv heads x 128 for Qwen3-4B; approximate for Qwen3.5
    per_layer = (h + q_out) + (h + kv_out) * 2 + (q_out + h) + (h + f) * 2 + (f + h)
    return rank * per_layer * L


def estimate(arch_name: str, cfg: dict) -> dict:
    arch = ARCH[arch_name]
    N, L, h, V = arch["params"], arch["layers"], arch["hidden"], arch["vocab"]
    S, B = cfg["sequence_length"], cfg["micro_batch"]
    precision = cfg["base_precision"]
    weights_gb = N * (0.5 * 1.05 if precision == "nf4" else 2) / 1e9
    trainable = lora_params(arch, cfg["lora_rank"]) if cfg["method"] != "full" else N
    trainable_gb = trainable * 16 / 1e9  # fp32 param + grad + 2 Adam moments (adapter precision)
    ckpt = cfg.get("gradient_checkpointing", True)
    per_layer_act = S * h * 2 * (1 if ckpt else 10)
    activations_gb = B * (per_layer_act * L + S * h * 2 * 8) / 1e9
    logits_gb = B * S * V * 6 / 1e9  # fp32 logits + bf16 copy; dominant for large vocab
    overhead_gb = 1.5
    total_vram = weights_gb + trainable_gb + activations_gb + logits_gb + overhead_gb
    return {
        "architecture": arch_name,
        "parameters": N,
        "parameters_source": arch["params_source"],
        "dimension_source": "model card" if arch["card_dims"] else "partly assumed (see ARCH note)",
        "method": cfg["method"],
        "base_precision": precision,
        "lora_rank": cfg["lora_rank"],
        "trainable_parameters": trainable,
        "vram_gb": {"base_weights": round(weights_gb, 2), "trainable_optimizer_state": round(trainable_gb, 2),
                    "activations_checkpointed": round(activations_gb, 2), "logits_loss": round(logits_gb, 2),
                    "overhead": overhead_gb, "total_estimate": round(total_vram, 2)},
        "system_ram_gb_recommended": 32,
        "storage_gb": {"base_weights": round(N * 2 / 1e9, 1), "checkpoints_and_adapters_per_run": 1.0,
                       "dataset": 0.1, "headroom": 10},
        "formula": "weights = params x bytes(prec); optimizer = trainable x 16 B; activations = B x (S x h x 2 x L [+ 10x if no ckpt] + S x h x 16); logits = B x S x V x 6",
    }


def main() -> int:
    configs = []
    for path in sorted(glob.glob(str(ROOT / "configs" / "sw10" / "*.yaml"))):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        cfg = raw["training"]
        est = estimate(cfg["base_architecture"], cfg)
        est["config"] = str(Path(path).relative_to(ROOT))
        est["training_type"] = cfg["training_type"]
        est["gpu_vram_required_gb"] = round(est["vram_gb"]["total_estimate"] * 1.15, 1)
        est["minimum_gpu_class"] = (
            "16 GB class (T4 lacks bf16; fp16 path needs separate validation)" if est["gpu_vram_required_gb"] <= 14
            else "24 GB (RTX 4090 / L4 class)" if est["gpu_vram_required_gb"] <= 22
            else "40-80 GB (A100/H100 class)")
        configs.append(est)
    ram_check = {
        "full_fine_tune_4B_mixed_precision_adam_gb": round(4.0e9 * (2 + 2 + 12) / 1e9, 1),
        "note": "full fine-tuning is out of scope for a single 24 GB GPU",
    }
    report = {
        "schema": "sw10-gpu-readiness-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": {"cuda_gpu": False, "cpu_count": 2, "ram_gb": 3.9, "disk_free_gb_at_generation": 4.6},
        "status": "NOT READY: no CUDA GPU in this environment; estimates are analytic only",
        "estimates_are_measurements": False,
        "configurations": configs,
        "full_fine_tune_reference": ram_check,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for c in configs:
        print(c["training_type"], c["vram_gb"]["total_estimate"], "GB est; need", c["gpu_vram_required_gb"], c["minimum_gpu_class"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
