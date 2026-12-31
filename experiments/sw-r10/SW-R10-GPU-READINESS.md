# SW-R10F GPU Training Readiness

**Status: NOT READY.** This host has 2 vCPU, 3.9 GB RAM, 4.6 GB free disk and **no CUDA GPU**.
All figures below are **analytic estimates, not measurements**. Record: `experiments/sw-r10/SW-R10-GPU-READINESS.json`.
Gate: `scripts/sw10_training_gate.py --config configs/sw10/<name>.yaml` (closed here).

## Formulas (stated in the JSON)
- weights: params × 2 B (bf16) or params × 0.5 × 1.05 (NF4)
- trainable optimiser state: LoRA params × 16 B (fp32 param, grad, two Adam moments)
- activations (checkpointed): B × (S·h·2·L + S·h·16)
- logits + loss: B × S × V × 6 B. This term dominates for the Qwen3.5 vocabulary (248,320).
- overhead 1.5 GB; GPU requirement = 1.15 × total estimate.
- LoRA parameter count: rank × Σ over linear layers (in + out). Qwen3.5 uses card dimensions;
  Qwen3-4B intermediate size is assumed (9,728, unverified). Figures carry about ±30% uncertainty.

## Configurations (`configs/sw10/`)
| Config | Method | Base precision | Rank | Seq | Micro-batch × accum (effective) | LR | Est. VRAM | Needs GPU ≥ | Status |
|---|---|---|---|---|---|---|---|---|---|
| qlora_sft | QLoRA SFT | NF4 | 16 | 2048 | 1 × 16 (16) | 2e-4 | 7.9 GB | 16 GB class | runnable once gate passes |
| lora_sft | LoRA SFT | bf16 | 32 | 2048 | 1 × 16 (16) | 1e-4 | 15.3 GB | 24 GB class | runnable once gate passes |
| math_adapt | Math adaptation (verified-arithmetic subset) | bf16 | 32 | 2048 | 1 × 16 (16) | 1e-4 | 15.3 GB | 24 GB class | runnable once gate passes |
| tool_adapt | Tool-use SFT | bf16 | 16 | 2048 | 1 × 8 (8) | 1e-4 | 14.8 GB | 24 GB class | runnable once gate passes |
| cpt_lora | Continued pretraining (packed) | bf16 | 64 | 2048 | 1 × 32 (32) | 5e-5 | 16.2 GB | 24 GB class | **blocked**: dataset volume below minimum; external web text licence pending |
| science_adapt | Scientific adaptation | bf16 | 32 | 2048 | 1 × 16 (16) | 1e-4 | 15.3 GB | 24 GB class | **blocked**: no verified scientific corpus |

Precision: bf16 compute throughout (fp16 needs separate validation). Gradient checkpointing on. Optimiser: `paged_adamw_8bit` for
QLoRA, `adamw_torch` otherwise. Epochs: 1–3 (see configs).

## Other resource figures
- Full fine-tuning of a 4B model with mixed-precision Adam needs ≈64 GB of GPU memory before activations → out of scope on one 24 GB GPU.
- System RAM: 32 GB recommended for loading the bf16 checkpoint.
- Storage: ≈9.3 GB base weights, ≈1 GB per run for checkpoints and adapters, plus ≈10 GB headroom (≈20 GB total for one run).
- Throughput: not measured; no GPU was available.

## Why training is not started
1. No foundation weights are present (see FOUNDATION-ACQUISITION).
2. The Silverwing corpus is far too small for continued pretraining (see DATA-QUALITY and USABLE-POOL reports).
3. No CUDA GPU is available.
The training gate fails all three checks on this host, which is the intended behaviour.
