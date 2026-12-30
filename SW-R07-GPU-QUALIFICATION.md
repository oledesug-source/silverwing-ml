# SW-R07 GPU Qualification

Generated: 2026-12-30T20:52:43.625310+00:00

**Status: blocked — no accessible CUDA device; model qualification was not run.**

The local probe found `cuda_available=false`, `device_count=0`, Torch `2.5.1+cu124`, and Torch CUDA build `12.4`. A CUDA-enabled Torch build without an allocated device is not a GPU qualification.

The verified primary-compatible runtime pin is Transformers 5.27.1 with Torch ≥2.6 and Hub ≥2.4 (`configs/swr07_runtime.json`). The local Transformers 4.57.6/Torch 2.5.1 environment is incompatible and lacks the primary architecture; no runtime installation or compatibility pass is claimed.

## Required qualification evidence

A future pass requires all of the following for the exact official checkpoint and runtime:

1. allocated device identity, driver/CUDA runtime, and approval reference for external allocation;
2. finite model forward loss;
3. backward pass through trainable LoRA parameters;
4. optimizer step that changes those parameters;
5. adapter checkpoint save, reload, and parameter equality;
6. end-to-end timing and peak allocated/reserved device memory.

The implementation in `foundation/swr07/runtime.py` fails closed if any check is absent. No forward, backward, optimizer, checkpoint save/reload, timing, or memory measurement was possible here. No checkpoint was promoted.

## Exact compute dependency

The official BF16 weight shards alone occupy about **9.32 GB decimal** for the primary and **8.05 GB decimal** for the secondary. Device memory must additionally cover runtime workspace, activations, KV cache, optimizer state, evaluation buffers, and checkpoint copies; no qualified minimum has been measured. A compatible CUDA-enabled PyTorch runtime and sufficient host/disk storage are also required.

If local acceleration cannot be provided, an organization owner must explicitly approve and configure an external GPU allocation. This session did not provision paid compute, create an account, request credentials, or bypass provider restrictions. GitHub GPU larger runners are plan/billing dependent; no runner was provisioned.

Evidence: `experiments/eval/swr07-gpu-qualification.json`.

The fixed filesystem/process isolation self-test separately passed (`experiments/eval/swr07-security-evidence.json`). That is infrastructure security evidence only; it is not GPU, model tool, or production-isolation qualification.
