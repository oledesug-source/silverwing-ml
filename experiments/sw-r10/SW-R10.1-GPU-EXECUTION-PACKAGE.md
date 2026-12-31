# SW-R10.1 GPU Execution Package

**Status: NOT EXECUTED.** Nothing in this package has been run against a GPU or a real foundation snapshot. Measured state of this host:

| Check | Result (measured) |
|---|---|
| CUDA GPU | none. `nvidia-smi` is absent. `torch.cuda.is_available()` = False (torch 2.16.0, CUDA build, no device) |
| RAM / disk | 3.9 GB RAM, 2 vCPU; root filesystem 21 GB, about 1 GB free after the bounded run |
| huggingface.co | not on the sandbox allowlist. Foundation weights cannot be downloaded from here |
| Training gate (`configs/sw10/qlora_sft.yaml`) | **CLOSED** (rc 2): base weights not pinned; no CUDA GPU |

Do not record GPU qualification, acquisition or adaptation results until the steps below have actually run and produced their
output files.

## 0. Preconditions (all must hold)
1. NVIDIA GPU with at least 16 GB for QLoRA (estimate 7.9 GB; needs about 9.1 GB with overhead). LoRA and CPT need 24 GB-class (estimates 15–16 GB).
2. Free disk of at least 40 GB: base snapshot about 9 GB, plus checkpoints of about 2.5 GB per run (see the disk rule in the P0 analysis).
3. Either network access to huggingface.co (requires an allowlist change), or an official snapshot supplied by the user into `incoming/`.
4. The gate passes after step 4 below. Do not edit the gate to pass it.

## 1. Environment
```bash
python3.11 -m venv /opt/sw-gpu && . /opt/sw-gpu/bin/activate
# torch: install the wheel that matches the driver's CUDA version (not pinned here; check nvidia-smi first)
pip install torch --index-url https://download.pytorch.org/whl/cu<CUDA_TAG>
# Candidate pins: current PyPI releases checked on 2026-12-31. Each must be validated on the GPU host before use.
pip install "transformers==5.27.1" "peft==0.22.0" "accelerate==1.16.0" "bitsandbytes==0.51.0" \
            "safetensors==0.8.0" "trl==1.21.0" "pyyaml" "numpy"
```
Validation required before the pins are accepted: `AutoConfig.from_pretrained` on the pinned snapshot must load the Qwen3.5 architecture
(it is a hybrid Gated DeltaNet / gated-attention model). If it does not, record the transformers version that does, with evidence.
Linear-attention kernels named by the model card must also be installed and imported.

## 2. GPU detection (record the output)
```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)"
```
Store the output in `experiments/sw-r10/gpu/<host-id>.txt` with the date. A missing or failing GPU keeps the gate closed.

## 3. Acquisition (two routes; neither has been run)
**Route A — network (needs allowlist change):**
```bash
# <REVISION_SHA> must be read from the model page on huggingface.co at acquisition time. It is NOT known yet and must not be guessed.
huggingface-cli download Qwen/Qwen3.5-4B --revision <REVISION_SHA> --local-dir incoming/qwen3.5-4b
huggingface-cli download Qwen/Qwen3-4B   --revision <REVISION_SHA2> --local-dir incoming/qwen3-4b
```
**Route B — user-supplied:** place the complete official snapshot (all files, with the revision SHA from the model page) in `incoming/<model>/`.

Then record the hashes of every file, and verify them:
```bash
python scripts/sw10_artifact_import.py --help   # usage: hash-gated import; see its docstring
```
Without a supplied SHA-256 list the import is recorded as **trust-on-first-use**, not verified. Say so in the record.

Licence to record from the official repository, not from third-party pages: Qwen3.5-4B and Qwen3-4B are listed as Apache-2.0 on their
model cards (search results only; confirm from the LICENSE file at the pinned revision).

## 4. Gate and memory profile
```bash
python scripts/sw10_training_gate.py --config configs/sw10/qlora_sft.yaml   # must print GATE: OPEN before any training
python scripts/sw10_gpu_estimator.py                                      # analytic estimate only
```
Measured profile (to be produced on the GPU host; the procedure is the record):
- load the snapshot in NF4 and in bf16; record `torch.cuda.max_memory_allocated()` after load;
- one forward+backward at sequence 2048, micro-batch 1, with gradient checkpointing on; record the peak;
- one optimizer step; record the peak again;
- compare with the analytic estimate (7.9 GB QLoRA) and record the difference.

## 5. QLoRA configuration
`configs/sw10/qlora_sft.yaml`: QLoRA SFT, NF4 base, LoRA rank 16, sequence 2048, micro-batch 1, gradient accumulation 16,
learning rate 2e-4, `paged_adamw_8bit`, bf16 compute, 2 epochs, gradient checkpointing on.

**Gaps that block the gate, recorded here rather than fixed silently:**
- `dataset: sft_subset` is not a pinned release. The gate requires `dataset_release_pinned`. It must name a verified release (the usable
  SFT pool from `SW-R10-USABLE-POOL.json` is a candidate, 6,518 records, with its hash recorded).
- `base_weights_sha256_pinned` cannot be true until step 3 produces the SHA-256 list.
- `blocked_by: []` is empty although training is blocked. The gate, not this field, enforces the block. This is a known inconsistency.
- The Silverwing tokenizer is not used with the foundation model; the Qwen tokenizer and chat template must be used.

## 6. Baseline evaluation (not run)
Zero-shot baseline of the unmodified foundation model on the project's benchmark sets, using the model's own chat template:
- `benchmarks/math/math-v1.jsonl` (200 items) and `benchmarks/unified/unified-v2.jsonl` (320 items).
- Use `scripts/run_benchmark.py` only after confirming it accepts an external model and tokenizer. If it does not, extend it under a new identity.
- Record: model revision, prompt template, decoding settings, parsed-answer rate, accuracy, and the contamination check result from the SW-R10C 8-gram detector.
- Benchmark items must not appear in any training pool (already enforced in `SW-R10-USABLE-POOL.json`).

## 7. Adaptation procedure (after the gate opens)
1. Write a new config with the pinned dataset release and the snapshot SHA-256, under `configs/sw10/`. Do not edit the existing file.
2. Train into a new directory `experiments/foundation/<run-id>/` (never into a historical checkpoint path).
3. Save an adapter-only checkpoint with the base SHA-256, dataset hash, config digest and tokenizer identity recorded.
4. Evaluate the adapter against the zero-shot baseline on the same benchmark sets, same template and decoding.
5. Only an adapter that beats the baseline on pre-registered metrics, with contamination checks passing, may be reported as an improvement. None exists yet.

## What this package does not claim
No acquisition, no GPU qualification, no memory measurement, no baseline, no training, and no capability result.
