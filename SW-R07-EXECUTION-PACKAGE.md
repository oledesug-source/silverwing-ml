# SW-R07 reproducible execution package — blocked snapshot

## Status

This is an execution package, **not** a claim that SW-R07 model work completed.
The current snapshot has official metadata, candidate held-out items, fail-closed
implementation, and infrastructure probes. It has no downloaded Qwen weights,
no qualified GPU, no baseline generations, no adaptation run, no adapted
checkpoint, and no capability qualification. `production_ready=false`.

The primary candidate is `Qwen/Qwen3.5-4B`; the secondary is
`Qwen/Qwen3-4B`. Both are official Apache-2.0 Hugging Face repositories. Exact
revisions, architectures, parameter counts, tokenizer hashes, context limits,
and weight-shard SHA-256 values are in `configs/swr07_foundation_sources.json`.
No mirror, unverified GGUF, remote executor, or `trust_remote_code` path is
authorized by this package.

## Exact unresolved dependencies

1. **Official weight storage and transfer.** The primary repository's two
   safetensors shards total 9,319,828,096 bytes (about 9.32 GB decimal), with
   9,319,904,292 bytes including the index. The secondary shards total
   8,044,982,000 bytes (about 8.04 GB decimal). The recorded local free-space
   probe had 6,621,839,360 bytes available, before runtime and checkpoint
   workspace. Thus the local disk is insufficient even for the weight shards.
   No binary weight download was attempted in this session.
2. **A real CUDA allocation.** This host has no accessible NVIDIA/ROCm device or
   CUDA library. GPU qualification requires allocation, a finite model forward,
   backward, an optimizer step that changes LoRA parameters, adapter save/reload
   equality, timing, and peak memory measurements. Device detection alone is
   not a pass. The required device memory cannot be finalized until those
   measurements are made; BF16 weights alone require about 9.32 GB (primary) or
   8.05 GB (secondary) decimal, excluding runtime workspace, activations, KV
   cache, optimizer state, evaluation buffers, and checkpoint copies.
3. **Approved external compute, if local acceleration is unavailable.** An
   organization owner must explicitly approve and configure an external GPU
   allocation and provide an approval reference. This package does not enable a
   paid plan, create an account, request credentials, or bypass provider
   limits. GitHub GPU larger runners are plan/billing dependent; no runner was
   provisioned. Kaggle was investigated only as documentation; no account or
   credentials are present.
4. **Compatible runtime.** The verified primary-compatible pin is Transformers
   **5.27.1** (Python ≥3.11, Torch ≥2.6, Hub ≥2.4), with PEFT 0.22.0 and
   Accelerate 1.16.0. Install a provider-approved CUDA PyTorch build meeting
   that requirement (planned pin 2.6.0), then install `requirements-swr07.txt`.
   The existing Transformers 4.57.6/Torch 2.5.1 environment is incompatible:
   it lacks the primary architecture and multimodal auto-model class. Record
   exact Torch/CUDA/Transformers versions, wheel hashes, and device in the GPU
   report. Wheel provenance is in `configs/swr07_runtime.json`.
5. **Audited Silverwing training data.** A new training split and its manifest
   are required. The candidate held-out set is not training data. Training must
   exclude every frozen qualification prompt, answer, near-duplicate, paraphrase,
   and semantic equivalent. Exact-overlap checks are only a minimum guard.
6. **Benchmark independence review.** The 17-item candidate set is frozen and
   marked `training_allowed=false`, but semantic independence is explicitly
   unverified. An independent near-duplicate/paraphrase and external-corpus
   review must clear it before qualification.

## Commands for an authorized GPU host

Run from the repository root. Do not run the download command unless the
operator has authorized the transfer and sufficient storage.

```bash
# Verify existing files without downloading (the current local result is blocked).
PYTHONPATH=. python scripts/swr07_acquire.py \
  --model qwen3.5-4b --model-path models/swr07/Qwen3.5-4B

# Explicit official-Hub acquisition on an authorized host with enough disk.
PYTHONPATH=. python scripts/swr07_acquire.py \
  --model qwen3.5-4b --model-path models/swr07/Qwen3.5-4B --download

# Fixed infrastructure isolation probes; these are not model tool evidence.
PYTHONPATH=. python scripts/swr07_security.py

# Real model qualification. External allocation requires an approval reference;
# no credential is accepted or stored by this command.
PYTHONPATH=. python scripts/swr07_gpu_probe.py \
  --model qwen3.5-4b --model-path models/swr07/Qwen3.5-4B \
  --output experiments/eval/swr07-gpu-work --device cuda:0 \
  --external-allocation --approval-reference "$APPROVAL_REFERENCE"

# After a passed GPU report, an audited training split, and a cleared held-out set:
PYTHONPATH=. python scripts/swr07_train.py \
  --model qwen3.5-4b --model-path models/swr07/Qwen3.5-4B \
  --training-data benchmarks/swr07/training.jsonl \
  --qualification-data benchmarks/swr07/held_out.jsonl \
  --gpu-report experiments/eval/swr07-gpu-work/gpu_qualification.json \
  --output experiments/checkpoints/swr07-run1 --steps 32 --seed 0

# Matched native-text baseline and adapted runs use the same items/protocol.
PYTHONPATH=. python scripts/swr07_evaluate.py \
  --model qwen3.5-4b --model-path models/swr07/Qwen3.5-4B \
  --items benchmarks/swr07/native-items.jsonl \
  --output experiments/eval/swr07-baseline \
  --gpu-report experiments/eval/swr07-gpu-work/gpu_qualification.json

PYTHONPATH=. python scripts/swr07_evaluate.py \
  --model qwen3.5-4b --model-path models/swr07/Qwen3.5-4B \
  --items benchmarks/swr07/native-items.jsonl \
  --output experiments/eval/swr07-adapted \
  --gpu-report experiments/eval/swr07-gpu-work/gpu_qualification.json \
  --adapter experiments/checkpoints/swr07-run1/unpromoted-adapter \
  --training-report experiments/checkpoints/swr07-run1/training_report.json

# Verify matched protocol/lineage and calculate controlled score deltas.
PYTHONPATH=. python scripts/swr07_compare.py \
  --baseline experiments/eval/swr07-baseline \
  --adapted experiments/eval/swr07-adapted \
  --output experiments/eval/swr07-controlled-comparison.json

# Tool-assisted items use a separate evaluator and require the security report.
PYTHONPATH=. python scripts/swr07_tool_evaluate.py \
  --model qwen3.5-4b --model-path models/swr07/Qwen3.5-4B \
  --items benchmarks/swr07/tool-items.jsonl \
  --output experiments/eval/swr07-tool \
  --gpu-report experiments/eval/swr07-gpu-work/gpu_qualification.json \
  --security-report experiments/eval/swr07-security-evidence.json \
  --workspace .
```

The candidate release includes separate `native-items.jsonl` (14 items) and
`tool-items.jsonl` (3 items), both derived from the frozen 17-item held-out
set. Native evaluation rejects `allow_tools=true` items. Tool evaluation parses
only `<tool_call>` objects from actual model raw output, requires a passed
isolation report, and never executes a manually constructed request.

## Snapshot consistency audit

After generating the blocked reports and running the test suite, run:

```bash
PYTHONPATH=. python scripts/swr07_verify.py
```

This separate audit checks report presence, blocked success flags, raw-generation
absence, benchmark hashes/splits, probe scope, pytest evidence, and tracked
SW-R07 weight paths. Its pass means only that the blocked snapshot is internally
consistent; it does not certify capability or independence.

## Evidence and Git policy

- Official weights, adapters, and checkpoints remain outside Git under ignored
  `models/`, `*.safetensors`, `*.gguf`, and `*.pt` rules.
- Small SW-R07 JSON/JSONL/log evidence may be tracked through the explicit
  `.gitignore` exceptions; no large binary artifact should be staged.
- Do not include historical SW-R01–SW-R05 reports, checkpoints, scripts, or
  unrelated files in the SW-R07 change.
- A completed training run is not a controlled improvement until matched
  baseline/adapted raw generations and independent scoring are verified.
- No third-party Qwen checkpoint is native Silverwing pretraining. No
  checkpoint is promoted by this package.
