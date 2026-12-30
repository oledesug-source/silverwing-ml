# SW-R03 — Bounded Native Adaptation, Evidence, and Serving Contracts

**Date:** 2026-12-30

**Branch:** `arena/052e533b-silverwing-ml`

**Status:** experimental implementation and bounded CPU execution complete; native capability and production qualification are not claimed.

## Scope

SW-R03 adds explicit response-boundary supervision, safe context/batch behavior, replaceable native adapters, exact native-only benchmarking, a development/production model registry, an in-process inference service, and a reproducible compact CPU adaptation run. It also validates one existing large checkpoint strictly without loading both large checkpoints together.

## Implemented components

| Area | Implementation and boundary |
|---|---|
| SFT/reasoning data | `foundation/sft/dataset.py` and `foundation/reasoning/dataset.py` tokenize canonical prompt and response/suffix segments separately, then construct an exact supervision mask. This avoids applying a prefix length from one BPE tokenization to another. |
| Inference | `foundation/inference/generator.py` checks prompt plus generation budget against `block_size`. Unequal-length batches and prompts containing a real pad ID use the single-sequence path because the decoder has no attention-mask argument. |
| Adapters | `foundation/swr03/abstractions.py` strictly loads one checkpoint and exposes raw generated IDs, raw text, visible text, prompt IDs, metadata, and greedy token streaming. No tool registry is imported or called. |
| Benchmarking | `foundation/swr03/benchmark.py` provides native-only execution, exact rational/JSON/text scoring, label-aware classification parsing, per-item timing, raw evidence, and preserved failures. |
| Registry/service | `foundation/swr03/registry.py` keeps development and production namespaces separate and supports explicit promotion without declaring production readiness. `foundation/swr03/service.py` provides health, model switching, generation, streaming, errors, unload, and evaluation. |
| Training | `foundation/swr03/training.py` uses one complete example per block, response/EOS-only targets, explicit train/validation splits, strict initialization provenance, resumable shuffle/RNG state, telemetry, and best/final checkpoints. |
| Operations | Versioned scripts under `scripts/swr03_*.py` regenerate data, validate checkpoints, train, evaluate, and smoke-test the service. |

## Execution boundaries

- The adaptation run is a small synthetic engineering experiment on CPU. It is not evidence of general intelligence or mathematical capability.
- Registry registration is not promotion or qualification. The production registry remains empty and `production_ready` is `false` throughout the SW-R03 artifacts.
- The service is an in-process contract with an operational smoke test; no production HTTP deployment is claimed.
- Large `.pt` files remain derived, ignored artifacts. Small JSON/provenance evidence is tracked; historical checkpoints and failed-attempt artifacts are preserved.
- The earlier v1 benchmark reports are retained. V2 adds label-aware classification parsing and is the current capability evidence.

## Evidence map

- Machine-readable summary: `SW-R03-EVALUATION.json`
- Completion decision and limitations: `SW-R03-COMPLETION-GATE.json`
- Independent checks: `SW-R03-INDEPENDENT-VERIFICATION.json`
- Dataset/training/checkpoint/serving details: the corresponding SW-R03 Markdown documents
- Raw evidence: `experiments/eval/swr03-*.json` and `experiments/eval/swr03-*.log`
