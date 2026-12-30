# SW-R06 — Capability Evidence

## Status

**Production readiness is false. No checkpoint is promoted.** Infrastructure, adaptation, and capability results are reported separately; missing evidence is never a neural-capability pass.

Protocol `swr06-protocol-v1`; frozen scorer `swr05-independent-exact-v1`. The acquired model is an external pretrained foundation and the adapted checkpoint is a LoRA derivative, not native Silverwing pretraining.

## Executed set metrics

### `gguf-base`

| Set | Correct | Parsed | Failed items | Context failures | Valid calls | Executed calls |
|---|---:|---:|---:|---:|---:|---:|
| `math` | 0/550 | 0/550 | 0 | 0 | 0 | 0 |
| `general` | 13/125 | 55/125 | 0 | 0 | 0 | 0 |
| `unified-diagnostic` | 0/320 | 0/320 | 0 | 0 | 0 | 0 |
| `regression` | 2/46 | 24/46 | 0 | 0 | 0 | 0 |
| `tool` | 0/18 | 0/18 | 18 | 0 | 0 | 0 |

### `adapted`

| Set | Correct | Parsed | Failed items | Context failures | Valid calls | Executed calls |
|---|---:|---:|---:|---:|---:|---:|
| `math` | 0/550 | 32/550 | 0 | 0 | 0 | 0 |
| `general` | 23/125 | 87/125 | 0 | 0 | 0 | 0 |
| `unified-diagnostic` | 2/320 | 19/320 | 0 | 0 | 0 | 0 |
| `regression` | 3/46 | 24/46 | 0 | 0 | 0 | 0 |
| `tool` | 0/18 | 0/18 | 18 | 0 | 0 | 0 |

## Unchanged formal thresholds

### `gguf-base`

| Set / category | Required | Actual | Result |
|---|---:|---:|---|
| `math/arithmetic` | 0.95 | 0.0000 (0/100) | fail |
| `math/fractions` | 0.90 | 0.0000 (0/100) | fail |
| `math/algebra` | 0.85 | 0.0000 (0/100) | fail |
| `math/multi_step` | 0.80 | 0.0000 (0/100) | fail |
| `math/calculus` | 0.75 | 0.0000 (0/50) | fail |
| `math/linear_algebra` | 0.80 | 0.0000 (0/50) | fail |
| `math/probability_statistics` | 0.80 | 0.0000 (0/50) | fail |
| `general/instruction_following` | 0.90 | 0.1200 (3/25) | fail |
| `general/comprehension` | 0.85 | 0.0000 (0/25) | fail |
| `general/logical_reasoning` | 0.80 | 0.4000 (10/25) | fail |
| `general/scientific_qa` | 0.80 | 0.0000 (0/25) | fail |
| `general/programming` | 0.80 | 0.0000 (0/25) | fail |
| `tool/valid_structured_calls` | 0.90 | 0.0000 | fail |
| `tool/successful_task_completion` | 0.85 | 0.0000 | fail |

### `adapted`

| Set / category | Required | Actual | Result |
|---|---:|---:|---|
| `math/arithmetic` | 0.95 | 0.0000 (0/100) | fail |
| `math/fractions` | 0.90 | 0.0000 (0/100) | fail |
| `math/algebra` | 0.85 | 0.0000 (0/100) | fail |
| `math/multi_step` | 0.80 | 0.0000 (0/100) | fail |
| `math/calculus` | 0.75 | 0.0000 (0/50) | fail |
| `math/linear_algebra` | 0.80 | 0.0000 (0/50) | fail |
| `math/probability_statistics` | 0.80 | 0.0000 (0/50) | fail |
| `general/instruction_following` | 0.90 | 0.4000 (10/25) | fail |
| `general/comprehension` | 0.85 | 0.0000 (0/25) | fail |
| `general/logical_reasoning` | 0.80 | 0.4000 (10/25) | fail |
| `general/scientific_qa` | 0.80 | 0.0800 (2/25) | fail |
| `general/programming` | 0.80 | 0.0400 (1/25) | fail |
| `tool/valid_structured_calls` | 0.90 | 0.0000 | fail |
| `tool/successful_task_completion` | 0.85 | 0.0000 | fail |

## Qualifications and reproduction

- The unadapted baseline used direct GGUF; the adapted checkpoint used Transformers native GGUF with LoRA. Single-prompt parity does not establish broad tensor/logprob equivalence, so cross-runtime comparison is observational.
- Unified-diagnostic and regression sets are retained as diagnostics; they do not retroactively change formal thresholds.
- Exact-overlap auditing is preserved, but semantic contamination independence and production filesystem isolation remain unqualified.
- Raw generations, per-item scores, hashes, and tool audit logs are under `experiments/eval/`; machine-readable gates are `SW-R06-BASELINE-EVALUATION.json`, `SW-R06-TOOL-USE-RESULTS.json`, and `SW-R06-COMPLETION-GATE.json`.
- Reproduce with `PYTHONPATH=. .venv/bin/python scripts/swr06_evaluate.py --model gguf-base`, the adapted command in `configs/swr06_runtime.yaml`, then `scripts/swr06_make_reports.py` and `scripts/swr06_verify.py`.

**Native and tool capability results are determined by the thresholds above. Production promotion remains blocked.**
