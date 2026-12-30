# SW-R01.1 — Metric Reconciliation

**Date:** 2026-12-30  
**Method:** data-only inspection of `foundation/training/trainer.py`, `data.py`, tokenizer/data structure, and previously saved checkpoint evaluation evidence. SW-R01.1 executed no model forward pass and no training.

## What the trainer evaluates

`foundation.training.trainer.evaluate` calls `data_val.ordered_batch(n_sequences)` and computes cross-entropy over the selected sequences, ignoring the pad ID. For the local `trained-300` run, `eval_sequences=4`; for `smoke-full`, it is 2.

The data audit found:

- 57 validation documents;
- 6,162 tokens including document separators;
- 128-token blocks;
- 48 available validation blocks;
- first four sequences: shape `[4, 128]`, 512 targets;
- all blocks: shape `[48, 128]`, 6,144 targets;
- zero padding targets in either selection; every sequence has 128 targets.

Thus, for this data, batch-mean and token-mean aggregation are equivalent; padding does not explain a difference.

## Trained-300 saved values

| Measurement | Loss | Perplexity | Targets |
|---|---:|---:|---:|
| Trainer final eval / independent first-four sequences | `6.0304646492004395` | `415.90823592115487` | 512 |
| Independent full validation | `5.568440119425456` | `262.0250525017488` | 6,144 |

The trainer loss and the saved independent **first-four** loss match exactly. The full-validation loss covers all 48 blocks, not just the trainer's four sequences. If the remaining 44 blocks are assigned equal weight, their implied mean loss is:

```text
(48 * 5.568440119425456 - 4 * 6.0304646492004395) / 44
= 5.526437889445912
```

That implied value is an arithmetic reconciliation, not a separately measured metric. The difference is explained by evaluation subset size; checkpoint selection and padding-driven averaging are not supported as explanations.

For `smoke-full`, the trainer uses two sequences while the saved independent first-four measurement is a different subset. Its saved trainer loss `8.339340209960938` and independent first-four loss `8.421454429626465` must not be treated as the same measurement. The independent full-validation loss is `8.84145212173462` over all 48 blocks.

## Status and limitations

- **Resolved for the saved local trained-300 values:** the trainer/full-validation difference is a subset-size difference, with exact first-four agreement and no pad-target effect.
- **Unresolved provenance caveat:** the independent full-validation driver script was not saved. The exact saved numerical relationships support the explanation, but the script-level independent provenance cannot be certified.
- **Unresolved historical metrics:** historical pretraining, continuation, quickstart, comprehensive-SFT, SFT, alignment, and legacy metrics cannot be reproduced without their missing checkpoints and exact dataset/configuration bindings. Report values are not promoted to executed evidence.

Machine-readable audit: `experiments/eval/swr011-metric-reconciliation.json`; prior raw metrics: `experiments/eval/swr01-validation-metrics.json`.
