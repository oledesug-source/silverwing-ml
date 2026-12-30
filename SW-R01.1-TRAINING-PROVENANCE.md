# SW-R01.1 — Training Provenance Reconstruction

**Date:** 2026-12-30  
**Evidence classes:** executed local SW-R01 runs; historical report/configuration claims; legacy source/data artifacts. No new training or SW-R02 run was performed for this assignment.

## Executed local runs (not historical recovery)

The only executed checkpoints available for this assessment are the bounded CPU runs from SW-R01:

| Run | Steps / tokens | Batch / block | Final train loss | Trainer final eval loss / perplexity | Independent full validation |
|---|---|---|---:|---:|---:|
| `smoke-full` (`20261230T155108Z`) | 20 / 2,560 | 1 / 128 | 9.3396835 | 8.3393402 / 4,185.3274 | final: loss 8.8414521, perplexity 6,915.0268 |
| `trained-300` (`20261230T155227Z`) | 300 / 38,400 | 1 / 128 | 5.6264172 | 6.0304646 / 415.9082 | final: loss 5.5684401, perplexity 262.0251 |

Both runs used commit `99469171cbf1f0e04dbd228dafccdb834e2fdf51`, model config digest `9a7dcc81…`, tokenizer `22398c05…`, and local corpus `ef67702c…`. The four checkpoint files and their reports remain preserved. These runs do not establish the provenance of any historical model.

## Historical current-v2 reports

The following are report claims read from local files and the reachable remote `main` tree. They are not reproduced SW-R01.1 executions. A report's `max_steps` is not proof that the run completed; several SFT/alignment reports do not record `steps_done`.

| Report / run | Claimed training and evaluation | Dataset / checkpoint provenance |
|---|---|---|
| `training_report.json` (`20260816T114210Z`) | 300 steps, block 512; final eval loss 5.1133175, perplexity 166.2209 | Historical corpus `c049878…`; remote corpus recovered but its manifest recomputes to `c1dd7238…`; best/final weights absent; named run commit inaccessible |
| `cont/training_report.json` (`20260816T142613Z`) | 1,000 steps, block 512; final eval loss 3.3376710, perplexity 28.1535 | Same corpus caveat; `init_from`, best, and final weights absent; named run commit inaccessible |
| `quickstart/training_report.json` (`20260819T133614Z`) | Reports 1,000 steps and `start_step=501`, block 512; final eval loss 3.6588056, perplexity 38.8150 | Quickstart corpus recovered but manifest mismatch; `resume_from`/`best.pt` and final weights absent. The report does not support treating this as a from-scratch run |
| `comprehensive-sft/sft_report.json` (`20260819T185931Z`) | `max_steps=500`; final eval loss 3.8037658, perplexity 44.8698; `steps_done` absent | `datasets/processed/silverwing-comprehensive-v1.jsonl` and initialization/output weights absent |
| `sft/sft_report.json` (`20260817T101956Z`) | `max_steps=200`; final eval loss 2.5051615, perplexity 12.2455; `steps_done` absent | `sft-v1.jsonl` recovered, but report hash `4a52bb9d…` differs from reachable raw blob `f1f61bcc…`; initialization/output weights absent |
| `sft-reasoning/sft_report.json` (`20260817T105305Z`) | `max_steps=200`; final eval loss 3.0919521, perplexity 22.0200; `steps_done` absent | Reasoning-SFT data recovered, but report hash `121ad30b…` differs from reachable raw blob `2e4673d5…`; initialization/output weights absent |
| `sft-combined/sft_report.json` (`20260817T190613Z`) | `max_steps=300`; final eval loss 2.7816696, perplexity 16.1460; `steps_done` absent | Combined data recovered, but report hash `f852c794…` differs from reachable raw blob `e2c5e025…`; Windows `cont2/best.pt` and output weights absent |
| `alignment/alignment_report.json` (`20260816T183121Z`) | `max_steps=10`; final eval loss 0.6901290; `steps_done` absent | DPO data recovered, but report hash `91064afe…` differs from reachable raw blob `1110b5a5…`; initialization/output weights absent |

Quickstart and comprehensive-SFT name accessible commit `984b70bba675fc6fa64f9e138a908f72f707a12e`. The other named run commits were not accessible in the inspected sources, although their report blobs are present in the later reachable tree. `experiments/README.md` additionally claims cont2, sft-v2, and benchmark results such as `179/200` parsed; the cont2 report/weights are absent and those claims were not reproduced. The archived quickstart report does not support a quickstart perplexity of 16.15; that value belongs to the sft-combined report.

## Legacy lifecycle conflicts

The phase5 source/data lineage is partly recoverable, but its model lifecycle is not:

- Lesson 73R records **five epochs / 35 steps**, with best validation loss `5.180940628051758`, while lesson 75R's separate experiment record declares **one epoch** and learning rate `0.0003`.
- Lesson 74R contains three different best-validation-loss fields: checkpoint `5.1872498989105225`, metrics/comparison `5.180940628051758`; they are not all equal.
- Lesson 75R's registry names checkpoint SHA-256 `2d7d760c7b864801708f1bc0818dd12abf0aec8bbb4dbad8377c17547600c3ed`, but no corresponding file was found. Its promotion log records equal baseline/candidate loss, `improved=false`, and `REJECT`, while the model registry marks `silverwing-v0.1.0` active.
- The earlier static audit found 154 checkpoint-like references in legacy reports/source. None supplies the missing neural weights.

These conflicts remain unresolved; they are not silently normalized. Detailed evidence is in `experiments/eval/swr01-legacy-report-consistency.json` and `experiments/eval/swr01-legacy-checkpoint-references.json`.

## Independent-evaluation caveat

The independent full-validation driver script was not saved. Exact saved first-four/full metric relationships support the local metric reconciliation in `SW-R01.1-METRIC-RECONCILIATION.md`, but **script-level independent provenance remains a caveat**. Historical report metrics additionally lack the weights and exact dataset bindings needed for reproduction.

**Conclusion:** the executed local runs are reconstructable; historical training remains a collection of report/source claims with explicit missing weights, hash mismatches, and lifecycle conflicts. No original model is claimed to have been recovered.
