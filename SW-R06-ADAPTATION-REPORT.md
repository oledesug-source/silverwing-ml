# SW-R06 — Silverwing-Specific Adaptation

Status: **completed_fixed_final_step**. This is a LoRA derivative of an external foundation, not native Silverwing pretraining.

- Base GGUF: `models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf`; SHA-256 `b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53`; unchanged: **True**.
- Adapter: `/home/user/silverwing-ml/experiments/checkpoints/swr06-smollm2-lora-run1/adapter.pt`; SHA-256 `df1ff49428b24bc74c15d715b132d5afa05e33f02edb43cf207efe076dff677f`; bytes 963522.
- Method: LoRA, rank 4, alpha 8.0, targets q_proj/v_proj in all 30 layers.
- Seed: 20261230; fixed final step: 32/32; learning rate 0.001; maximum sequence 384.
- Training data: `benchmarks/swr05/training.jsonl`; SHA-256 `b357d9876ab60b7434001b392e3f033042cb70b249e669c6d8342fae444ef020`; split **train only**. Qualification answers were not used for optimization or checkpoint selection.
- Selected training IDs: stage2-intermediate-linear_equations-0182, sft-v1-functions-0165, stage1-basic-arithmetic-0219, tool-v1-percent-0048, sft-v2-quadratic-01037, tool-v1-average-0062, stage2-intermediate-linear_equations-0000, sft-v1-linear_equations-0069, stage2-intermediate-functions-0187, sft-v1-functions-0041, stage3-advanced-differentiation-0010, stage2-intermediate-linear_equations-0075, sft-v2-arithmetic-00240, sft-v2-quadratic-00934, tool-v1-average-0003, sft-v1-functions-0176, sft-v2-probability-01713, reasoning-v1-number_theory-0064, sft-v1-integration-0080, sft-v2-algebra-00577, stage3-advanced-differentiation-0127, sft-v2-quadratic-01002, tool-v1-average-0030, stage2-intermediate-number_theory-0245, stage1-basic-geometry-0116, sft-v2-arithmetic-00241, sft-v2-algebra-00665, stage2-intermediate-linear_equations-0194, stage2-intermediate-functions-0053, sft-v1-linear_equations-0131, sft-v2-algebra-00558, stage2-intermediate-linear_equations-0094.
- Duration: 18.144 seconds on CPU with 2 threads; peak RSS reported in the training report.
- Validation mean loss: 2.860042 over 8 preserved validation records; validation was not used for checkpoint selection.

## Step evidence

| Step | Training ID | Loss | Input tokens | Supervised tokens | Seconds |
|---:|---|---:|---:|---:|---:|
| 1 | `stage2-intermediate-linear_equations-0182` | 1.778092 | 56 | 6 | 0.459 |
| 2 | `sft-v1-functions-0165` | 3.960639 | 67 | 5 | 0.526 |
| 3 | `stage1-basic-arithmetic-0219` | 3.099022 | 43 | 4 | 0.403 |
| 4 | `tool-v1-percent-0048` | 2.127822 | 119 | 77 | 0.576 |
| 5 | `sft-v2-quadratic-01037` | 1.207311 | 152 | 101 | 0.781 |
| 6 | `tool-v1-average-0062` | 2.312542 | 124 | 70 | 0.571 |
| 7 | `stage2-intermediate-linear_equations-0000` | 1.187365 | 57 | 6 | 0.396 |
| 8 | `sft-v1-linear_equations-0069` | 1.165214 | 56 | 6 | 0.450 |
| 9 | `stage2-intermediate-functions-0187` | 3.840389 | 54 | 4 | 0.413 |
| 10 | `sft-v1-functions-0041` | 3.271880 | 68 | 6 | 0.502 |
| 11 | `stage3-advanced-differentiation-0010` | 0.946918 | 67 | 15 | 0.423 |
| 12 | `stage2-intermediate-linear_equations-0075` | 0.636883 | 55 | 6 | 0.422 |
| 13 | `sft-v2-arithmetic-00240` | 1.293929 | 87 | 39 | 0.534 |
| 14 | `sft-v2-quadratic-00934` | 1.218009 | 153 | 102 | 0.778 |
| 15 | `tool-v1-average-0003` | 2.217315 | 121 | 70 | 0.564 |
| 16 | `sft-v1-functions-0176` | 2.710827 | 54 | 5 | 0.409 |
| 17 | `sft-v2-probability-01713` | 1.456474 | 147 | 97 | 0.725 |
| 18 | `reasoning-v1-number_theory-0064` | 1.621827 | 64 | 26 | 0.346 |
| 19 | `sft-v1-integration-0080` | 3.286093 | 58 | 7 | 0.407 |
| 20 | `sft-v2-algebra-00577` | 1.076031 | 136 | 86 | 0.639 |
| 21 | `stage3-advanced-differentiation-0127` | 0.717787 | 75 | 19 | 0.407 |
| 22 | `sft-v2-quadratic-01002` | 0.971110 | 160 | 107 | 0.775 |
| 23 | `tool-v1-average-0030` | 1.961072 | 126 | 71 | 0.596 |
| 24 | `stage2-intermediate-number_theory-0245` | 2.690380 | 47 | 6 | 0.477 |
| 25 | `stage1-basic-geometry-0116` | 1.743811 | 61 | 13 | 0.358 |
| 26 | `sft-v2-arithmetic-00241` | 1.551683 | 106 | 58 | 0.537 |
| 27 | `sft-v2-algebra-00665` | 0.858999 | 145 | 93 | 0.721 |
| 28 | `stage2-intermediate-linear_equations-0194` | 0.781536 | 56 | 6 | 0.439 |
| 29 | `stage2-intermediate-functions-0053` | 1.691582 | 55 | 5 | 0.462 |
| 30 | `sft-v1-linear_equations-0131` | 0.676192 | 56 | 6 | 0.387 |
| 31 | `sft-v2-algebra-00558` | 0.788162 | 144 | 93 | 0.675 |
| 32 | `stage2-intermediate-linear_equations-0094` | 1.186514 | 57 | 6 | 0.336 |

## Checkpoint integrity and limitations

Independent artifact/reload checks: **9/9** passed. See `SW-R06-CHECKPOINT-INTEGRITY.json` for reload generations and lineage.
The checkpoint is an adapter plus the immutable hashed base GGUF; it is not a standalone full-weight native checkpoint. Training completion and reload integrity do not imply capability or production readiness.
