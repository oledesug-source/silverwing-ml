# SW-R09 Foundation Decision

## Decision: **do not start training. Do not select a foundation yet.**

## Justification
1. **No checkpoint is qualified.** No model weights are present (Q0). All 27 native candidates are blocked. The external base models are also absent.
2. **No qualified capability.** The best historical result is SmolLM2 base + LoRA at 18.4% general and 0% math, and it is not capability-qualified.
3. **The data is far too small.** At 0.0033 tokens/parameter, a 102M model is not trainable to competence on this corpus (F1, 6,015× shortfall). Training it again at the same scale would repeat the historical failure.
4. **Training readiness is blocked.** The dataset-hash pin is not reproduced, and preflight fails.

## Options considered
| Option | Status | Gate |
|---|---|---|
| A. Continue the 102M architecture on the current corpus | Rejected | F1 shortfall |
| B. Recover and requalify the SmolLM2 base + LoRA | Blocked | weights unavailable (`huggingface.co` unreachable) |
| C. Acquire Qwen3.5-4B and requalify | Blocked | not acquired |
| D. Enlarge the corpus to ≥20 tokens/parameter, then retrain | Not started | needs a new data release and GPU hardware |

## Next gate
Recover the weights with SHA-256 verification (Q1), run native requalification (Q2–Q4), and only then choose between B, C, and D. Any new training run must produce a new recorded run; no pinned digest may be edited.
