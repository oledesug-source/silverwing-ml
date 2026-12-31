# SW-R09 Failure Analysis

Evidence: `experiments/sw-r09/SW-R09-FAILURE-EVIDENCE.json`, `experiments/sw-r09/SW-R09-NATIVE-REQUALIFICATION.json`, `experiments/sw-r09/SW-R09-TOKENIZER-COMPATIBILITY.json`.

## F1. Training data is far too small for the model (primary)
- Model: 102,255,360 parameters.
- Training tokens (legacy encoding + EOS): ≈ 340,014. That is **0.0033 tokens per parameter**.
- A 20 tokens/parameter planning heuristic implies a **6,015× shortfall**.
- The 512k-token historical run equals about 1.5 passes over the training corpus.
- One CPU epoch is estimated at 1.34 h (70.4 tok/s historical throughput). The shortfall-scale run is not achievable on this 2-vCPU, 3.9 GB host.

## F2. Historical intelligence results were near zero
- Every native checkpoint scored 0 on its own held-out set (SW-R04).
- SmolLM2 base + LoRA scored 18.4% general, 0/550 math, 0/18 tool. It is recorded as not capability-qualified.

## F3. Tokenizer vocabulary is under-used
- Legacy encoder: 8,964 of 16,384 IDs used (45.3% unused).
- Corrected encoder: 11,583 used (29.3% unused).
- The legacy encoder differs from the naive greedy reference on 224 of 300 strings. Historical checkpoints therefore stay on `legacy-boundary-v1` under the versioned-tokenizer policy, and their tokens are not silently re-encoded.

## F4. Evaluation defect found and fixed
- A lenient numeric scorer credited random-init noise (2/75). Fixed with a strict scorer (`sw09-scorer-v1`); the control now scores 0/75. Regression tests are in `tests/test_swr09_requalify.py`.

## F5. Provenance and integrity gaps
- Corpus root digest from bytes does not match the historical pin (`c1dd7238…` vs `c0498780…`). Per-record content matches.
- Preflight for `configs/training.yaml` fails on the dataset-hash pin. The pin is not edited.
- 30 weight files are absent locally.

## Root-cause ranking
1. Insufficient data relative to parameter count (F1), which explains F2.
2. Missing or unrecoverable weights blocking any measurement (F5).
3. Tokenizer under-utilisation (F3), a secondary contributor.
