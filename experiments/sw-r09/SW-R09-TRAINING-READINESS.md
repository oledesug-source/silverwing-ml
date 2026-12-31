# SW-R09 Training Readiness

**Status: NOT READY.**

| Check | Result | Evidence |
|---|---|---|
| Repository clean | Pending the commit in this turn | `git status` |
| Corpus present | Yes (restored from `origin/main`) | `experiments/sw-r09/CORPUS-RELEASE-RECOVERED-v1.json` |
| Corpus content | 3,196 records, 0 mismatches | same |
| Corpus root digest matches pin | **No** (`c1dd7238…` vs `c0498780…`) | same |
| Preflight (`configs/training.yaml`) | **Fails** on dataset-hash pin (rc 1) | `scripts/preflight_train.py` |
| Data scale for 102M model | **Insufficient** (0.0033 tok/param) | `SW-R09-FAILURE-EVIDENCE.json` |
| Hardware | 2 vCPU, 3.9 GB RAM, no CUDA | environment |
| Tokenizer policy | `legacy-boundary-v1` for historical; corrected-v2 separate | `SW-R09-TOKENIZER-COMPATIBILITY.json` |
| Inference correctness (random weights) | Passed | `SW-R09-INFERENCE-CORRECTNESS.json` |
| Native requalification of a base | Blocked | `SW-R09-NATIVE-REQUALIFICATION.json` |

## Blocking items
1. Dataset-hash pin not reproduced. Decision needed: keep the pin and treat the corpus as unverified, or record a new corpus release. The manifest must not be edited to pass.
2. Corpus too small for the target model (F1).
3. Hardware: CPU only.

Do not start training until the foundation decision is justified.
