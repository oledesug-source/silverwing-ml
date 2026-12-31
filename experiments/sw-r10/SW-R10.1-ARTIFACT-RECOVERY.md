# SW-R10.1 Artifact Recovery

Machine-readable records: `SW-R10.1-CORPUS-VERIFICATION.json` (Task 2), `SW-R10.1-MISSING-ASSETS.json` (Task 5),
`SW-R10.1-DELIVERABLE-AUDIT.json` (Task 1). Rule applied throughout: an asset counts as recovered only when its SHA-256 equals
the value recorded when the historical run used it. Nothing was substituted, and no historical file was overwritten.

## Task 1 — deliverable audit
All nine SW-R10 deliverables are present. Their JSON parses. Cross-file checks pass: the corpus root in the release record matches
the independent verification, the checkpoint summary matches a recount of its entries, the registry claims no production-qualified
entries, and every evidence path cited in the completion gate exists. One stale reference to a readiness file that does not exist
was found in an earlier draft; no current file contains it. Verdict: PASS (`SW-R10.1-DELIVERABLE-AUDIT.json`).

## Task 2 — corpus provenance (summary; full record in `SW-R10.1-CORPUS-VERIFICATION.json`)
| Item | Value |
|---|---|
| Historical pin (preserved, not replaced) | `c0498780…` = historical-CRLF rendering. Recomputed from bytes: **c049878033198f71…** (match) |
| Separate verified release | as-stored LF rendering, root **c1dd72383c875bac…** (recomputed, match) |
| Source commit of the bytes | `890857c` (origin/main). The as-stored shards are byte-identical to the blobs at that commit (train, validation, test: all match) |
| Generation code | `scripts/sw10_corpus_release.py` at commit `3cb2315`. Hashing: `foundation/corpus/hashing.py` |
| Split (records) | train 3,064; validation 57; test 75; total 3,196 |
| Shard SHA-256 (LF) | train `66b52b85…`, validation `696bbc74…`, test `1827ab48…` |
| Shard SHA-256 (CRLF) | train `ef50906d…`, validation `d03fb206…`, test `77044444…` |
| Record hash chain | identical across renderings (`0a2b455a…`, `1de5ef27…`, `1fc1f017…`): the records are the same, only terminators differ |
| Tokenizer identity | `experiments/tokenizer` (legacy-boundary-v1); corrected-v2 from the same merges |
| Token counts (one `<|endoftext|>` per record, release policy) | legacy-boundary-v1: train 340,014 / validation 6,162 / test 8,685 (total 354,861). corrected-v2: train 121,105 / validation 2,482 / test 3,135 (total 126,722) |
| Token streams identical across renderings | yes, all splits, both encoders |
| Cross-check | legacy train count 340,014 equals `train_tokens_in_corpus` in the recorded `cont` training report |

**Inference, not observed:** the CRLF difference is most likely from the historical machine (Windows paths appear in the run records).
The verification therefore labels this as an inference. **Limitation:** `experiments/raw-math` is absent, so the generation step
cannot be re-run from raw input. The corpus is provenance-verified as bytes, not as regenerated data. Licence review is still pending.

## Task 5 — missing assets
Search covered: the workspace; `/tmp` (sw09, sw10, fresh, clone, pkgtest); `/home`, `/mnt`, `/data`, `/srv`, `/opt`; every git ref
(all local, origin and arena branches) for blobs and paths.

| Asset | Result |
|---|---|
| `sft-v1.jsonl` | **Not recovered.** Git blob `ebac7c8` (commit 12f646e, on origin/main) and two `/tmp` copies all have SHA-256 `f1f61bcc…`. The recorded training-time value is `4a52bb9d…` (SFT dataset hash = SHA-256 of the file bytes, per `foundation/sft/dataset.py`). The copies are not the training-time bytes. |
| `cont2/best.pt` | **Missing.** No `.pt` blob exists in any git ref. No report. `configs/training_cont2.yaml` is present (init `cont/best.pt`, 2,000 steps, expected corpus hash `c0498780…`). `experiments/README.md` records eval ppl 15.7 only. |
| `cont2/training_report.json` | **Missing.** |
| `sft-v1-combined.jsonl`, `reasoning-v1-sft.jsonl`, `dpo-v1.jsonl` | Present, but **hashes do not match** the recorded values (`f852c794…`, `121ad30b…`, `91064afe…`). These files were regenerated after the runs, so presence does not establish identity. |
| Historical checkpoints (30 references) | 0 recovered (see `SW-R10-CHECKPOINT-RECOVERY.json`). |
| Recorded git commits of the historical runs | Absent from this repository. |

Consequence: S1 (sft-v1) cannot be reproduced to its recorded hash, and S2 (sft-combined) cannot be reproduced at all, because
its initial checkpoint `cont2` is missing. Any "replacement" would be a new run with a new identity.

## What was not done
- No historical artifact was overwritten. Tracked files are unchanged (`git diff --name-only HEAD` is empty).
- No substitute was registered as a historical asset.
