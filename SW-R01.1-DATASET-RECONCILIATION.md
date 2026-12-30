# SW-R01.1 — Dataset Reconciliation

**Date:** 2026-12-30  
**Method:** non-destructive Git blob recovery, SHA-256 hashing, JSONL syntax/count audits, and corpus root-digest recomputation. No dataset was silently corrected, renamed, overwritten, or used for training.

## Recovery and hash conventions

The complete per-asset recovery record is `experiments/eval/swr011-recovery/manifest.json`: 391 distinct blobs, including datasets, metadata, tokenizer files, configurations/reports, and one non-neural Joblib blob. Each record includes the original location/commit, raw-byte SHA-256, recovered path, structural check, and compatibility limitation. Detailed dataset/version evidence is in `experiments/eval/swr011-dataset-reconciliation.json`.

A raw file SHA-256 is **not** the same as the corpus `dataset_hash`. The corpus implementation hashes each shard's SHA-256 hexadecimal string plus a NUL, then hashes the sorted named split digests. Git blob IDs are separately recorded and are not SHA-256 file digests.

## Local and remote corpus reconciliation

| Corpus | Recorded root digest | Recomputed root digest | Counts | Result |
|---|---|---|---|---|
| Active local `experiments/corpus` | `ef67702cf3157dba482d1d4777719c57c1a50deea36db88bfba31a72a3310aca` | `ef67702cf3157dba482d1d4777719c57c1a50deea36db88bfba31a72a3310aca` | train 3,064; validation 57; test 75 | **Verified** |
| Recovered remote `main` `experiments/corpus` | `c049878033198f7197376e8de93ef94e41a3563e0a53ba4afe8db88efc936445` | `c1dd72383c875bacb468a739dfe8ed3688b85c0d325b26bed7aaca3b26574ae3` | train 3,064; validation 57; test 75 | **Mismatch; unresolved** |
| Recovered remote `main` `experiments/corpus-quickstart` | `8eec3e37fc454bf3c0880614a724afa7fae3869d97aef529f07ba0be60d4b796` | `95abd37fdb2382d3804e8e12939450cfb222f05e81aca83735810f9c0e167a90` | train 23,474; validation 237; test 236 | **Mismatch; unresolved** |

The local and remote main corpus records have the same counts, document order, content hashes, and manifest token totals. They are equal after removing `provenance.collection_timestamp`, but their raw shard bytes and manifests differ. Timestamp substitution therefore does not explain or resolve the remote manifest failure. The local raw corpus contains 3,200 documents and 3,196 release records after four deduplication removals. Its raw content digest is `807152a1d2e742b858a0be7f43784cbd4d0de5cbd8ecf8c4ccdc8c5a8e851c8c`; the historical README digest `4be39c9a68225a53a690ec35c24f8dfe2f12047f3aff34df9021da9cbefbee22` and remote raw-generation provenance remain unresolved.

Local shard SHA-256 values are:

- `train.0.jsonl`: `6b2c1cb62197195fd62c4d6247efaa3bd3f8570760d8163995801eac3d4271e6`
- `validation.0.jsonl`: `001bd73457c232616398aeeeacedb450e7c9c20a1bee23f20e50f0a1ef607298`
- `test.0.jsonl`: `ba9d9b7e4146808788256cd872f9c1d97375050d948c937114ada5f77b391470`

The corresponding recovered remote-main shard hashes are `66b52b85…`, `696bbc74…`, and `1827ab48…`; full values and all quickstart shard hashes are in the manifest audit.

## Recovered datasets absent from the active checkout

These files were recovered from reachable remote history without changing their original paths in the manifest. Recovery does **not** prove that a historical training run consumed them.

| Original path | Records | SHA-256 |
|---|---:|---|
| `benchmarks/unified/unified-v2.jsonl` | 320 | `be6d8b9fe68d43e574df69f7797c1f90cc0229834a0717345471a8689ee865da` |
| `datasets/raw/sample_small.jsonl` | 40 | `8629d9ba06da66ccfc7ac348995d86aafbb5d842b65aef6c9e415b7d3a16ad09` |
| `experiments/sft/sft-v1.jsonl` | 2,000 | `f1f61bcc5b11e07e009542339e2b75cdc79a09f5f6d8ff420db3b7eca2c92c69` |
| `experiments/sft/sft-v2-all.jsonl` | 5,000 | `73843cc4e0b21d919ee31c2160bddb7b3b6f69c764278cb1e772c3bf966bb87e` |
| `experiments/sft/sft-v2-cot.jsonl` | 2,000 | `67c1a8f9f7ec481c0c18875fb0a1037bee2b6e5af0e81aa7963d0c08f8164c49` |
| `experiments/sft/sft-v3-all.jsonl` | 8,780 | `cab6b4a8aa1ce0d38fb246b2d7489a6bedee8e9b88a40968e7bbdfab431b224e` |
| `experiments/sft/coding-v1.jsonl` | 183 | `76737af1c701e1cba91f04fc459908f885aed5ed5beed35a74a5aae4c52cf0e7` |
| `experiments/sft/tool-traces-v1.jsonl` | 630 | `458b7684badbeddc831fbf899b5394454642710f3d1b9d8ea911a07aa42bda00` |
| `experiments/alignment/dpo-v2-all.jsonl` | 1,407 | `30abcd70a1483cebabe2c4d3309a1035ceb82317656afcba52be38e219f9c9a3` |

The quickstart shards recovered from remote history contain 10,000 + 10,000 + 3,474 training records, 237 validation records, and 236 test records. Their full hashes are in `experiments/eval/swr011-remote-corpus-manifest-audit.json` and the recovery manifest.

Existing local files that matched the reachable remote blob byte-for-byte include `sft-v1-combined.jsonl` (3,000 records, `e2c5e025…`), `reasoning-v1.jsonl` (1,000, `85a91c8e…`), `reasoning-v1-sft.jsonl` (1,000, `2e4673d5…`), `dpo-v1.jsonl` (500, `1110b5a5…`), and the three curriculum stage files. Matching bytes do not resolve the historical report hash mismatches below.

## Historical report hash discrepancies

| Historical report binding | Recorded report hash | Reachable raw blob or recomputed root | Status |
|---|---|---|---|
| `sft/sft_report.json` → `sft-v1.jsonl` | `4a52bb9ded4d28b390a1d90bb62b244934a4bfb9ac5e0ed29ab2c10e001c12ed` | `f1f61bcc5b11e07e009542339e2b75cdc79a09f5f6d8ff420db3b7eca2c92c69` | **Unresolved mismatch** |
| `sft-reasoning/sft_report.json` → `reasoning-v1-sft.jsonl` | `121ad30b640031273b54db89a94cd8e101d035d251b0aafb67268b9bd50ba1a2` | `2e4673d5ea56de8a40f64950da383631b323a900c5cfb7290091c743e2569444` | **Unresolved mismatch** |
| `sft-combined/sft_report.json` → `sft-v1-combined.jsonl` | `f852c79442dc73ec6725eb9a4485a419f73897afc23cfec8569c2792369297d9` | `e2c5e02599b6ce63e7cbd92e316f0355a87484b8154f1f01b0cd413870865448` | **Unresolved mismatch** |
| `alignment/alignment_report.json` → `dpo-v1.jsonl` | `91064afe313736ce94895fb383f96d281aca6959c21401b602e352b13456c770` | `1110b5a54f55bafed526b0447d6d2db5b41b42de3f21e726c83acfe9164010c3` | **Unresolved mismatch** |
| Pretrain/continuation reports → `experiments/corpus` | `c049878…` | computed `c1dd7238…` | **Manifest integrity failure** |
| Quickstart report → `experiments/corpus-quickstart` | `8eec3e37…` | computed `95abd37f…` | **Manifest integrity failure** |
| Comprehensive-SFT report → `silverwing-comprehensive-v1.jsonl` | `d969cce8…` | dataset absent | **Missing dataset and unresolved binding** |

The report-named run commits for pretraining, continuation, SFT, reasoning-SFT, combined-SFT, and alignment were not accessible through the inspected Git history/API. Their report blobs are nevertheless present in the reachable `main` tree. Quickstart and comprehensive-SFT name accessible commit `984b70bb…`; their referenced weights are still absent.

## Data-quality and format findings

- The independent arithmetic audit examined 3,200 raw documents / 25,600 Q-A pairs. It found **86 exact-value mismatches among 904 percentage questions**, all nonintegral percentages recorded as rounded whole numbers. Simple arithmetic had 0 mismatches among 964 questions and fractions 0 among 932. Example: `19% of 50` is recorded as `10`, while the exact value is `19/2` (9.5). This is a training-data quality defect, not a model generation result. No correction was made.
- `legacy/phase5/lesson91R/silverwing_ml_foundation_test.jsonl` is a pretty-printed JSON object stored with a `.jsonl` suffix. Its 13 physical lines are not independent JSONL records, although the whole file parses as JSON. It is classified as an extension/content mismatch and was not repaired.
- Manifest token totals are chunking estimates, not actual tokenizer-stream counts. The separate metric audit uses the actual 6,162 validation tokens / 48 blocks / 6,144 scored targets.
- Contamination samples are not a safety proof. No historical dataset was promoted to a validated training release merely because it was recovered.

**Conclusion:** useful historical data and tokenizer assets are now preserved and hash-audited, but corpus integrity, raw-generation provenance, and several report-to-dataset bindings remain explicitly unresolved.
