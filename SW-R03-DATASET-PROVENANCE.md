# SW-R03 — Dataset Provenance

## Release

The SW-R03 release is newly generated synthetic fixture data, not recovered historical training data and not a claim of semantic independence from every possible corpus.

| Field | Value |
|---|---|
| Version | `swr03-synthetic-v1` |
| Generator | `scripts/swr03_make_data.py` |
| Seed | `42` |
| Prompt template | `Question: {prompt}\nAnswer: ` |
| Training file | `benchmarks/swr03/training.jsonl` |
| Training SHA-256 | `9a0391bd1a8518eda86b55638211f558a557b94896cfd12868102f335ffc2125` |
| Held-out file | `benchmarks/swr03/heldout.jsonl` |
| Held-out SHA-256 (current v2 scorer input) | `a84d1f15d16f77458312f7443a7d90f66dde9ae7beeab5931fa468acdcca65eb` |
| Manifest | `benchmarks/swr03/manifest.json` |

## Counts and tracks

| Split | Total | Arithmetic | Classification | Exact text | JSON |
|---|---:|---:|---:|---:|---:|
| Train | 25 | 16 | 4 | 3 | 2 |
| Validation | 10 | 6 | 2 | 1 | 1 |
| Held-out | 12 | 8 | 2 | 1 | 1 |

IDs are namespaced by split and track. Training records contain explicit `train`/`validation` splits; held-out records are separate test items. The current held-out file includes `labels: ["positive", "negative"]` for classification so punctuation cannot be counted as a parsed class label.

## Disjointness and contamination checks

- Normalized prompt duplicates across all splits: **0**.
- Train/validation, train/held-out, and validation/held-out prompt overlap: **0** each.
- Exact normalized prompt overlap with existing SW-R02 benchmark files: **0**.
- Repository n-gram audit (`n=8`, threshold `0.6`) flagged **0/12** held-out items against each available corpus:
  - `experiments/swr02/training-corpus` (304 records)
  - `experiments/corpus` (3,196 records)
  - `experiments/swr02/math-corrected-corpus` (3,200 records)

These are exact/short-sequence and normalized-n-gram checks, not a proof of semantic independence. The original and corrected corpus trees were not modified.

## Supervision boundary

The SFT and reasoning tokenizers now encode the canonical prompt and response/suffix separately. Only response tokens (and the SFT terminator) are supervised; prompt, format markers, and padding are ignored. `experiments/eval/swr03-masking-validation.json` records before/after token IDs and masks, including real SFT boundary changes and round-trip checks.

The earlier held-out file hash `2a74a65784abf23ac48a71416dd31697d8f2a21ccdda42892bb7fb51211003f5` belongs to the preserved v1 reports. The current hash above adds explicit classification labels; the training hash did not change.
