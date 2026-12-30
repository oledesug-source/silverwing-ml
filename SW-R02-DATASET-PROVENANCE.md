# SW-R02 — Dataset Provenance and Correction

## Preserved inputs and separate release

| Artifact | Path | SHA-256 / result |
|---|---|---|
| Original raw tree | `experiments/raw-math/` | `b4d859377bac0cc4dbbf93ddfa884148a36a92ebd87131008f62331d18d707c0` |
| Original corpus tree | `experiments/corpus/` | `4b9ff3d58c67464f70419bb6957797bb55191c9e178725b6e6d683f4345eb9af` |
| Corrected raw tree | `experiments/swr02/math-corrected-raw/` | `60bf87ae768c369e6c33a674babc25da4340b2bb46c7a0135fd953d4c747c69b` |
| Corrected release dataset | `experiments/swr02/math-corrected-corpus/` | `39bddd05557f1ee1ae37751687e0126eb5a6bc18223486bf29783e2340cf9e7d` |
| Bounded training subset | `experiments/swr02/training-corpus/` | `f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6` |

The before/after hashes in `experiments/eval/swr02-data-quality.json` are identical for both original trees. The corrected release is not an overwrite of either original artifact.

## Audit and correction

The original raw audit covered 3,200 documents and 25,600 problems: 24,691 correct, 909 incorrect, and 0 unsupported. The defects were 86 rounded-percentage answers and 823 integration answers. The corrected audit covers the same 25,600 questions: 25,600 correct, 0 incorrect, and 0 unsupported.

Correction rules are exact rational percentage calculation and term-by-term exact integration with preservation of `C`. The comparison found 909 changed answers in 395 documents and **zero question-text changes**. No original answer key was silently edited.

The corrected release contains 3,200 records with train/validation/test counts 3,060/78/62 and manifest token counts 713,106/18,055/14,306. The bounded subset contains 256/32/16 records with manifest token counts 60,017/7,261/3,673. Training preflight counts include document separators and packed blocks, so its 60,273 training and 7,293 validation tokens are intentionally different from the manifest-only counts.

The tokenizer remains the existing 16,384-ID tokenizer with logical hash `22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e` (16,124 merges). It is bound explicitly in the subset, initial checkpoint, training report, and benchmark configuration.

## Contamination audit

`experiments/eval/swr02-benchmark-contamination.json` reports `ok: true`. Both original and corrected audits checked all 36 benchmark items with zero flagged items; the original corpus audit read 3,196 records and the corrected audit read 3,200 records. Short items use exact contiguous normalized-token sequence matching; longer items use full normalized n-gram denominators.

## Reproduction

```bash
.venv/bin/python scripts/swr02_prepare_data.py --force
.venv/bin/python scripts/swr02_make_training_subset.py --force
.venv/bin/python scripts/swr02_make_benchmarks.py
```

`--force` is restricted to the SW-R02-owned generated outputs. The preparation script verifies the original trees before and after generation and refuses unsupported or incorrect corrected output.
