# SW-R01.1 — Tokenizer Reconciliation

**Date:** 2026-12-30  
**Scope:** data-only inspection and SHA-256 verification; no tokenizer training, conversion, replacement, or model training.

## Tokenizer generations are not interchangeable

| Generation / original location | Raw file SHA-256 | Vocabulary / merges / special tokens | Logical digest and compatibility |
|---|---|---|---|
| Current `experiments/tokenizer/` (`tokenizer-v1`) | See file table below | 16,384 IDs; 16,124 merges; four special tokens | Logical digest `22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e`; compatible with the four local experimental checkpoints by metadata and strict loading evidence |
| `legacy/phase5/lesson65R/silverwing_vocabulary.json` | `ee933c4c46d7645fa6c621c05ec4aba8916bf2ffc1c5d0020b7126f8cdb5a673` | 74 IDs; IDs 0–73; five special tokens `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`, `<MASK>` | Legacy basic format; incompatible with current v2 and with the 300-ID Decoder-v1 format |
| `legacy/phase5/lesson66R/silverwing_subword_vocabulary.json` | `ce6836daeeae73373c7dc8f1b8f124734d79c8a607ee8f707c476140b0356389` | 300 IDs; IDs 0–299; five special tokens | Legacy BPE vocabulary for the phase5 Decoder-v1 lineage; incompatible with current v2 |
| `legacy/phase5/lesson66R/silverwing_bpe_merges.json` | `258dcc5b859140795216add8e373ee45778fbeb8476b994442b723f9cc89abbc` | 254 merge records; ranks 0–253 sequential | Recovered legacy merge source; no legacy neural checkpoint was available for compatibility testing |

The current tokenizer was loaded from its JSON files with `TokenizerV2.load`. The loaded vocabulary exactly matches saved `vocab.json`, contains 16,124 merges, and recomputes the recorded logical digest `22398c…`. The saved `tokenizer_hash` file contains the same digest. This is a logical tokenizer digest, distinct from the raw SHA-256 of any individual file.

## Current release file hashes

| File | Bytes | SHA-256 | Remote `main` comparison |
|---|---:|---|---|
| `experiments/tokenizer/config.json` | 200 | `86b75833bdd65abf42271300c3d63eb61ce05875b68c586e2b6ff0879d43ca19` | Byte-identical |
| `experiments/tokenizer/merges.json` | 822,119 | `8dc32aec5a1c2b138a9e7596f60ec52a5a5b577bcc15378b4bd7a1bdf0f55dae` | Byte-identical |
| `experiments/tokenizer/vocab.json` | 830,553 | `9c1f68acdec771eb04d75f1de714b1f696c50fb638352cf85a4fba128918795a` | Byte-identical |
| `experiments/tokenizer/tokenizer_hash` | 64 | `164f8248da27a24498ed8576183af24fcbc1d37d368cb87a3401f7d72924f3cf` | Byte-identical |
| `experiments/tokenizer/tokenizer_training_report.json` (local) | 659 | `d5d2f95df6494d875fa70467db62eaedb4f4a245085e61589838cd64f7f0d14e` | Different report metadata; release files above still match |
| `experiments/tokenizer/tokenizer_training_report.json` (remote `main`) | 660 | `6ef6eb2b77a5a0624c52be75d47b9eb4f2e7fb53f5c9ec2655bf65bea89d816b` | Recovered separately; not substituted for the local report |

The local training report binds tokenizer `22398c…` to local corpus `ef67702c…` and commit `99469171…`. The recovered remote report binds the same tokenizer digest to historical corpus `c049878…` and commit `dbccb1f2…`. The remote corpus binding has the unresolved manifest failure documented in `SW-R01.1-DATASET-RECONCILIATION.md`. The tokenizer bytes are therefore verified independently of the unresolved corpus provenance.

## Recovery records and limitations

All three legacy tokenizer assets, the current config/merges/vocab/hash files, and the recovered remote training-report blob are represented in the separate recovery manifest with original paths, commits, raw hashes, structural checks, and compatibility fields. The distinct local training report remains preserved in place and is hashed in the table above. The current tokenizer was not replaced, and the legacy tokenizers were not converted. The legacy 300-ID tokenizer matches the source-derived Decoder-v1 vocabulary size, but Decoder-v1 weights are missing, so no claim of checkpoint compatibility or recovery is made.

Detailed machine-readable results: `experiments/eval/swr011-tokenizer-audit.json`.

**Conclusion:** the current tokenizer is verified and compatible with the preserved local experimental checkpoints. Legacy tokenizer generations are preserved but remain distinct and incompatible; no tokenizer-based recovery of a historical model is possible without its weights.
