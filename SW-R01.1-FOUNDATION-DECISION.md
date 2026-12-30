# SW-R01.1 — Evidence-Based Foundation Decision

**Date:** 2026-12-30  
**Decision scope:** select the strongest available foundation without training another model. This is not a production-readiness or historical-recovery decision.

## Decision

Use the **current Decoder-v2 architecture/configuration and current corpus/tokenizer bindings** as the reproducible foundation. For the strongest available experimental checkpoint, use **`experiments/checkpoints/trained-300/final.pt` for offline evaluation only**.

This is a bounded local baseline, not a recovered historical model. It is not qualified for deployment, claimed capabilities, or production use. No new training, SW-R02 run, architecture replacement, tokenizer conversion, or checkpoint substitution is authorized or performed.

## Why this choice is evidence-based

| Candidate | Evidence | Decision |
|---|---|---|
| `trained-300/final.pt` | 102,255,360 unique parameters; restricted load and strict state-dict load passed; finite tensors/logits; full validation loss `5.5684401194`, perplexity `262.0251`; saved arithmetic probes parsed 0/10 and category probes 0/20 | **Strongest available experimental baseline**, because it has the best saved full-validation evidence among the evaluated final checkpoints; quality remains inadequate for capability claims |
| `trained-300/best.pt` | Same run and architecture; restricted/strict/finite checks passed; saved controlled generation exists, but no separate full-validation metric was saved in the SW-R01 baseline | Retain as a preserved alternative; no evidence justifies calling it better than `final.pt` |
| `smoke-full/final.pt` | Full validation loss `8.8414521`, perplexity `6,915.0268`; arithmetic/category probes 0 parsed/correct | Weaker bounded baseline; retain for comparison |
| `smoke-full/best.pt` | Structural/forward checks passed; no separate full-validation baseline metric saved | Retain; not preferred |
| Historical 117,951,744-parameter variant | Parameter formula can be reproduced, but no exact configuration or weights were found | **Reject as a recovery foundation** |
| Legacy Decoder-v1 / phase5 chain | Source, 300-ID tokenizer, data, and reports exist; neural weights are missing and lifecycle fields conflict | **Reject as a recovered model foundation** |
| Historical current-v2 reports / remote datasets | Reports and data were recovered, but weights are absent and several dataset hashes/manifests do not reconcile | **Reject as evidence of a recovered trained model** |
| Phase2 Joblib risk models | One distinct non-neural RandomForest blob at three paths | Not a language-model foundation |
| Remote `model_small.yaml` | Architecture-only small-v1 configuration; no checkpoint/run found | Not a trained foundation |

The `trained-300/final.pt` checkpoint hash is `f4817b9c9bea839ebc5b42e76b699f50b7891506a5d70c217f3c6a47124ab950`. Its dataset binding is local corpus `ef67702cf3157dba482d1d4777719c57c1a50deea36db88bfba31a72a3310aca`, and its tokenizer binding is `22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e`.

## Qualifications and required follow-up

1. The current corpus has 86 rounded-percentage answer discrepancies; they were documented, not silently corrected. Any correction requires a new dataset version, complete provenance, tokenizer regeneration as applicable, and separately authorized evaluation/training.
2. The current tokenizer is compatible with the local experimental checkpoints; legacy 74-ID and 300-ID tokenizers are not interchangeable.
3. Historical neural checkpoints, exact 117M configuration/weights, Decoder-v1 weights, cont2 report/weights, and the comprehensive processed dataset remain missing.
4. The independent full-validation driver script was not saved; the local metric explanation is numerically supported but script-level provenance remains a caveat.
5. Any future use of a historical checkpoint requires the original artifact, exact configuration/dataset/tokenizer bindings, restricted loading, strict state-dict compatibility, and fresh evaluation. Any future training requires separate authorization.

**Bottom line:** the strongest defensible foundation is the preserved local 102M `trained-300/final.pt` baseline with its current data/tokenizer bindings, while historical recovery and capability qualification remain blocked.
