# SW-R01.1 — Accessible Repository Recovery

**Date:** 2026-12-30  
**Checkout:** `arena/052e533b-silverwing-ml` at base `99469171cbf1f0e04dbd228dafccdb834e2fdf51`  
**Scope:** read-only investigation of the four named public repositories; no training, SW-R02, paid infrastructure, or source-code execution.

## Result

The accessible-source investigation is complete. It recovered historical datasets, tokenizer files, configurations/reports, and one distinct non-neural Joblib blob into a separate content-addressed package. **No historical neural checkpoint was recovered.** The four local experimental `.pt` files are preserved SW-R01 experimental artifacts, not recovered historical models.

The recovery package is `experiments/eval/swr011-recovery/` (ignored by the existing `experiments/eval/` rule). Its `manifest.json` contains 391 distinct blobs totaling **62,734,286 bytes**, with original repository paths, commits, Git blob IDs, SHA-256 hashes, structural checks, and compatibility limitations. The package contains data and metadata as well as reports/configurations; these categories must not be conflated.

## Accessible inventory

| Repository | Accessible refs and history inspected | Tags / releases / PRs | Recovery finding |
|---|---|---|---|
| `oledesug-source/silverwing-ml` | `fresh-main` at `99469171cbf1f0e04dbd228dafccdb834e2fdf51`; `main` at `890857c2890804c397dbad822af73eef728d7a91`; 52 unique reachable commits and 1,001 unique paths across the combined mirror graph | 0 / 0 / 0 | Historical reports, datasets, tokenizer files, configurations, and three Joblib paths; no neural checkpoint files |
| `oledesug-source/Silverwing` | `main` and `feature/provider-registry`, both at `48470fb64b5c140a66fe51b8a38712fd447f3830`; 13 commits and 50 unique paths | 0 / 0 / 0 | Platform scaffold only; no dataset or model artifacts found |
| `oledesug-source/jarvis` | Public repository; empty mirror and no refs | 0 / 0 / 0 | No accessible artifacts |
| `oledesug-source/jarvis-temp` | Public repository; empty mirror and no refs | 0 / 0 / 0 | No accessible artifacts |

The API branch-commit counts were recorded separately from the combined mirror count. In particular, `fresh-main` points to the root commit that is also an ancestor of the 52-commit `main` graph; it is not an additional unique commit.

## Method and coverage

- Created read-only mirror clones in `/tmp/swr011-mirror-*.git` and scanned every reachable commit with `rev-list`, `ls-tree`, and content searches.
- Rechecked the earlier read-only archive `/tmp/silverwing-main-inspect/root/silverwing-ml-main` (993 files) and history `/tmp/silverwing-history.git` (52 commits). The archive contains only the three known Joblib artifact paths and no neural checkpoint/archive files or LFS candidates. Its three differences from remote `main` are the export-ignored `.gitattributes`, `.gitignore`, and `.github/workflows/ci.yml`; no downloaded code was executed. See `experiments/eval/swr011-archive-audit.json`.
- Queried GitHub for branches, tags, releases, and pull requests. No pull requests, tags, or releases were returned for any of the four repositories.
- Searched reachable trees for `.pt`, `.pth`, `.safetensors`, `.ckpt`, `.onnx`, `.h5`, `.keras`, `.joblib`, `.pkl`, `.pickle`, archives, and other model-like binary paths. The only model-like artifact paths were the three phase2 Joblib references, all sharing one blob.
- Searched historical content for checkpoint filename references. Candidate strings in reports, notebooks, scripts, `.gitignore`, and `.gitattributes` were retained as references only; they were not treated as files. The consolidated candidate scan is in `experiments/eval/swr011-repository-audit.json`.
- Searched for Git LFS pointer content and LFS attributes. None were found in reachable trees. Git LFS is not installed, so server-side LFS object enumeration was not possible; this is an explicit limitation, not a claim about unobserved private storage.
- Ran `git fsck --full --no-reflogs --unreachable` on the two nonempty mirrors; no unreachable-object output was observed. This does not prove that GitHub has no unreferenced server-side objects.
- Searched the active checkout, including ignored files, for model/data artifacts. Only the four preserved experimental checkpoints and three non-neural Joblib files were found in the model/artifact search.

Consolidated evidence: `experiments/eval/swr011-repository-audit.json`.

## Missing-artifact classifications

| Artifact class | Classification | Evidence / consequence |
|---|---|---|
| Current-v2 pretraining, continuation, quickstart, comprehensive-SFT, SFT, reasoning-SFT, combined-SFT, and alignment weights | **Missing neural checkpoints; report-only references** | Reports and configurations are present, but their referenced `best.pt`/`final.pt` files are absent locally and in reachable remote trees |
| Claimed 117,951,744-parameter variant | **Missing exact configuration and weights** | The parameter formula can be reproduced, but no exact checkpoint/config was found; formula matching is not recovery |
| Legacy Decoder-v1 initial/best/latest weights | **Missing neural checkpoints** | Source, data, and reports exist; the recorded checkpoint hash `2d7d760c…` has no matching accessible file |
| Later phase5 neural chain | **Missing neural checkpoint references** | The prior static audit recorded 154 checkpoint-like references; no corresponding neural files were found |
| `cont2` report and weights | **Missing report and neural checkpoints** | `configs/training_cont2.yaml` and README references exist, but the report and `.pt` files are absent |
| `datasets/processed/silverwing-comprehensive-v1.jsonl` | **Missing dataset** | Referenced by the comprehensive-SFT report but absent from local and accessible remote trees |
| Historical SFT/reasoning/alignment dataset bindings | **Recovered data, unresolved hash binding** | Reachable raw blobs were recovered, but their SHA-256 values do not match the hashes recorded in the historical reports |
| Remote and quickstart corpus manifests | **Recovered data, failed root-digest verification** | Record counts match, but the recorded and recomputed corpus root digests differ; no files were rewritten |

## Preservation

The original checkpoints, datasets, tokenizer files, historical configurations, and pre-existing `.gitignore` modification were not overwritten or deleted. Recovered copies are content-addressed separately. The three Joblib files remain non-neural RandomForest artifacts and were not deserialized.

**Conclusion:** accessible data and tokenizer recovery succeeded in part; historical neural model recovery remains blocked. See `SW-R01.1-CHECKPOINT-RECOVERY.json` for run-specific missing references and `SW-R01.1-FOUNDATION-DECISION.md` for the resulting foundation decision.
