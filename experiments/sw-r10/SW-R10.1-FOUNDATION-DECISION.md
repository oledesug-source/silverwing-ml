# SW-R10.1 Next Development Decision

## Decision
**Option D (parallel development), with this sequencing:**
1. **Now, in this sandbox:** finish the trustworthy data and the foundation execution package (done in SW-R10.1). This needs no GPU.
2. **Immediately when the user supplies a GPU and a foundation snapshot:** Option C (Qwen foundation adaptation). It is the only
   route found that can produce a capable model from the resources available.
3. **In parallel:** grow the corrected-v2 native corpus, under licence review, as the basis for a later native model (Option B).
4. **Archival only:** Option A (historical native reconstruction).

This supports the recommendation you gave for D, with C as the first experiment to execute. The measured facts below are why.

## Measured feasibility
| Option | What the evidence shows | Verdict |
|---|---|---|
| **A. Historical native reconstruction** | Blocked. `sft-v1` has no copy matching its recorded hash. `cont2` is missing, and no weights exist in git history. Historical git commits are absent. The P0 repeat failed to finish, and its cause is not fully determined. The historical chain's best recorded eval loss is 2.78 (sft-combined), and the P0 model's eval perplexity is 166. Reproducing the chain up to A1 costs about 4 CPU hours (excluding S2) and yields a weak model. | **Not pursued** beyond archival. It cannot reach an acceptable reproduction, and the model is weak. |
| **B. New native model on corrected-v2** | The usable data after filters is about 465,536 corrected-v2 tokens across all objectives (SW-R10 usable pool). The corpus release totals 126,722 tokens. CPU training speed measured 125 tokens/s (LM1), so one pass over the usable data is about 62 minutes. A 102M native model needs far more data than this to be useful, and it has no GPU. | **Not now.** Data volume is the binding constraint. Keep building the corpus in parallel. |
| **C. Qwen3.5-4B adaptation (QLoRA)** | Strongest starting capability available (4B, Apache-2.0 per the model card). Needs: (1) the weights, which cannot be downloaded from this sandbox, and (2) a GPU, which is absent. Estimated QLoRA memory 7.9 GB (16 GB-class GPU). The training gate is closed on the first two counts. | **Next experiment, once weights and a GPU are supplied.** The package is ready; nothing has been executed. |
| **D. Parallel** | Feasible: C-preparation and B-data work do not share a bottleneck. A is archival and costs nothing extra. | **Chosen**, sequenced as above. |

## Why not B first, despite its appeal
Native training from scratch is the only option that would not depend on external weights. But the usable data (465,536 tokens) is far below what a useful native model needs, and no GPU is present. Starting B now would repeat the pattern that SW-R09 and
SW-R10 documented: a small model with weak output, which cannot be qualified.

## Conditions that must hold before any experiment is called "started"
- C: the snapshot is present with SHA-256 pins; the GPU is detected; the training gate prints OPEN; the dataset release is pinned.
- B: corpus licence review is complete for every source included. `corpus-quickstart` (about 12.7 M tokens) stays quarantined until reviewed.
- A: no step, unless the user supplies the missing assets.

## What this decision does not claim
No model is qualified. No checkpoint is an intelligence result. The baselines have not been run. The registry records 0 production-qualified entries, and that remains true.
