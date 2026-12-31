# Artifacts: what is in git, what is not, and how to get it

Silverwing's large and derived assets are **not** stored in git (see `.gitignore`):

| Path | Status | How to obtain |
|---|---|---|
| `experiments/tokenizer/` | git-ignored, derived | `python scripts/train_tokenizer.py` (needs `experiments/corpus/`; see `experiments/README.md`) |
| `experiments/corpus/`, `experiments/raw-math/`, `experiments/sft/` | git-ignored, derived | `python scripts/build_corpus.py`, `scripts/build_sft_dataset.py` |
| `*.pt` checkpoints | git-ignored | Provided by the project owner; never regenerated silently |
| `experiments/checkpoints/*/…report.json` | committed | Historical evidence; do not edit |
| `experiments/smoke/` | git-ignored, **SYNTHETIC** | `python scripts/bootstrap_artifacts.py smoke` |

## Checking what is present

```
python scripts/bootstrap_artifacts.py check --tokenizer-dir experiments/tokenizer
```

Exit code 0 means the tokenizer config is present. Exit code 1 lists the missing files and what to do.

## Synthetic smoke artifacts (test-only)

`python scripts/bootstrap_artifacts.py smoke --out-dir experiments/smoke` writes a randomly initialised
tiny model and an empty-merge tokenizer, with `MANIFEST.json` (`production_asset: false`) and a
`SYNTHETIC-SMOKE-ONLY.txt` label. These exist only to exercise code paths (loading, serving, CLI).
**They are not pretrained, are not capable models, and must never be reported as model results.**

## Historical checkpoints

Existing checkpoints and their reports are preserved unchanged. Loading an external checkpoint uses
`weights_only=True` (no unrestricted pickle). Legacy full-pickle loading exists only as
`load_trusted_legacy_checkpoint(..., trusted_artifact=True)` for artifacts you produced yourself.
