# SW-R09-B Model Asset Inventory

Source record: `experiments/sw-r09/SW-R09-ASSET-INVENTORY.json` (script `scripts/sw09_asset_inventory.py`).

## Result
- 30 recorded weight files referenced in git history, configs, and reports.
- **0 present locally.** Qualification level for checkpoint weights: **Q0 (missing)** for every entry.
- `models/` does not exist in this environment.
- Corpus: `experiments/corpus/` restored from `origin/main` (git-ignored locally). Per-record content check: 3,196 records, 0 mismatches.
- Root `dataset_hash` (`c0498780…` pin) is **not reproduced** from the bytes present (`c1dd7238…`). Open decision; the pin is not edited.

## Historical 102M reports (on `origin/main`)
| Run | Commit | tokenizer_hash | model_config_digest | dataset_hash |
|---|---|---|---|---|
| `experiments/checkpoints/training_report.json` (20260816T114210Z) | 057daf34 | 22398c05… | 9a7dcc81… | c0498780… |
| `experiments/checkpoints/cont/training_report.json` (20260816T142613Z) | fcbff35c | 22398c05… | 9a7dcc81… | c0498780… |
| `experiments/checkpoints/sft/sft_report.json` (20260817T101956Z) | f9c4c59b | 22398c05… | 9a7dcc81… | 4a52bb9d… |

## Missing weights (provenance recorded for recovery)
| Artifact | Original location | SHA-256 (recorded) | Associated model / tokenizer |
|---|---|---|---|
| SmolLM2-135M-Instruct Q4_1 GGUF | `models/swr06/…Q4_1.gguf` | b179c952… | external base; SW-R06 |
| SW-R06 LoRA adapter | `experiments/checkpoints/swr06-smollm2-lora-run1/adapter.pt` | df1ff494… | SmolLM2 base; SW-R06 |
| SW-R02 initial weights | `experiments/checkpoints/swr02-initial/initial.pt` | f452bfca… | 2.39M compact; not the historical trained weights |
| Qwen3.5-4B | `models/swr07/Qwen3.5-4B/*` | not acquired | SW-R07; `huggingface.co` unreachable from this sandbox |
| 102M checkpoints (`best.pt`, `final.pt`, `cont/*`, `sft/*`, etc.) | `experiments/checkpoints/…` | not on disk | 102M Silverwing; tokenizer `22398c05…` |

## Smoke / control assets
- `experiments/sw-r09/SW-R09-CONTROL-RANDOM-INIT-REQUALIFICATION.json` used a random-init control (`/tmp/sw09/control/CONTROL-random-seed0.pt`, not in the repo). It is **not a model** and is not a production asset.

## Blocking consequence
No native or external checkpoint is available for Q2 (loads) or above. Recovery requires the weights to be re-supplied from an external store with the recorded SHA-256 values checked on arrival.
