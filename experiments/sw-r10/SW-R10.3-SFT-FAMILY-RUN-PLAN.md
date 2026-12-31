# SW-R10.3 — Bounded SFT run plan (Kaggle, user-executed)

Status: **planned, not executed.** Nothing in this file is a result. No checkpoint is qualified.

## Identity (new; not a historical artifact)
- Run: `sw10-r10.3-sft-family-qlora-qwen35-4b-v1`
- Config: `configs/sw10/sft_family_qlora_v1.yaml`
- Base: `Qwen/Qwen3.5-4B`, revision **pending** (40-hex SHA from the Hugging Face model page, set by the user).
- Method: QLoRA (nf4, double quant), LoRA r=16, alpha=32, targets q/k/v/o, lr 1e-4 constant, AdamW, seed 1234.
- Bounded: one epoch, 466 optimizer steps (ceil(7442/16)), effective batch 16 records, seq length 2048. No search.
- Foundation tokenizer (Qwen3.5). The Silverwing tokenizer is not used with foundation models.

## Dataset (new identity; local, git-ignored)
Built from the usable pools exported at source commit `890857c` by `scripts/sw10_usable_pool.py --export`.
Pools: `sft_arithmetic_algebra`, `reasoning_traces`, `tool_use`, `coding`. Split: `scripts/sw10_3_build_sft_split.py`.

| file | records | SHA-256 |
|---|---|---|
| train.jsonl | 7,442 | `bdcd3f9d09c3ce7fdf4214dfc255e30e787a35b0aace65885b79cbf2a4eee13c` |
| validation.jsonl | 352 | `cdc542fcead245d658a5c710fde32f86d477fdf70727bc3f4f0a86a868759218` |

Source pool records: sft_arithmetic_algebra 6,541; reasoning_traces 734; tool_use 483; coding 36 (total 7,794, none dropped across pools).
Corrected-v2 (Silverwing tokenizer) token totals: 229,321 + 14,817 + 66,557 + 9,299 = 319,994. Qwen token counts are measured on Kaggle, not here.

Scope note: the user asked for "all pools". This single bounded run covers the SFT-family pools only. The pool summary records
`continued_pretraining_math_text` (3,043 records) as a continued-pretraining objective and `preference_dpo` (1,342) as a preference
objective. Each needs its own identity and trainer. `science` is empty. Adding them to this run would change its identity.

Licence: the source data's licences were not verified in this session. `experiments/corpus-quickstart` is excluded from the pools.

## Steps for the user (Kaggle, own login)
1. Create a Kaggle dataset `sw10-sft-family-v1` from `datasets_local/sft_family/` (`train.jsonl`, `validation.jsonl`, `MANIFEST.json`). Keep it private.
2. Create a notebook from `kaggle/sw10_qwen_sft_bounded.ipynb`. Attach the dataset. Enable GPU and Internet.
3. Set `REVISION` to the 40-hex SHA from the Hugging Face page. Leave the EXPECTED_SHA values as they are.
4. Run. It stops at a hash mismatch, a bad revision, or no GPU.
5. Download `sw10_3_train_report.json`, `manifest.json`, and `adapter/`. Put them in `incoming/kaggle-sft/`.

## Gate state (verified here)
`scripts/sw10_training_gate.py --config configs/sw10/sft_family_qlora_v1.yaml` → **CLOSED** (exit 2):
base revision unpinned; dataset has no verified release; no CUDA GPU. The dataset is not added to the gate's allow-list,
because that would fake a release. Adding a verified release record for it is a separate, reviewable step.

## Not verified
- The notebook has been checked for Python syntax only. It has not run. Expect possible API drift in transformers/peft/bitsandbytes.
- No token counts with the Qwen tokenizer, no runtime, no memory on a real GPU.
- No validation loss has been measured. Historical losses are not comparable (different tokenizer, data, and identity).
