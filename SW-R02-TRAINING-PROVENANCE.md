# SW-R02 — Training and Checkpoint Provenance

## Initialization chain

This run did **not** recover historical neural weights. It created a new Decoder-v2-family baseline with seed 42 and then loaded that exact baseline for training.

| Field | Value |
|---|---|
| Training source commit | `e651d5af0c5dfabb2c196e2b65cd5e7d7ce2275a` |
| Run ID | `20261230T172947Z` |
| Initial checkpoint | `experiments/checkpoints/swr02-initial/initial.pt` |
| Initial checkpoint SHA-256 | `f452bfca1acfebb757b8821615ebdb1ea7bc80bd2b19240dc458d6f62376a9e8` |
| Training config digest | `3c06ff6ba64ce2ae09dc8c2407965baee5eb7643de8619fa4ca5a38bcbad1c88` |
| Model config digest | `4de7c3fabc1c64e977b7012d9729c641f6e7609a6f65ec35dc94a91540252e43` |
| Tokenizer hash | `22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e` |
| Dataset hash | `f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6` |
| Parameters | 2,392,704 |

`require_clean_repo: true` and `require_init_provenance: true` were both active. The trainer verified the initial checkpoint hash and its model, tokenizer, and dataset bindings before loading it. The report records `init_from` and `init_checkpoint_sha256`; it is not a fresh seeded model with an unrecorded initialization path.

## Bounded CPU run

| Field | Value |
|---|---|
| Device | CPU |
| Steps | 240 / 240 |
| Batch size / block size | 2 / 128 |
| Tokens seen | 61,440 |
| Elapsed / throughput | 23.768 seconds / 2,585.0 tokens/s |
| Final training loss | 4.556669235229492 |
| Trainer eval loss / PPL (8 sequences) | 4.664653301239014 / 106.12878412493531 |

The trainer's evaluation uses eight validation sequences. The independent full-validation driver evaluates all 56 blocks and 7,168 targets; its final loss is therefore reported separately rather than conflated with the trainer's subset metric.

| Checkpoint | SHA-256 | Full validation loss | Full validation PPL |
|---|---|---:|---:|
| Newly initialized baseline | `f452bfca1acfebb757b8821615ebdb1ea7bc80bd2b19240dc458d6f62376a9e8` | 9.663923042161125 | 15,739.410078841496 |
| Final | `ea447c5890a74e176c0f3c0fafc2c31a1c0fbb44105734f04bea20056c9a21d6` | 4.705754429101944 | 110.58167952304315 |
| Best | `b689ab49bdd764e77512e01293e04ad27b706c5eb3e987638d03130dc0fde654` | 4.705754429101944 | 110.58167952304315 |

All three independent reports cover 56 validation blocks and 7,168 targets. The loss improvement is evidence that this bounded run changed the model; it is not evidence of mathematical capability or production readiness.

## Reproduction

```bash
.venv/bin/python scripts/swr02_make_initial_checkpoint.py
.venv/bin/python scripts/train.py --config configs/swr02_training.yaml
.venv/bin/python scripts/swr02_evaluate_native.py \
  --checkpoint experiments/checkpoints/swr02-initial/initial.pt \
  --output experiments/eval/swr02-initial-validation.json
.venv/bin/python scripts/swr02_evaluate_native.py \
  --checkpoint experiments/checkpoints/swr02-native/final.pt \
  --output experiments/eval/swr02-final-validation.json
```

For an independent hash pin, pass `--expected-checkpoint-sha256` with the hash from the initialization report or training report. The small initialization/training JSON sidecars and evaluation reports are committed for provenance. Large `.pt` checkpoints and derived corpora remain outside Git under the repository's derived-artifact convention; their hashes are registered in `experiments/README.md`.
