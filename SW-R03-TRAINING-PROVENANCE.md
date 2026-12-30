# SW-R03 — Training and Checkpoint Provenance

## Initialization chain

This run did not recover historical neural weights. It strictly initialized a new compact SW-R03 identity from the completed SW-R02 compact checkpoint.

| Field | Value |
|---|---|
| Training source commit | `d91cb36a32b4e14f1d13897f60e699a7fe5a351e` |
| Run ID | `20261230T180037Z` |
| Initialization checkpoint | `experiments/checkpoints/swr02-native/final.pt` |
| Initialization SHA-256 | `ea447c5890a74e176c0f3c0fafc2c31a1c0fbb44105734f04bea20056c9a21d6` |
| Initialization dataset hash | `f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6` |
| Training config | `configs/swr03_training.yaml` |
| Training config digest | `e6d731d6d2fc088370385cfec66756188187c108f87b7332340541ac8a74950b` |
| Target model config | `configs/swr03_model.yaml` |
| Target model config digest | `021946feff4ec81a92dacd7b756e769c4bf1e171ab0de426350c529e37785bff` |
| Source model config digest | `4de7c3fabc1c64e977b7012d9729c641f6e7609a6f65ec35dc94a91540252e43` |
| Tokenizer hash | `22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e` |
| Parameters | 2,392,704 unique parameters |

The source and target architectures match except for `model_name`. Initialization uses strict state-dict loading with model, tokenizer, dataset, and checkpoint-hash bindings. `require_clean_repo: true` was active for the run.

## Bounded CPU run

| Field | Value |
|---|---|
| Device | CPU |
| Steps | 120 / 120 |
| Batch size / gradient accumulation / block size | 1 / 2 / 128 |
| Tokens seen | 30,720 |
| Elapsed / throughput | 14.149 seconds / 2,171.17 tokens per second |
| Final training loss | 4.629109621047974 |
| Final trainer validation loss / PPL | 5.908889651298523 / 368.2969902085337 (8 blocks, 24 targets) |
| Final gradient norm before / after clipping | 7.58729362487793 / 1.0000437525469448 |

The trainer evaluates eight validation blocks during the run. `experiments/eval/swr03-validation.json` independently evaluates **all 10 validation blocks and 38 supervised targets**:

| Checkpoint | Full validation loss | Full validation PPL |
|---|---:|---:|
| SW-R02 initialization | 7.914750676406057 | 2,737.3639558756304 |
| SW-R03 final | 6.335086446059377 | 564.0181580248769 |

The loss decreased by 1.5796642303466797. This is evidence that the bounded run changed the model, not evidence of native intelligence.

## Checkpoints and artifacts

| Checkpoint | SHA-256 |
|---|---|
| Final | `970c9db587e0690dcbb70a54f1a7ee6110eb3cb87e5b91e074e271e9077d3ba3` |
| Best | `0231fe065119db1c4bf1b9cef515e8003b5cfb05bdac38c5b3197141bc6f31e9` |

The training report, telemetry, and small sidecars are under `experiments/checkpoints/swr03-native/`; large `.pt` files remain ignored derived artifacts. Resume support restores optimizer, shuffle, and RNG state and rejects configuration/provenance mismatches. Tiny-model tests cover strict loading and exact resume.

## Preserved failed attempt

The first attempt reached step 80 and failed because same-run `best.pt` replacement was incorrectly rejected. It was preserved at `experiments/checkpoints/swr03-native-attempt-1/`; its hashes and error are recorded in `experiments/eval/swr03-training-attempt-1.json`, with the log beside it. The trainer was fixed and regression-tested before the successful rerun. No historical checkpoint was overwritten.
