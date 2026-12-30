# SW-R03 — Checkpoint Validation

## Large existing checkpoint

`experiments/eval/swr03-checkpoint-strict.json` records a separate invocation for `experiments/checkpoints/trained-300/final.pt` only. The other large checkpoint was not loaded.

| Check | Result |
|---|---|
| Method | `torch.load(weights_only=True, mmap=True)`, CPU, one checkpoint per invocation |
| Checkpoint SHA-256 before/after | `f4817b9c9bea839ebc5b42e76b699f50b7891506a5d70c217f3c6a47124ab950` / identical |
| Strict state-dict load | Passed; 87 model-state tensors; no missing/unexpected keys |
| Unique parameters | 102,255,360; matches config formula |
| Finite parameters / logits | True / true |
| Forward shape | `[1, 6, 16384]` |
| Cache versus full forward | `allclose: true`; maximum absolute difference `0.0` |
| Greedy next token | ID `0`, raw text `<|endoftext|>` |
| Quality / production qualification | Not qualified / `false` |

The checkpoint metadata matches `configs/model.yaml`, tokenizer hash `22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e`, and dataset hash `ef67702cf3157dba482d1d4777719c57c1a50deea36db88bfba31a72a3310aca`. Strict loading and a finite forward pass are compatibility evidence only. EOS output is not a quality result.

## Compact SW-R03 checkpoints

`experiments/eval/swr03-validation.json` strictly loads the SW-R02 initialization and SW-R03 final checkpoints separately and evaluates all 10 validation blocks. Both have finite logits and matching provenance. The final checkpoint is bound to dataset hash `9a0391bd1a8518eda86b55638211f558a557b94896cfd12868102f335ffc2125` and SHA-256 `970c9db587e0690dcbb70a54f1a7ee6110eb3cb87e5b91e074e271e9077d3ba3`.

The earlier structural inventory and compact diagnostic remain in `experiments/eval/swr03-checkpoint-structural.json` and `swr03-diagnostic-initial.json`; they are not substituted for the new strict/forward evidence.
