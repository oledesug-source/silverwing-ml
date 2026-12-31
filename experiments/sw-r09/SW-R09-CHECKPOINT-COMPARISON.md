# SW-R09 Checkpoint Comparison

No checkpoint has been loaded or evaluated under the SW-R09 native harness. Every candidate is blocked, so no ranking is possible.

Source: `experiments/sw-r09/SW-R09-NATIVE-REQUALIFICATION.json` (27 harness records under `experiments/sw-r09/native/`, all `BLOCKED: checkpoint file not present`).

## Historical reference (not reproduced; different scorer)
| Candidate | General | Math | Regression | Tool | Source status |
|---|---|---|---|---|---|
| 102M trained-300 best/final | 0/17 (held-out) | — | — | — | SW-R04 scorer v2 |
| SW-R02 2.39M compact final | 0/17 (held-out) | — | — | — | SW-R04 scorer v2 |
| SW-R03 native final | 0/17 (held-out) | — | — | — | SW-R04 scorer v2 |
| SmolLM2-135M base (GGUF) | 13/125 | 0/550 | — | — | SW-R05 protocol v1 |
| SmolLM2-135M base + LoRA | 23/125 (18.4%) | 0/550 | 3/46 | 0/18 | SW-R05 protocol v1; `capability_qualified=false` |
| Qwen3.5-4B | not acquired | — | — | — | blocked |

These historical numbers come from scorers that are **not comparable** with the strict `sw09-scorer-v1`.

## Harness floor
A seeded random-init control (not a model) scored 0/75 under the strict scorer. This confirms the floor and that the harness runs; it says nothing about capability.

## Verdict
No checkpoint can be ranked. The strongest checkpoint is **undetermined** pending weight recovery.
