# SW-R03 — Native Capability Evidence

## Current v2 held-out results

Both checkpoints were evaluated on the same 12 held-out items with the canonical SFT prompt template, greedy decoding, at most 12 new tokens, and no tools.

| Checkpoint | Parsed | Correct | Accuracy | Failed items |
|---|---:|---:|---:|---:|
| SW-R02 compact baseline | 1/12 | **0/12** | 0.0 | 0 |
| SW-R03 compact adapted | 1/12 | **0/12** | 0.0 | 0 |

| Track | Baseline parsed/correct | Adapted parsed/correct |
|---|---:|---:|
| Arithmetic (8) | 0/0 | 0/0 |
| Classification (2) | 0/0 | 0/0 |
| Exact text (1) | 1/0 | 1/0 |
| JSON (1) | 0/0 | 0/0 |

Raw reports:

- `experiments/eval/swr03-baseline-heldout-v2.json`
- `experiments/eval/swr03-adapted-heldout-v2.json`

The adapted raw generations still collapse mostly to punctuation and newline IDs. For example, the first arithmetic item produces token IDs `[50, 14, 14, …]`, visible text `"."`, and no parsed numeric answer. These are native failures, not tool-assisted successes.

## Scorer correction and preserved v1 evidence

V1 counted any nonempty classification text as parsed, including punctuation. V2 (`swr03-exact-native-scorer-v2`) uses explicit label inventories for classification and recognized values for booleans. The original v1 reports are preserved unchanged at:

- `experiments/eval/swr03-baseline-heldout.json`
- `experiments/eval/swr03-adapted-heldout.json`

V1 reported 3/12 parsed and 0/12 correct for each checkpoint; v2 reports 1/12 parsed and 0/12 correct. Neither version supports a capability claim.

## Scoring rules

- Numeric: exact rational equality of the final numeric token; percentages are fractions (`25% == 0.25`); no binary-float tolerance.
- Exact text: Unicode NFKC and whitespace normalization only; case and punctuation remain significant.
- Classification: normalized labels checked against the benchmark's explicit label inventory; without an inventory the response is not parsed.
- Boolean: only `yes`/`true`/`1` and `no`/`false`/`0` are recognized; an optional label list cannot broaden that inventory.
- JSON: exact decoded JSON equality.
- No SymPy, fuzzy mathematical equivalence, external tools, or neural scoring assistance is used.

**Native capability gate: failed. Production readiness: false.**
