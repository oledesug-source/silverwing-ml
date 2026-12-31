# SW-R10A Tokenizer Version Report

## Summary
Two encoder identities are preserved and separated. Historical checkpoints are bound to
`legacy-boundary-v1`. New configurations select `corrected-v2` explicitly. Both encoders share
one vocabulary and one merge list, so vocabulary identity alone cannot tell them apart. Checkpoints
now record a full identity with five separate digests, and loading refuses any mismatch.

## Identities (from `experiments/sw-r10/tokenizer-identities.json`)
| Digest | legacy-boundary-v1 (historical) | corrected-v2 (new) | Same? |
|---|---|---|---|
| vocab | 22398c05… | 22398c05… | yes |
| merges | 054b8384… | 054b8384… | yes |
| config | a300ee74… | a300ee74… | yes |
| encoding implementation (source text of the encoder) | 6012f5a3… | b185dd60… | **no** |
| behaviour (encoder output on fixed probe set, combined with the above) | b70b0fcd… | e31edc43… | **no** |

The vocabulary digest `22398c05…` is the one recorded by all three historical 102M reports.

## Changes in this turn
- `foundation/tokenizer/identity.py`: `compute_identity()` returns the five digests.
  `check_compatible()` applies the rules:
  - a checkpoint with no identity record is accepted only if its `tokenizer_hash` is the historical
    vocabulary AND the tokenizer is `legacy-boundary-v1`;
  - a checkpoint with an identity record must match every field exactly.
- `foundation/training/checkpoint.py`: `save_checkpoint(..., tokenizer_identity=...)` (optional, backward
  compatible) and `check_checkpoint_tokenizer(ckpt, tokenizer)`.
- `configs/tokenizer.yaml`: `encoding: corrected-v2` is explicit. An unversioned artifact still loads as legacy.
- `experiments/tokenizer-corrected-v2/` (git-ignored): the corrected-v2 release built from the same merges.
  The historical `experiments/tokenizer/` was not modified.
- Tests: `tests/test_swr10_tokenizer_identity.py` (11 tests), including the accidental-substitution case
  (same vocabulary, different encoder → refused) and tampered-digest rejection.

## Policy
1. Historical checkpoints keep `legacy-boundary-v1`. Their token streams are reproduced with that encoder only
   (`SW-R09-TOKENIZER-COMPATIBILITY.json`: 76/300 reference strings match legacy, 300/300 match corrected).
2. New model configurations must set `encoding: corrected-v2` explicitly. No default is relied on.
3. Foundation models (Qwen) use their own tokenizers. Silverwing tokenizers are never used with them.
4. The versioned identity is never silently changed for an existing checkpoint.

## Token-count consequence (measured, not estimated)
The corrected-v2 encoder produces fewer tokens than legacy for the same text. On the release corpus:
legacy-boundary-v1 stream 354,861 tokens; corrected-v2 stream 126,722 tokens (ratio about 2.8).
Earlier SW-R09 token figures used the legacy stream and are therefore inflated for any corrected-v2 planning.

## Limits
- Behaviour digest covers the 10 fixed probe strings plus vocabulary and merges. It is a regression fingerprint, not a
  proof of equivalence over all inputs.
- The encoding-implementation digest hashes the source text of the encoder function, so a reformatting of that
  function changes the digest even when behaviour is unchanged. This is deliberate (fail closed).
