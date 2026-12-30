# SW-R04 — Held-out Evaluation Infrastructure and Evidence

## Status

Infrastructure and raw native evidence are complete with qualifications. **Native capability failed; pretrained candidates are unverified; production readiness is false.** No fake-adapter, compatibility-check, or advertised-score result is used as capability evidence.

Release: `benchmarks/swr04/items.json`
SHA-256: `acafb2a19df303d13664da27be79a62ece792e766ad0dd8a89a28f103f5c6a2e`
Protocol: `swr04-protocol-v3`; scorer: `swr04-exact-held-out-scorer-v2`.

The native-only track evaluates all 17 items without tools. The three tool-marked items also have direct-answer `native_prompt` variants. The permissioned tool-assisted track evaluates only those three items.

## Native-only results

| Checkpoint | Correct | Parsed | Failed items | Generated tokens |
|---|---:|---:|---:|---:|
| `swr02-final` | 0/17 | 0/17 | 0 | 816 |
| `swr02-best` | 0/17 | 0/17 | 0 | 816 |
| `swr03-final` | 0/17 | 0/17 | 0 | 816 |
| `swr03-best` | 0/17 | 0/17 | 0 | 816 |
| `trained300-final` | 0/17 | 0/17 | 0 | 299 |
| `trained300-best` | 0/17 | 0/17 | 0 | 299 |
| `smoke-full-final` | 0/17 | 2/17 | 0 | 816 |
| `smoke-full-best` | 0/17 | 2/17 | 0 | 816 |

## Permissioned tool-assisted results

| Checkpoint | Correct | Valid calls parsed | Tools executed | Failed items | Generated tokens |
|---|---:|---:|---:|---:|---:|
| `swr02-final` | 0/3 | 0/3 | 0 | 3 | 144 |
| `swr02-best` | 0/3 | 0/3 | 0 | 3 | 144 |
| `swr03-final` | 0/3 | 0/3 | 0 | 3 | 144 |
| `swr03-best` | 0/3 | 0/3 | 0 | 3 | 144 |
| `trained300-final` | 0/3 | 0/3 | 0 | 3 | 0 |
| `trained300-best` | 0/3 | 0/3 | 0 | 3 | 0 |
| `smoke-full-final` | 0/3 | 0/3 | 0 | 3 | 144 |
| `smoke-full-best` | 0/3 | 0/3 | 0 | 3 | 144 |

Every tool-assisted run ended with `no valid tool call parsed`. Full raw calls/observations (when present), token IDs, prompts, errors, and timing are in the final JSON files.

## Independent infrastructure checks

- Native context probes completed with finite logits at 32/128/512/2048 tokens for the 102M checkpoint and 32/64/96/128 tokens for the compact checkpoint. A full context window skips an impossible extra decode.
- Separate known-answer arithmetic and printed-Python tool tests passed. Python programs with no stdout are treated as unsuccessful; full observations remain in evidence. Python filesystem isolation is **false** and remains unqualified.
- Tool follow-ups retain the task, cap observation text at 32 characters, and use at most 16 new tokens. The compact worst-case probe fit within 120/128 tokens including generation.
- The pretrained registry pins eight candidates by immutable revision and artifact hashes. No candidate has a local benchmark result; HTTP/GGUF candidates are blocked until endpoint artifact attestation exists.

## Evidence and gates

- Implementation and reproduction: `SW-R04-IMPLEMENTATION.md`
- Machine report: `SW-R04-EVALUATION.json`
- Evidence registry: `configs/swr04_registry.json`
- Native manifest: `configs/swr04_native_manifest.json`
- Pretrained candidate registry: `configs/pretrained_candidates.json`
- Raw final runs: `experiments/eval/swr04-*-final.json`
- Independent verification and completion gate: `SW-R04-INDEPENDENT-VERIFICATION.json`, `SW-R04-COMPLETION-GATE.json`

**Native capability gate: failed. Pretrained qualification: blocked. Production promotion: blocked.**
