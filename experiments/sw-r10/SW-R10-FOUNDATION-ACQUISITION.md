# SW-R10E Foundation Model Acquisition Readiness

**Status: NOT ACQUIRED.** Neither candidate has weights in this environment. Nothing below is an acquired asset.
Source record: `experiments/sw-r10/SW-R10-FOUNDATION-ACQUISITION.json`. Generator: `scripts/sw10_foundation_acquisition.py`.

## Endpoint
`huggingface.co` is unreachable from this sandbox (SW-R07 and SW-R09 attempts). As the SW-R10 rules require, no new
acquisition was attempted against it. Revisions, file lists, file sizes and SHA-256 values therefore remain unrecorded.

## Primary candidate: `Qwen/Qwen3.5-4B`
| Item | Value | Verification |
|---|---|---|
| Licence | Apache-2.0 | Verified from the model card header (`license: apache-2.0`) [1] |
| Type | Causal LM **with vision encoder** (image-text-to-text) | Verified from card [1] |
| Parameters | 4B on card; third-party pages say 4.7B and 9.3 GB of weights | Conflict recorded; not resolved |
| Layers / hidden / vocab | 32 / 2560 / 248,320 | Card [1] |
| Layout | 8 × (3 × Gated DeltaNet→FFN, 1 × Gated Attention→FFN) | Card [1]; implies linear-attention kernels for fast training |
| Context | 262,144 native; up to 1,010,000 | Card [1] |
| Revision | **not pinned** (a third-party page cites commit 851bf6e; unverified) | — |
| Weight files, sizes, SHA-256 | **not recorded** | endpoint unreachable |
| Memory (estimate, BF16) | ≈8.0 GB (4.0B text) to 9.4 GB (4.7B) | formula params × 2 B |
| Memory (estimate, NF4) | ≈2.1 GB to 2.5 GB | formula params × 0.5 × 1.05 |

Fine-tuning requirements: freeze or drop the vision tower for text-only training; use the official tokenizer
(vocab 248,320, incompatible with the Silverwing 16,384-token tokenizer); keep the chat template and thinking tokens.

## Comparison candidate: `Qwen/Qwen3-4B`
| Item | Value | Verification |
|---|---|---|
| Licence | Apache-2.0 (LICENSE file in repo) | Verified [2] |
| Type | causal LM, text only | card [3] |
| Parameters | 4.0B (3.6B non-embedding) | card [3] |
| Layers / heads | 36 / 32 Q, 8 KV | card [3] |
| Context | 32,768 native; 131,072 with YaRN | card [4] |
| Revision, files, SHA-256 | **not recorded** | endpoint unreachable |
| Memory (estimate) | ≈8.0 GB BF16; ≈2.1 GB NF4 | formula |

## Community quantisations (not official; not eligible as foundation without their own verification)
- `unsloth/Qwen3.5-4B-GGUF` (Q4_K_M, listed 2.7 GB) — community; read the licence field of the repo used.
- `mlx-community/Qwen3.5-4B-4bit` (MLX, Apple-silicon only).
- `sanskar003/Qwen3.5-4B-NVFP4` (NVFP4, Blackwell inference only). Its card states Apache 2.0 inherited from the base.

## Runtime dependencies
transformers (Qwen3.5 requires the current main branch per its card; Qwen3 requires ≥4.51), torch, safetensors,
peft (LoRA), bitsandbytes (QLoRA; CUDA only), and the linear-attention kernels named in the official Qwen3.5 card
(to be verified at acquisition).

## Acquisition gate
A model may be reported ACQUIRED only when: the files are present; each SHA-256 matches a recorded pin; the revision and licence
are recorded from the official repo; and the import record exists (`scripts/sw10_artifact_import.py`). None of these holds.

## Sources
[1] https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/README.md (licence, architecture, context) — via web search, 2026-12-31.
[2] https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE — Apache License 2.0.
[3] https://huggingface.co/Qwen/Qwen3-4B-Base/raw/main/README.md — architecture (same family; the 4B instruct card lists the same figures).
[4] https://huggingface.co/Qwen/Qwen3-4B-GGUF — context length 32,768 native; 131,072 with YaRN.
Third-party (not relied on for licence): OrcaRouter Qwen3.5-4B page (4.7B, 9.3 GB) and developersdigest page (2.7 GB GGUF).
