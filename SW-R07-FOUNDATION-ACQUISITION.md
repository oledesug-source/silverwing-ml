# SW-R07 Foundation Acquisition

Generated: 2026-12-30T20:52:43.625310+00:00

**Status: blocked — official weights and runtime files have not been acquired.**

The official Hugging Face API and raw model configuration/model-card reads were used as the source of truth. No weight binary was downloaded, no mirror was used, and no GGUF was selected. Metadata verification is not inference, GPU qualification, training, or capability evaluation.

| Candidate | Official repository | Pinned revision | License | Architecture | Parameters | Native context | Acquisition |
|---|---|---|---|---|---:|---:|---|
| qwen3.5-4b | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | apache-2.0 | `Qwen3_5ForConditionalGeneration` | 4,659,865,088 (API) | 262,144 tokens | not acquired |
| qwen3-4b | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | apache-2.0 | `Qwen3ForCausalLM` | 4,022,468,096 (API) | 32,768 tokens | not acquired |

## Pinned primary weight shards

| File | Bytes | SHA-256 | Local state |
|---|---:|---|---|
| `model.safetensors-00001-of-00002.safetensors` | 5,329,398,688 | `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` | absent |
| `model.safetensors-00002-of-00002.safetensors` | 3,990,429,408 | `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188` | absent |

The primary shards total **9,319,828,096 bytes** (about 9.32 GB decimal); the secondary shards total **8,044,982,000 bytes**. The recorded local free-space probe had **6,621,839,360 bytes** available, before runtime and checkpoint workspace. This is insufficient even for either official weight set.

## Verified metadata scope

- Primary: `Qwen3_5ForConditionalGeneration`, hybrid Gated DeltaNet/full-attention text configuration plus vision encoder; 32 layers, hidden size 2560, vocabulary 248320, native context 262144 tokens.
- Secondary: `Qwen3ForCausalLM`, 36 layers, hidden size 2560, 32 Q/8 KV heads, vocabulary 151936, native context 32768 tokens; configuration reserves 40960 positions.
- Tokenizer JSON SHA-256 pins and official chat templates are recorded in `configs/swr07_foundation_sources.json`; no local tokenizer rendering or model load was performed.
- Official capability statements are provenance only. No local language, mathematics, science, programming, tool, or multimodal result is claimed.

## Required next action

On an authorized host with sufficient storage, use `scripts/swr07_acquire.py --download` explicitly, then verify every pinned file before safe loading. External compute, if needed, requires separate owner approval; no paid compute was provisioned.

Evidence: `experiments/eval/swr07-foundation-acquisition.json`; source pins: `configs/swr07_foundation_sources.json`.
