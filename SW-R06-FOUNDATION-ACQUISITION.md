# SW-R06 — Foundation Acquisition and Provenance

## Outcome

The requested primary and fallback candidates were investigated at metadata level. The primary `Qwen/Qwen3.5-2B` and its Bartowski Q4_K_M conversion were **not acquired or executed**. The Qwen3-1.7B fallback was also not downloaded. A different, explicitly recorded compact fallback, `HuggingFaceTB/SmolLM2-135M-Instruct` Q4_1 GGUF, was acquired through an inspected PyPI wheel, hash-verified, loaded, and executed. It is an external pretrained foundation, not native Silverwing.

No remote, paid, or provider-hosted inference was used. Binary weights are ignored by Git; hashes and provenance are retained here.

## Candidate inventory

| Candidate | License / architecture | Artifact and provenance | Status |
|---|---|---|---|
| `Qwen/Qwen3.5-2B` | Apache-2.0; Qwen3_5ForConditionalGeneration | Qwen_Qwen3.5-2B-Q4_K_M.gguf (`57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8`) | metadata_verified_not_acquired_not_evaluated |
| `Qwen/Qwen3-1.7B` | Apache-2.0; Qwen3ForCausalLM | Qwen3-1.7B-Q4_K_M.gguf (`d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5`) | metadata_verified_not_acquired_not_evaluated |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | Apache-2.0; LlamaForCausalLM | SmolLM2-135M-Instruct.Q4_1.gguf (`b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53`) | acquired_loaded_and_evaluated_unadapted_external_foundation |
| `HuggingFaceTB/SmolLM3-3B` | Apache-2.0; SmolLM3ForCausalLM | official Transformers weights | metadata_verified_not_acquired_not_evaluated |
| `LiquidAI/LFM3-1.7B` | LFM Open License v1.0 (custom; commercial-use threshold requires separate review); Lfm3ForCausalLM | official Transformers weights | metadata_and_license_investigated_not_acquired_not_evaluated |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Apache-2.0; LlamaForCausalLM | official Transformers weights | metadata_verified_not_acquired_not_evaluated |

## Primary candidate details

- Official `Qwen/Qwen3.5-2B` revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; Apache-2.0; `Qwen3_5ForConditionalGeneration`; 2B parameters; 262,144-token context; image-text-to-text; EOS `<|im_end|>`; official reasoning, mathematics, coding, tool, and multimodal capabilities were investigated from the model card/configuration.
- `bartowski/Qwen_Qwen3.5-2B-GGUF` revision `7d26695454df6de5fbcce2e58681e62dae06ce43` is a third-party quantization, **not an official Qwen release**. Its Q4_K_M metadata is 1,396,198,496 bytes with SHA-256 `57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8`. No binary was downloaded, so no hash verification or runtime claim is made.
- Official `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; Apache-2.0; `Qwen3ForCausalLM`. The `ggml-org` Q4_K_M metadata and the GitHub release manifest agree on size/hash/source revision, but the binary download failed. The manifest's 2,048-token context conflicts with Hugging Face's 40,960-token metadata and is not treated as a runtime fact.
- SmolLM3-3B, LFM3-1.7B, and SmolLM2-1.7B were investigated individually. SmolLM3 is Apache-2.0 with a 65,536-token configuration; LFM3 uses the custom LFM Open License v1.0 and requires a compatible hybrid-architecture runtime; neither was acquired. See `configs/swr06_candidates.json` for revisions and capability notes.

## Acquired fallback identity

- Foundation: `HuggingFaceTB/SmolLM2-135M-Instruct`, official revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, Apache-2.0, `LlamaForCausalLM`, 134,515,008 parameters, 8,192-token metadata context.
- Conversion: `QuantFactory/SmolLM2-135M-Instruct-GGUF`, package-pinned revision `ab810cf68114990406fdf996510dd3d3c6adbdf5`, Q4_1, 98,362,432 bytes, SHA-256 `b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53`.
- Acquisition channel: inspected `llm-smollm2==0.1.2` wheel (SHA-256 `bcc81830d10ce7d9e76640cad826a4b79ed3e4547c78a0be5c4f2fb0e2448c70`), extracted the GGUF without installing the plugin, and matched the upstream size/hash. The original GGUF remains unchanged.

## Source metadata

- https://huggingface.co/api/models/Qwen/Qwen3.5-2B?blobs=true
- https://huggingface.co/api/models/bartowski/Qwen_Qwen3.5-2B-GGUF?blobs=true
- https://huggingface.co/api/models/Qwen/Qwen3-1.7B?blobs=true
- https://huggingface.co/api/models/ggml-org/Qwen3-1.7B-GGUF?blobs=true
- https://huggingface.co/api/models/QuantFactory/SmolLM2-135M-Instruct-GGUF?blobs=true
- https://pypi.org/pypi/llm-smollm2/0.1.2/json

Metadata verification is not binary verification except where the acquired GGUF hash is explicitly listed above.
