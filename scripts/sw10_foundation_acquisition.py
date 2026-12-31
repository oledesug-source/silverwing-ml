"""SW-R10E: foundation-model acquisition packages (metadata only; no weights are downloaded here).

The Hugging Face endpoint is unreachable from this sandbox, so this script records:
  * facts verified from public model cards (URL cited in each entry; licence, architecture),
  * facts NOT verified (exact revision, file list, file hashes) marked as such,
  * computed estimates (sizes, memory) with their formulas,
  * the acquisition status, which stays NOT-ACQUIRED until weights are present and hashed.
Output: experiments/sw-r10/SW-R10-FOUNDATION-ACQUISITION.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "sw-r10" / "SW-R10-FOUNDATION-ACQUISITION.json"

BYTES_BF16 = 2


def weights_bf16_gb(params: float) -> float:
    return round(params * BYTES_BF16 / 1e9, 2)


def weights_4bit_gb(params: float) -> float:
    # NF4 ~0.5 byte/param + quantisation constants (~5% overhead)
    return round(params * 0.5 * 1.05 / 1e9, 2)


CANDIDATES = [
    {
        "role": "primary",
        "hf_repo": "Qwen/Qwen3.5-4B",
        "official": True,
        "modality": "image-text-to-text (model card: 'Causal Language Model with Vision Encoder')",
        "parameters_official_card": "4B",
        "parameters_third_party_note": "4.7B (OrcaRouter; not verified against the card)",
        "architecture_card": {"layers": 32, "hidden": 2560, "vocab": 248320,
                               "layout": "8 x (3 x (Gated DeltaNet -> FFN) -> 1 x (Gated Attention -> FFN))",
                               "context_native": 262144, "context_extensible": 1010000, "mtp": True},
        "licence": "Apache-2.0 (model card header and LICENSE file reference)",
        "licence_source": "https://huggingface.co/Qwen/Qwen3.5-4B (README header: license: apache-2.0)",
        "revision_pinned": None,
        "revision_note": "NOT PINNED. Endpoint unreachable. A third-party page cites commit 851bf6e; unverified.",
        "config_json": "NOT FETCHED (endpoint unreachable)",
        "tokenizer_files": "NOT FETCHED",
        "required_weight_files": "NOT LISTED (endpoint unreachable). Third-party summary: 2 safetensors files, ~9.3 GB total (unverified)",
        "file_sizes_bytes": None,
        "sha256": None,
        "size_estimate_bf16_gb": {"text_only_4.0B": weights_bf16_gb(4.0e9), "all_4.7B": weights_bf16_gb(4.7e9)},
        "size_estimate_4bit_gb": {"4.0B": weights_4bit_gb(4.0e9), "4.7B": weights_4bit_gb(4.7e9)},
        "runtime_dependencies": ["transformers (card: use latest; Qwen3.5 requires the main branch per the card)",
                                  "torch", "safetensors", "peft (LoRA)", "bitsandbytes (QLoRA, CUDA only)",
                                  "linear-attention kernels named in the official card (verify at acquisition)"],
        "fine_tuning_requirements": ["vision tower present in checkpoint: freeze or drop for text-only training",
                                      "tokenizer must be the official one; Silverwing tokenizer is NOT compatible (vocab 248320 vs 16384)",
                                      "chat template and thinking-mode tokens must be preserved"],
        "status": "NOT-ACQUIRED",
        "source_refs": ["https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/README.md"],
    },
    {
        "role": "comparison",
        "hf_repo": "Qwen/Qwen3-4B",
        "official": True,
        "modality": "causal language model (text)",
        "parameters_official_card": "4.0B (3.6B non-embedding)",
        "architecture_card": {"layers": 36, "heads_q": 32, "heads_kv": 8, "context_native": 32768,
                               "context_yarn": 131072, "dtype": "BF16 safetensors"},
        "licence": "Apache-2.0 (LICENSE file in repo)",
        "licence_source": "https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE",
        "revision_pinned": None,
        "revision_note": "NOT PINNED. Endpoint unreachable.",
        "config_json": "NOT FETCHED (endpoint unreachable)",
        "tokenizer_files": "NOT FETCHED",
        "required_weight_files": "NOT LISTED (endpoint unreachable)",
        "file_sizes_bytes": None,
        "sha256": None,
        "size_estimate_bf16_gb": {"4.0B": weights_bf16_gb(4.0e9)},
        "size_estimate_4bit_gb": {"4.0B": weights_4bit_gb(4.0e9)},
        "runtime_dependencies": ["transformers (card: latest; transformers<4.51.0 fails with KeyError 'qwen3')",
                                  "torch", "safetensors", "peft", "bitsandbytes (QLoRA, CUDA only)"],
        "fine_tuning_requirements": ["official Qwen tokenizer (vocab ~152k); Silverwing tokenizer incompatible",
                                      "32k native context; sequences above 2048 need planning"],
        "status": "NOT-ACQUIRED",
        "source_refs": ["https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE",
                        "https://huggingface.co/Qwen/Qwen3-4B-GGUF"],
    },
]

COMMUNITY_NOT_OFFICIAL = [
    {"repo": "unsloth/Qwen3.5-4B-GGUF", "format": "GGUF Q4_K_M", "size_listed_gb": 2.7,
     "note": "community quantisation; licence field must be read on the repo used; not a foundation candidate until verified"},
    {"repo": "mlx-community/Qwen3.5-4B-4bit", "format": "MLX 4-bit", "size_listed_gb": 3.0,
     "note": "community; Apple-silicon format; not usable for CUDA training"},
    {"repo": "sanskar003/Qwen3.5-4B-NVFP4", "format": "NVFP4 compressed-tensors", "size_listed_gb": None,
     "note": "community NVFP4 quantisation; inference only on Blackwell; its card states Apache 2.0 inherited from base"},
]

DATA_CANDIDATES_EXTERNAL = [
    {"name": "GSM8K (main)", "licence": "MIT", "licence_source": "https://huggingface.co/datasets/openai/gsm8k/blob/main/README.md",
     "use": "math SFT / evaluation (hold out the test split as a benchmark; never train on it)",
     "status": "not downloaded; candidate after licence check"},
    {"name": "C4 (en)", "licence": "ODC-BY (plus Common Crawl terms)", "licence_source": "https://huggingface.co/datasets/allenai/c4",
     "use": "general pretraining text; scale 305 GB", "status": "not downloaded; attribution and Common Crawl terms apply"},
    {"name": "OpenWebText (quickstart source)", "licence": "UNVERIFIED", "licence_source": "configs/external_sources.yaml",
     "use": "currently present locally as corpus-quickstart; EXCLUDED until licence review", "status": "quarantined"},
]


def main() -> int:
    record = {
        "schema": "sw10-foundation-acquisition-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "endpoint_status": "huggingface.co unreachable from this sandbox (SW-R07, SW-R09). Not re-attempted in SW-R10.",
        "policy": "A model is reported ACQUIRED only when the weights are present locally and their SHA-256 values match a recorded pin.",
        "candidates": CANDIDATES,
        "community_quantisations_not_official": COMMUNITY_NOT_OFFICIAL,
        "external_data_candidates": DATA_CANDIDATES_EXTERNAL,
        "memory_formula": {
            "weights_bf16": "params x 2 bytes",
            "weights_nf4": "params x 0.5 x 1.05 (quantisation constants)",
            "note": "sizes are estimates until the files are downloaded and measured",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"candidates": [c["hf_repo"] for c in CANDIDATES], "status": [c["status"] for c in CANDIDATES]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
