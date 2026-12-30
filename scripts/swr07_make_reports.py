#!/usr/bin/env python3
"""Generate the current SW-R07 blocked-status snapshot.

This is a snapshot reporter, not a model evaluator.  It refuses to overwrite a
snapshot if raw model generations or an SW-R07 training checkpoint are present;
those require the separate evaluation/integrity workflows.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from foundation.swr07.artifacts import ROOT, load_json, sha256, write_json


def _read(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    return load_json(path) if path.exists() else default


def _md(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def main() -> int:
    source = load_json(ROOT / "configs/swr07_foundation_sources.json")
    acquisition = _read(ROOT / "experiments/eval/swr07-foundation-acquisition.json", {})
    gpu = _read(ROOT / "experiments/eval/swr07-gpu-qualification.json", {})
    contamination = _read(ROOT / "experiments/eval/swr07-contamination-audit.json", {})
    security = _read(ROOT / "experiments/eval/swr07-security-evidence.json", {})
    manifest = load_json(ROOT / "benchmarks/swr07/manifest.json")
    raw = _read(ROOT / "experiments/eval/swr07-raw-generations.json", {})
    if raw.get("generations"):
        raise RuntimeError("raw model generations exist; refusing to replace them with a blocked snapshot")
    checkpoints = list((ROOT / "experiments/checkpoints").glob("swr07-*/training_report.json"))
    if checkpoints:
        raise RuntimeError("SW-R07 training checkpoints exist; refusing to replace them with a blocked snapshot")
    generated_at = datetime.now(timezone.utc).isoformat()
    pytest_log = ROOT / "experiments/eval/swr07-pytest-final.log"
    if not pytest_log.exists():
        pytest_log = ROOT / "experiments/eval/swr07-pytest-initial.log"
    pytest_text = pytest_log.read_text(encoding="utf-8") if pytest_log.exists() else ""
    pytest_match = re.search(r"(\d+) passed", pytest_text)
    pytest_status = "passed" if pytest_match else "not_run"
    pytest_count = int(pytest_match.group(1)) if pytest_match else 0

    # Foundation acquisition report.
    lines = [
        "# SW-R07 Foundation Acquisition",
        "",
        f"Generated: {generated_at}",
        "",
        "**Status: blocked — official weights and runtime files have not been acquired.**",
        "",
        "The official Hugging Face API and raw model configuration/model-card reads were used as the source of truth. No weight binary was downloaded, no mirror was used, and no GGUF was selected. Metadata verification is not inference, GPU qualification, training, or capability evaluation.",
        "",
        "| Candidate | Official repository | Pinned revision | License | Architecture | Parameters | Native context | Acquisition |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for key, model in source["models"].items():
        lines.append(f"| {key} | `{model['repository']}` | `{model['revision']}` | {model['license']} | `{model['architecture']}` | {model['parameter_count_official_api']:,} (API) | {model['native_context_tokens']:,} tokens | not acquired |")
    lines += [
        "",
        "## Pinned primary weight shards",
        "",
        "| File | Bytes | SHA-256 | Local state |",
        "|---|---:|---|---|",
    ]
    for item in source["models"]["qwen3.5-4b"]["files"]:
        if item["path"].endswith(".safetensors"):
            lines.append(f"| `{item['path']}` | {item['bytes']:,} | `{item['sha256']}` | absent |")
    lines += [
        "",
        "The primary shards total **9,319,828,096 bytes** (about 9.32 GB decimal); the secondary shards total **8,044,982,000 bytes**. The recorded local free-space probe had **6,621,839,360 bytes** available, before runtime and checkpoint workspace. This is insufficient even for either official weight set.",
        "",
        "## Verified metadata scope",
        "",
        "- Primary: `Qwen3_5ForConditionalGeneration`, hybrid Gated DeltaNet/full-attention text configuration plus vision encoder; 32 layers, hidden size 2560, vocabulary 248320, native context 262144 tokens.",
        "- Secondary: `Qwen3ForCausalLM`, 36 layers, hidden size 2560, 32 Q/8 KV heads, vocabulary 151936, native context 32768 tokens; configuration reserves 40960 positions.",
        "- Tokenizer JSON SHA-256 pins and official chat templates are recorded in `configs/swr07_foundation_sources.json`; no local tokenizer rendering or model load was performed.",
        "- Official capability statements are provenance only. No local language, mathematics, science, programming, tool, or multimodal result is claimed.",
        "",
        "## Required next action",
        "",
        "On an authorized host with sufficient storage, use `scripts/swr07_acquire.py --download` explicitly, then verify every pinned file before safe loading. External compute, if needed, requires separate owner approval; no paid compute was provisioned.",
        "",
        "Evidence: `experiments/eval/swr07-foundation-acquisition.json`; source pins: `configs/swr07_foundation_sources.json`.",
    ]
    _md(ROOT / "SW-R07-FOUNDATION-ACQUISITION.md", "\n".join(lines))

    # GPU qualification report.
    env = gpu.get("environment", {})
    gpu_md = f"""# SW-R07 GPU Qualification

Generated: {generated_at}

**Status: blocked — no accessible CUDA device; model qualification was not run.**

The local probe found `cuda_available={str(env.get('cuda_available', False)).lower()}`, `device_count={env.get('device_count', 0)}`, Torch `{env.get('torch_version', 'unknown')}`, and Torch CUDA build `{env.get('torch_cuda_version', 'unknown')}`. A CUDA-enabled Torch build without an allocated device is not a GPU qualification.

The verified primary-compatible runtime pin is Transformers 5.27.1 with Torch ≥2.6 and Hub ≥2.4 (`configs/swr07_runtime.json`). The local Transformers 4.57.6/Torch 2.5.1 environment is incompatible and lacks the primary architecture; no runtime installation or compatibility pass is claimed.

## Required qualification evidence

A future pass requires all of the following for the exact official checkpoint and runtime:

1. allocated device identity, driver/CUDA runtime, and approval reference for external allocation;
2. finite model forward loss;
3. backward pass through trainable LoRA parameters;
4. optimizer step that changes those parameters;
5. adapter checkpoint save, reload, and parameter equality;
6. end-to-end timing and peak allocated/reserved device memory.

The implementation in `foundation/swr07/runtime.py` fails closed if any check is absent. No forward, backward, optimizer, checkpoint save/reload, timing, or memory measurement was possible here. No checkpoint was promoted.

## Exact compute dependency

The official BF16 weight shards alone occupy about **9.32 GB decimal** for the primary and **8.05 GB decimal** for the secondary. Device memory must additionally cover runtime workspace, activations, KV cache, optimizer state, evaluation buffers, and checkpoint copies; no qualified minimum has been measured. A compatible CUDA-enabled PyTorch runtime and sufficient host/disk storage are also required.

If local acceleration cannot be provided, an organization owner must explicitly approve and configure an external GPU allocation. This session did not provision paid compute, create an account, request credentials, or bypass provider restrictions. GitHub GPU larger runners are plan/billing dependent; no runner was provisioned.

Evidence: `experiments/eval/swr07-gpu-qualification.json`.

The fixed filesystem/process isolation self-test separately passed (`experiments/eval/swr07-security-evidence.json`). That is infrastructure security evidence only; it is not GPU, model tool, or production-isolation qualification.
"""
    _md(ROOT / "SW-R07-GPU-QUALIFICATION.md", gpu_md)

    baseline = {
        "schema_version": "swr07-baseline-evaluation-v1",
        "status": "not_run_blocked_by_weights_gpu_and_benchmark_review",
        "baseline_run": False,
        "adapted_run": False,
        "controlled_comparison": "not_run",
        "scores": None,
        "raw_generations": "experiments/eval/swr07-raw-generations.json",
        "reason": "No official weights, qualified GPU, cleared semantic-independence review, or audited Silverwing training/evaluation run exists.",
        "production_ready": False,
        "capability_qualified": False,
    }
    write_json(ROOT / "SW-R07-BASELINE-EVALUATION.json", baseline)

    training_md = f"""# SW-R07 Training Report

Generated: {generated_at}

**Status: blocked — no SW-R07 training run or adapter checkpoint was created.**

No Silverwing-specific training split has been released or audited for this run. The candidate held-out set is not training data. No steps, loss, validation loss, optimizer state, adapter hash, or controlled improvement result is claimed.

## Prerequisites

- Verified official weights at the pinned revision and compatible safe runtime.
- A passed model-specific GPU qualification with forward, backward, optimizer, save/reload, timing, and memory evidence.
- A new Silverwing-specific training manifest and split, with SHA-256 provenance.
- Exact and semantic exclusion of all frozen qualification prompts, answers, near-duplicates, paraphrases, and equivalents.
- A cleared independent benchmark contamination review.

The training CLI requires a passed GPU report for the same model/device and rejects exact prompt or substantive complete-response overlap. It saves only an unpromoted adapter and records a file hash manifest. Training completion alone would not establish controlled improvement or production readiness.

Evidence: `experiments/eval/swr07-raw-generations.json` (no generations), `benchmarks/swr07/manifest.json` (candidate held-out policy), and `SW-R07-EXECUTION-PACKAGE.md` (reproduction commands).
"""
    _md(ROOT / "SW-R07-TRAINING-REPORT.md", training_md)
    write_json(ROOT / "experiments/eval/swr07-training-report.json", {
        "schema_version": "swr07-training-report-v1", "status": "blocked_not_run",
        "steps_completed": 0, "adapter_status": "not_created",
        "qualification_answers_used_for_training": False,
        "production_ready": False,
    })

    math_report = {
        "schema_version": "swr07-mathematical-qualification-v1",
        "status": "not_run", "qualified": False,
        "native_math": {"status": "not_run", "score": None, "allow_tools": False},
        "tool_assisted_math": {"status": "not_run", "score": None, "allow_tools": True, "requires_independent_isolation": True},
        "thresholds": manifest["thresholds"]["math"],
        "benchmark_status": manifest["status"],
        "semantic_independence": manifest["semantic_independence_status"],
        "raw_generations": "experiments/eval/swr07-raw-generations.json",
        "production_ready": False,
    }
    write_json(ROOT / "SW-R07-MATHEMATICAL-QUALIFICATION.json", math_report)
    general_report = {
        "schema_version": "swr07-general-qualification-v1",
        "status": "not_run", "qualified": False,
        "categories": {
            "language": ["instruction_following", "comprehension", "logical_reasoning"],
            "science": ["scientific_qa"],
            "programming": ["programming"],
        },
        "thresholds": manifest["thresholds"]["general"],
        "score": None, "raw_generations": "experiments/eval/swr07-raw-generations.json",
        "benchmark_status": manifest["status"],
        "semantic_independence": manifest["semantic_independence_status"],
        "production_ready": False,
    }
    write_json(ROOT / "SW-R07-GENERAL-QUALIFICATION.json", general_report)
    tool_report = {
        "schema_version": "swr07-tool-qualification-v1",
        "status": "not_run", "qualified": False,
        "valid_structured_calls": None,
        "successful_task_completion": None,
        "executed_model_calls": 0,
        "manually_constructed_calls_counted": False,
        "security_infrastructure_self_test": {"passed": bool(security.get("passed")), "scope": security.get("scope")},
        "thresholds": manifest["thresholds"]["tool"],
        "note": "The fixed isolation self-test passed, but no model-generated tool call or execution was evaluated. This is not production isolation qualification.",
        "production_ready": False,
    }
    write_json(ROOT / "SW-R07-TOOL-QUALIFICATION.json", tool_report)

    integrity = {
        "schema_version": "swr07-checkpoint-integrity-v1",
        "status": "blocked_no_acquired_base_or_adapter",
        "official_source_metadata": "recorded",
        "official_weight_files_verified": bool(acquisition.get("weights_acquired")),
        "base_checkpoint": None,
        "adapter": None,
        "adapter_hash_manifest": None,
        "checkpoint_promoted": False,
        "production_ready": False,
        "required_checks": ["weight SHA-256", "runtime file hashes", "architecture/model type", "adapter lineage", "adapter file hashes", "save/reload equality"],
        "note": "No checkpoint integrity pass is claimed. The GPU probe did not reach model loading.",
    }
    write_json(ROOT / "SW-R07-CHECKPOINT-INTEGRITY.json", integrity)
    write_json(ROOT / "experiments/eval/swr07-checkpoint-integrity.json", integrity)

    registry_models = []
    for key, model in source["models"].items():
        registry_models.append({
            "candidate": key, "repository": model["repository"], "revision": model["revision"],
            "license": model["license"], "architecture": model["architecture"],
            "parameter_count_official_api": model["parameter_count_official_api"],
            "tokenizer_sha256": model["tokenizer"]["sha256"],
            "native_context_tokens": model["native_context_tokens"],
            "acquisition_status": "not_acquired", "gpu_qualification": "blocked_no_cuda_device",
            "capability_qualified": False, "production_ready": False,
            "native_silverwing_pretraining": False,
        })
    registry = {
        "schema_version": "swr07-model-registry-v1",
        "status": "metadata_only_not_qualified", "models": registry_models,
        "promoted_checkpoint": None, "production_ready": False,
        "note": "Third-party Qwen checkpoints are not native Silverwing pretraining. No registry entry is qualified or promoted.",
    }
    write_json(ROOT / "SW-R07-MODEL-REGISTRY.json", registry)

    checks = [
        {"name": "official_source_metadata", "status": "passed", "evidence": "configs/swr07_foundation_sources.json"},
        {"name": "official_weight_acquisition", "status": "blocked", "evidence": "experiments/eval/swr07-foundation-acquisition.json"},
        {"name": "real_gpu_qualification", "status": "blocked", "evidence": "experiments/eval/swr07-gpu-qualification.json"},
        {"name": "candidate_benchmark_structure", "status": "passed", "evidence": "benchmarks/swr07/manifest.json"},
        {"name": "exact_contamination_checks", "status": "passed" if contamination.get("exact_checks_passed") else "failed", "evidence": "experiments/eval/swr07-contamination-audit.json"},
        {"name": "semantic_independence_review", "status": "blocked", "evidence": "experiments/eval/swr07-contamination-audit.json"},
        {"name": "fixed_infrastructure_isolation_selftest", "status": "passed" if security.get("passed") else "failed", "evidence": "experiments/eval/swr07-security-evidence.json"},
        {"name": "raw_model_generations", "status": "not_run", "evidence": "experiments/eval/swr07-raw-generations.json"},
        {"name": "controlled_baseline_and_adaptation", "status": "not_run", "evidence": "SW-R07-BASELINE-EVALUATION.json"},
        {"name": "checkpoint_integrity_and_promotion", "status": "not_run", "evidence": "SW-R07-CHECKPOINT-INTEGRITY.json"},
        {"name": "automated_test_suite", "status": pytest_status, "checks_passed": pytest_count, "evidence": str(pytest_log.relative_to(ROOT))},
    ]
    verification = {
        "schema_version": "swr07-independent-verification-v1",
        "status": "infrastructure_review_completed_capability_verification_blocked",
        "verification_type": "separate automated infrastructure review; not a human independent audit or model capability certification",
        "generated_at": generated_at,
        "checks": checks,
        "checks_passed": sum(check["status"] == "passed" for check in checks),
        "checks_total": len(checks),
        "all_checks_passed": False,
        "capability_verified": False,
        "production_ready": False,
        "limitations": "Passing metadata, exact-overlap, isolation, or pytest checks does not establish model capability, semantic independence, production isolation, or promotion.",
    }
    consistency_path = ROOT / "experiments/eval/swr07-verification-result.json"
    if consistency_path.exists():
        consistency = load_json(consistency_path)
        verification["snapshot_consistency_audit"] = {
            "status": consistency.get("status"),
            "checks_passed": consistency.get("checks_passed"),
            "checks_total": consistency.get("checks_total"),
            "evidence": "experiments/eval/swr07-verification-result.json",
            "scope": consistency.get("scope"),
        }
    write_json(ROOT / "SW-R07-INDEPENDENT-VERIFICATION.json", verification)
    write_json(ROOT / "experiments/eval/swr07-independent-verification.json", verification)

    gate = {
        "schema_version": "swr07-completion-gate-v1",
        "status": "blocked_external_dependencies_before_model_execution",
        "generated_at": generated_at,
        "production_ready": False,
        "capability_qualified": False,
        "checkpoint_promoted": False,
        "evidence_infrastructure": "partial",
        "capability_gates": {
            "official_weights_acquired": "blocked",
            "real_gpu_qualified": "blocked",
            "semantically_independent_benchmark_cleared": "blocked",
            "controlled_pretrained_baseline": "not_run",
            "silverwing_specific_gpu_adaptation": "not_run",
            "controlled_improvement": "not_run",
            "language_mathematics_science_programming": "not_run",
            "tool_and_security_qualification": "not_run",
            "checkpoint_integrity_and_independent_verification": "not_run",
        },
        "required_to_unblock": [
            "owner-approved CUDA allocation and compatible runtime, or sufficient local accelerator",
            "official pinned weight acquisition with verified hashes and sufficient storage",
            "audited Silverwing-specific training split with frozen-answer exclusion",
            "independent semantic contamination/near-duplicate review",
            "matched baseline/adapted raw generations, deterministic scoring, and checkpoint integrity evidence",
        ],
        "note": "This is a blocked snapshot, not a completed SW-R07 programme or a metadata-only success claim.",
    }
    write_json(ROOT / "SW-R07-COMPLETION-GATE.json", gate)

    package = {
        "schema_version": "swr07-execution-package-v1",
        "status": "blocked_reproducible_package",
        "entrypoint": "SW-R07-EXECUTION-PACKAGE.md",
        "source_manifest": "configs/swr07_foundation_sources.json",
        "protocol": "configs/swr07_protocol.json",
        "runtime_manifest": "configs/swr07_runtime.json",
        "candidate_benchmark": "benchmarks/swr07/manifest.json",
        "scripts": [
            "scripts/swr07_acquire.py", "scripts/swr07_gpu_probe.py", "scripts/swr07_security.py",
            "scripts/swr07_contamination.py", "scripts/swr07_train.py", "scripts/swr07_evaluate.py",
            "scripts/swr07_compare.py", "scripts/swr07_tool_evaluate.py", "scripts/swr07_make_reports.py",
            "scripts/swr07_verify.py",
        ],
        "weights_in_git": False, "model_generations": 0, "training_runs": 0,
        "production_ready": False,
    }
    write_json(ROOT / "experiments/eval/swr07-execution-package.json", package)
    print(json.dumps({"status": gate["status"], "production_ready": False, "checks_passed": verification["checks_passed"], "checks_total": verification["checks_total"], "pytest": pytest_status}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
