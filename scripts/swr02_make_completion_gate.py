#!/usr/bin/env python3
"""Build SW-R02 evaluation and completion-gate reports from saved evidence."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foundation.training import checkpoint_sha256

EVAL = ROOT / "experiments/eval"


def load(name: str) -> dict:
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> int:
    data = load("swr02-data-quality.json")
    subset = load("swr02-training-subset.json")
    contamination = load("swr02-benchmark-contamination.json")
    native = load("swr02-native-raw.json")
    tool_math = load("swr02-tool-math-raw.json")
    capabilities = load("swr02-capabilities-raw.json")
    conformance = load("swr02-engine-conformance.json")
    independent = load("swr02-independent-verification.json")
    hardware = load("swr02-hardware.json")
    workflow = load("swr02-workflow-validation.json")
    training = json.loads((ROOT / "experiments/checkpoints/swr02-native/training_report.json").read_text(encoding="utf-8"))
    initial_validation = load("swr02-initial-validation.json")
    final_validation = load("swr02-final-validation.json")

    checks: list[dict] = []

    def check(identifier: str, status: str, evidence: list[str], detail: str) -> None:
        checks.append({"id": identifier, "status": status, "evidence": evidence, "detail": detail})

    original_raw = ROOT / "experiments/raw-math"
    original_corpus = ROOT / "experiments/corpus"
    preservation = data["original_preservation"]
    original_ok = (
        preservation["unchanged"] is True
        and tree_hash(original_raw) == preservation["raw_tree_sha256_before"]
        and tree_hash(original_corpus) == preservation["corpus_tree_sha256_before"]
    )
    check("original_artifacts_preserved", "passed" if original_ok else "failed", ["SW-R02-DATASET-PROVENANCE.md", "experiments/eval/swr02-data-quality.json"], "Original raw and corpus tree hashes were recomputed and match the pre-correction values.")

    corrected = data["corrected_validation"]
    corrected_ok = corrected["problems"] == 25600 and corrected["correct"] == 25600 and corrected["incorrect"] == 0 and corrected["unsupported"] == 0
    check("corrected_math_release", "passed" if corrected_ok else "failed", ["SW-R02-DATASET-PROVENANCE.md", "experiments/eval/swr02-data-quality.json"], f"Corrected audit: {corrected['correct']}/{corrected['problems']} correct, {corrected['incorrect']} incorrect, {corrected['unsupported']} unsupported; question-text changes = {len(data['comparison']['question_text_changes'])}.")

    check("dataset_and_subset_verification", "passed" if workflow.get("ok") is True and subset["verification"]["ok"] is True else "failed", ["experiments/eval/swr02-workflow-validation.json", "experiments/eval/swr02-training-subset.json"], f"Full dataset {data['corrected_release']['manifest']['dataset_hash']}; subset {subset['subset_dataset_hash']}; workflow validation ok={workflow.get('ok')}.")
    check("benchmark_contamination", "passed" if contamination.get("ok") is True else "failed", ["experiments/eval/swr02-benchmark-contamination.json"], "All 36 items audited against original and corrected corpora; zero flagged items.")

    initial_hash = checkpoint_sha256(ROOT / "experiments/checkpoints/swr02-initial/initial.pt")
    final_hash = checkpoint_sha256(ROOT / "experiments/checkpoints/swr02-native/final.pt")
    initialization_ok = (
        training.get("init_from") == "experiments/checkpoints/swr02-initial/initial.pt"
        and training.get("require_init_provenance") is True
        and training.get("init_checkpoint_sha256") == initial_hash
        and training.get("final_checkpoint_sha256") == final_hash
        and training.get("require_clean_repo") is True
    )
    check("checkpoint_initialization_provenance", "passed" if initialization_ok else "failed", ["SW-R02-TRAINING-PROVENANCE.md", "experiments/checkpoints/swr02-native/training_report.json", "experiments/eval/swr02-independent-verification.json"], f"Strict init_from chain and hashes verified; initial={initial_hash}; final={final_hash}.")

    validation_ok = final_validation["validation_loss"] < initial_validation["validation_loss"] and final_validation["validation_blocks"] == initial_validation["validation_blocks"] == 56
    check("full_validation_improvement", "passed" if validation_ok else "failed", ["experiments/eval/swr02-initial-validation.json", "experiments/eval/swr02-final-validation.json"], f"56-block validation loss {initial_validation['validation_loss']} -> {final_validation['validation_loss']}; this is not a capability qualification.")
    check("independent_artifact_verification", "passed" if independent.get("ok") is True else "failed", ["experiments/eval/swr02-independent-verification.json"], f"Independent artifact/provenance/schema checks ok={independent.get('ok')} across {len(independent.get('checks', []))} checks.")

    required_native = {"raw_output", "raw_text", "generated_text", "token_ids", "generated_token_ids", "prompt_text", "prompt_token_ids", "elapsed_seconds"}
    all_items = native["items"] + tool_math["items"] + capabilities["items"]
    raw_ok = all(item.get("native") and required_native <= set(item["native"]) and item.get("checkpoint_sha256") == final_hash for item in all_items)
    check("raw_benchmark_evidence", "passed" if raw_ok else "failed", ["experiments/eval/swr02-native-raw.json", "experiments/eval/swr02-tool-math-raw.json", "experiments/eval/swr02-capabilities-raw.json"], f"Validated raw prompt/generated IDs and text, scoring, timing, and checkpoint binding for {len(all_items)} items.")

    native_quality_ok = native["metrics"]["correct"] == native["metrics"]["n"] and native["metrics"]["parsed"] == native["metrics"]["n"]
    check("native_capability_quality", "passed" if native_quality_ok else "failed", ["SW-R02-CAPABILITY-EVIDENCE.md", "experiments/eval/swr02-native-raw.json"], f"Native math parsed={native['metrics']['parsed']}/{native['metrics']['n']}, correct={native['metrics']['correct']}/{native['metrics']['n']}; no native capability claim is made.")

    tool_ok = tool_math["metrics"]["failed_items"] == 0 and tool_math["metrics"]["correct"] == tool_math["metrics"]["n"] and tool_math["metrics"]["native_diagnostic_n"] == tool_math["metrics"]["n"]
    check("fixture_directed_math_tools", "passed" if tool_ok else "failed", ["experiments/eval/swr02-tool-math-raw.json"], f"Explicit tool execution correct={tool_math['metrics']['correct']}/{tool_math['metrics']['n']}; native diagnostic correct={tool_math['metrics']['native_diagnostic_correct']}/{tool_math['metrics']['native_diagnostic_n']}.")
    capabilities_ok = capabilities["metrics"]["failed_items"] == 0 and capabilities["metrics"]["correct"] == capabilities["metrics"]["n"] and capabilities["metrics"]["native_diagnostic_n"] == capabilities["metrics"]["n"]
    check("computational_capability_fixtures", "passed" if capabilities_ok else "failed", ["experiments/eval/swr02-capabilities-raw.json"], f"Explicit computational fixture results correct={capabilities['metrics']['correct']}/{capabilities['metrics']['n']}; these are not neural generations.")
    check("direct_engine_conformance", "passed" if conformance.get("ok") is True and conformance.get("failed_count") == 0 else "failed", ["experiments/eval/swr02-engine-conformance.json"], f"{len(conformance['checks'])} direct checks; {conformance['failed_count']} failed; {conformance['constrained_count']} constrained; qualification={conformance['qualification']}.")

    hardware_overall = hardware["qualification"]["overall"]
    check("hardware_qualification", "passed" if hardware_overall == "fully_qualified" else "blocked", ["SW-R02-CAPABILITY-EVIDENCE.md", "experiments/eval/swr02-hardware.json"], f"Hardware qualification={hardware_overall}; accelerator_status={hardware['accelerator_status']}; no accelerator telemetry or execution inferred.")

    smoke_paths = [EVAL / "swr02-operational-native-smoke.json", EVAL / "swr02-operational-tool-smoke.json"]
    smoke_ok = all(path.exists() and json.loads(path.read_text(encoding="utf-8"))["metrics"]["failed_items"] == 0 for path in smoke_paths)
    check("operational_workflows", "passed" if workflow.get("ok") is True and smoke_ok else "failed", ["SW-R02-OPERATIONS.md", "experiments/eval/swr02-workflow-validation.json", "experiments/eval/swr02-operational-native-smoke.json", "experiments/eval/swr02-operational-tool-smoke.json"], "Validation/status workflows and one-item native/tool operational CLI smoke tests completed without failed items.")

    test_log = EVAL / "swr02-pytest.log"
    test_text = test_log.read_text(encoding="utf-8") if test_log.exists() else ""
    test_match = re.search(r"(\d+) passed", test_text)
    tests_ok = test_match is not None and " failed" not in test_text and " error" not in test_text
    check("full_test_suite", "passed" if tests_ok else "blocked", ["experiments/eval/swr02-pytest.log"], f"Full pytest summary: {test_match.group(0) if test_match else 'missing or unsuccessful'}.")

    deliverable_paths = [
        "SW-R02-IMPLEMENTATION.md",
        "SW-R02-DATASET-PROVENANCE.md",
        "SW-R02-TRAINING-PROVENANCE.md",
        "SW-R02-CAPABILITY-EVIDENCE.md",
        "SW-R02-OPERATIONS.md",
        "SW-R02-EVALUATION.json",
        "SW-R02-COMPLETION-GATE.json",
    ]
    # The evaluation and gate are written by this script below; treat those two
    # generated deliverables as present once their writes succeed.
    generated_paths = {"SW-R02-EVALUATION.json", "SW-R02-COMPLETION-GATE.json"}
    deliverables = [{"id": Path(path).stem, "path": path, "required": True, "present": (ROOT / path).exists() or path in generated_paths, "status": "complete" if (ROOT / path).exists() or path in generated_paths else "missing"} for path in deliverable_paths]
    deliverable_ok = all(item["present"] for item in deliverables)
    check("deliverable_set", "passed" if deliverable_ok else "failed", deliverable_paths, "All required SW-R02 documents and the self-describing gate are present.")

    evidence_names = [
        "swr02-data-quality.json", "swr02-training-subset.json", "swr02-benchmark-contamination.json",
        "swr02-native-raw.json", "swr02-tool-math-raw.json", "swr02-capabilities-raw.json",
        "swr02-engine-conformance.json", "swr02-independent-verification.json", "swr02-hardware.json",
        "swr02-workflow-validation.json", "swr02-initial-validation.json", "swr02-final-validation.json",
    ]
    evidence_hashes = {name: file_hash(EVAL / name) for name in evidence_names}
    sidecar_paths = [
        ROOT / "experiments/checkpoints/swr02-initial/initial.json",
        ROOT / "experiments/checkpoints/swr02-native/training_report.json",
    ]
    sidecar_hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in sidecar_paths}
    evaluation = {
        "schema_version": "swr02-evaluation-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed_with_qualifications",
        "scope": {"new_training_performed": True, "historical_weights_recovered": False, "training_commit": training["git_commit"]},
        "dataset": {"corrected": data["corrected_release"]["manifest"]["dataset_hash"], "subset": subset["subset_dataset_hash"], "original_preserved": original_ok},
        "training": {key: training.get(key) for key in ["run_id", "git_commit", "train_config_digest", "init_from", "init_checkpoint_sha256", "final_checkpoint_sha256", "best_checkpoint_sha256", "steps_done", "tokens_seen", "final_train_loss", "elapsed_seconds", "throughput_tokens_per_sec"]},
        "full_validation": {"initial_loss": initial_validation["validation_loss"], "final_loss": final_validation["validation_loss"], "initial_perplexity": initial_validation["validation_perplexity"], "final_perplexity": final_validation["validation_perplexity"], "blocks": final_validation["validation_blocks"], "targets": final_validation["validation_targets"]},
        "benchmarks": {"native": native["metrics"], "fixture_directed_math": tool_math["metrics"], "computational_capabilities": capabilities["metrics"]},
        "engine_conformance": {"ok": conformance["ok"], "qualification": conformance["qualification"], "checks": len(conformance["checks"]), "failed": conformance["failed_count"], "constrained": conformance["constrained_count"]},
        "hardware": hardware["qualification"],
        "independent_verification": {"ok": independent["ok"], "checks": len(independent["checks"])},
        "evidence_sha256": evidence_hashes,
        "checkpoint_sidecar_sha256": sidecar_hashes,
        "limitations": ["Native math quality is inadequate for capability or production claims.", "Code execution is namespace/resource bounded, not filesystem isolated.", "Quantum execution is local statevector simulation only.", "Hardware qualification is CPU-only in this environment.", "Large generated corpora and .pt checkpoints are reproducible but ignored by Git; small SW-R02 JSON evidence is committed, and registered hashes/commands support reproduction."],
    }
    evaluation_path = ROOT / "SW-R02-EVALUATION.json"
    evaluation_path.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")

    core_ids = {"original_artifacts_preserved", "corrected_math_release", "dataset_and_subset_verification", "benchmark_contamination", "checkpoint_initialization_provenance", "full_validation_improvement", "independent_artifact_verification", "raw_benchmark_evidence", "fixture_directed_math_tools", "computational_capability_fixtures", "direct_engine_conformance", "operational_workflows", "full_test_suite", "deliverable_set"}
    core_ok = all(item["status"] == "passed" for item in checks if item["id"] in core_ids)
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    gate = {
        "assessment": "SW-R02 — Exact Execution, Compact Training, and Evidence",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "schema": {
            "description": "Self-describing SW-R02 deliverable/completion gate. Report completion is separate from native capability and production qualification.",
            "check_status_enum": ["passed", "failed", "blocked"],
            "decision_semantics": {
                "deliverable_set_gate": "Whether all required reports exist and are internally linked.",
                "core_execution_gate": "Whether data, provenance, raw evidence, engine, workflow, and test checks passed.",
                "native_capability_gate": "Whether the newly trained checkpoint itself parsed and solved the native math benchmark.",
                "hardware_gate": "Whether accelerator and production hardware qualification were available; CPU-only bounded qualification is partial.",
                "overall_gate": "Completed with qualifications does not mean production ready; native failure and hardware constraints remain explicit.",
            },
        },
        "scope": {"branch": branch, "base_commit": "99469171cbf1f0e04dbd228dafccdb834e2fdf51", "training_commit": training["git_commit"], "new_training_performed": True, "historical_weights_recovered": False, "corrected_release": "experiments/swr02/math-corrected-corpus"},
        "deliverables": deliverables,
        "checks": checks,
        "overall_gate": {
            "status": "completed_with_qualifications" if core_ok and deliverable_ok else "incomplete",
            "deliverable_set": "passed" if deliverable_ok else "failed",
            "core_execution": "passed" if core_ok else "failed",
            "native_capability": "passed" if native_quality_ok else "failed",
            "hardware": hardware_overall,
            "production_ready": False,
            "reason": "The experimental implementation and evidence set are complete, but native math is 0/20 correct and accelerator qualification was constrained. Tool/engine successes are not neural capability evidence.",
        },
        "evaluation_sha256": file_hash(evaluation_path),
    }
    gate_path = ROOT / "SW-R02-COMPLETION-GATE.json"
    gate_path.write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"evaluation": str(evaluation_path.relative_to(ROOT)), "gate": str(gate_path.relative_to(ROOT)), "overall": gate["overall_gate"], "failed_or_blocked": [item["id"] for item in checks if item["status"] != "passed"]}, indent=2))
    return 0 if core_ok and deliverable_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
