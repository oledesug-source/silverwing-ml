#!/usr/bin/env python3
"""Independently audit SW-R07 blocked-snapshot consistency, not capability."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from foundation.swr07.artifacts import ROOT, load_json, sha256, write_json
from foundation.swr07.evaluation import read_items

REQUIRED_REPORTS = [
    "SW-R07-FOUNDATION-ACQUISITION.md",
    "SW-R07-GPU-QUALIFICATION.md",
    "SW-R07-BASELINE-EVALUATION.json",
    "SW-R07-TRAINING-REPORT.md",
    "SW-R07-MATHEMATICAL-QUALIFICATION.json",
    "SW-R07-GENERAL-QUALIFICATION.json",
    "SW-R07-TOOL-QUALIFICATION.json",
    "SW-R07-CHECKPOINT-INTEGRITY.json",
    "SW-R07-MODEL-REGISTRY.json",
    "SW-R07-INDEPENDENT-VERIFICATION.json",
    "SW-R07-COMPLETION-GATE.json",
]


def _walk_forbidden(value: Any, path: str = "") -> list[str]:
    violations: list[str] = []
    if isinstance(value, dict):
        for key in ("production_ready", "capability_qualified", "checkpoint_promoted"):
            if value.get(key) is True:
                violations.append(f"{path}:{key}")
        for key, child in value.items():
            violations.extend(_walk_forbidden(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            violations.extend(_walk_forbidden(child, f"{path}[{index}]"))
    return violations


def main() -> int:
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, evidence: str, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(condition), "evidence": evidence, "detail": detail})

    for name in REQUIRED_REPORTS:
        path = ROOT / name
        check(f"report:{name}", path.is_file() and path.stat().st_size > 0, name)
    json_reports = [name for name in REQUIRED_REPORTS if name.endswith(".json")]
    forbidden: list[str] = []
    for name in json_reports:
        try:
            forbidden.extend(_walk_forbidden(load_json(ROOT / name), name))
        except Exception as exc:
            check(f"json:{name}", False, name, str(exc))
    check("no_false_success_flags", not forbidden, "SW-R07-*.json", ",".join(forbidden))

    gate = load_json(ROOT / "SW-R07-COMPLETION-GATE.json")
    check("completion_gate_blocked", gate.get("status") == "blocked_external_dependencies_before_model_execution" and gate.get("production_ready") is False, "SW-R07-COMPLETION-GATE.json")
    raw = load_json(ROOT / "experiments/eval/swr07-raw-generations.json")
    check("no_raw_model_generations", raw.get("status") == "not_run" and raw.get("generations") == [], "experiments/eval/swr07-raw-generations.json")
    acquisition = load_json(ROOT / "experiments/eval/swr07-foundation-acquisition.json")
    check("weights_not_acquired", acquisition.get("weights_acquired") is False and acquisition.get("files_verified") == 0, "experiments/eval/swr07-foundation-acquisition.json")
    gpu = load_json(ROOT / "experiments/eval/swr07-gpu-qualification.json")
    check("gpu_not_qualified", gpu.get("model_qualification") is False and gpu.get("status") == "blocked_no_cuda_device", "experiments/eval/swr07-gpu-qualification.json")
    security = load_json(ROOT / "experiments/eval/swr07-security-evidence.json")
    check("security_scope_limited", security.get("passed") is True and "infrastructure security evidence" in security.get("scope", ""), "experiments/eval/swr07-security-evidence.json")

    manifest = load_json(ROOT / "benchmarks/swr07/manifest.json")
    held_out = ROOT / "benchmarks/swr07/held_out.jsonl"
    check("held_out_hash", manifest.get("held_out_sha256") == sha256(held_out), "benchmarks/swr07/manifest.json")
    try:
        native_count = len(read_items(ROOT / "benchmarks/swr07/native-items.jsonl")[1])
        tool_count = len(read_items(ROOT / "benchmarks/swr07/tool-items.jsonl")[1])
        check("native_tool_split", native_count == manifest["native_item_count"] and tool_count == manifest["tool_item_count"] and native_count + tool_count == manifest["item_count"], "benchmarks/swr07/manifest.json")
    except Exception as exc:
        check("native_tool_split", False, "benchmarks/swr07/manifest.json", str(exc))
    contamination = load_json(ROOT / "experiments/eval/swr07-contamination-audit.json")
    check("semantic_review_not_claimed", contamination.get("semantic_independence") == "unverified" and contamination.get("status") == "not_cleared_semantic_audit_incomplete", "experiments/eval/swr07-contamination-audit.json")

    pytest_log = ROOT / "experiments/eval/swr07-pytest-final.log"
    pytest_text = pytest_log.read_text(encoding="utf-8") if pytest_log.exists() else ""
    match = re.search(r"(\d+) passed", pytest_text)
    check("pytest_evidence", match is not None and int(match.group(1)) >= 340 and "failed" not in pytest_text.lower(), "experiments/eval/swr07-pytest-final.log", match.group(0) if match else "missing")

    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, text=True, capture_output=True, check=True).stdout.splitlines()
    weight_paths = [path for path in tracked if re.search(r"(swr07|models/swr07|checkpoints/swr07)", path, re.I) and path.endswith((".pt", ".gguf", ".safetensors", ".bin"))]
    check("no_tracked_swr07_weights", not weight_paths, "git ls-files", ",".join(weight_paths))

    result = {
        "schema_version": "swr07-verification-result-v1",
        "status": "passed_blocked_snapshot_consistency" if all(item["passed"] for item in checks) else "failed_snapshot_consistency",
        "checks": checks,
        "checks_passed": sum(item["passed"] for item in checks),
        "checks_total": len(checks),
        "all_checks_passed": all(item["passed"] for item in checks),
        "capability_verified": False,
        "production_ready": False,
        "scope": "Automated consistency audit only; not independent human review, model qualification, semantic independence, or production isolation.",
    }
    write_json(ROOT / "experiments/eval/swr07-verification-result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["all_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
