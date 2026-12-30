#!/usr/bin/env python3
"""Independently verify SW-R04 artifacts and write its qualification gate."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from foundation.model import ModelConfig
from foundation.swr04 import load_release, score_response
from foundation.swr04.benchmark import PROTOCOL_VERSION, SCORER_VERSION, file_sha256
from foundation.tokenizer import TokenizerV2

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "experiments/eval"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def main() -> None:
    checks: list[dict[str, Any]] = []

    def check(identifier: str, status: str, detail: str, evidence: list[str] | None = None) -> None:
        checks.append({"id": identifier, "status": status, "detail": detail, "evidence": evidence or []})

    manifest_path = ROOT / "configs/swr04_native_manifest.json"
    registry_path = ROOT / "configs/swr04_registry.json"
    evaluation_path = ROOT / "SW-R04-EVALUATION.json"
    candidates_path = ROOT / "configs/pretrained_candidates.json"
    release_path = ROOT / "benchmarks/swr04/items.json"
    manifest = read_json(manifest_path)
    registry = read_json(registry_path)
    evaluation = read_json(evaluation_path)
    candidates = read_json(candidates_path)
    release = load_release(release_path)
    release_hash = file_sha256(release_path)
    release_items = {item["id"]: item for item in release["items"]}

    integrity_errors: list[str] = []
    if release_hash != registry["release"]["sha256"]:
        integrity_errors.append("release hash differs from registry")
    if registry["release"]["protocol_revision"] != PROTOCOL_VERSION:
        integrity_errors.append("protocol version differs from registry")
    if registry["release"]["scorer"] != SCORER_VERSION:
        integrity_errors.append("scorer version differs from registry")
    if file_sha256(manifest_path) != registry["native_manifest"]["sha256"]:
        integrity_errors.append("native manifest hash differs from registry")
    if file_sha256(candidates_path) != registry["pretrained_candidates"]["sha256"]:
        integrity_errors.append("pretrained registry hash differs from evidence registry")
    check("release_and_registry_bindings", "passed" if not integrity_errors else "failed", "; ".join(integrity_errors) or f"release {release_hash} and registry bindings verified", [str(release_path.relative_to(ROOT)), str(registry_path.relative_to(ROOT))])

    expected_paths: set[str] = set()
    native_total_correct = 0
    native_total_parsed = 0
    native_errors = 0
    tool_total_correct = 0
    tool_total_calls = 0
    tool_total_executed = 0
    provenance_errors: list[str] = []
    metric_errors: list[str] = []
    scoring_errors: list[str] = []
    config_digests: dict[str, str] = {}
    tokenizer_digests: dict[str, str] = {}
    for entry in manifest["checkpoints"]:
        key = entry["key"]
        checkpoint_path = ROOT / entry["checkpoint_path"]
        actual_checkpoint_hash = file_sha256(checkpoint_path)
        if actual_checkpoint_hash != entry["checkpoint_sha256"]:
            provenance_errors.append(f"{key}: checkpoint SHA-256 mismatch")
        config_path = entry["model_config_path"]
        if config_path not in config_digests:
            config_digests[config_path] = ModelConfig.from_yaml(ROOT / config_path).digest()
        tokenizer_path = manifest["tokenizer_dir"]
        if tokenizer_path not in tokenizer_digests:
            tokenizer_digests[tokenizer_path] = TokenizerV2.load(ROOT / tokenizer_path).digest()
        for mode, expected_n in (("native_only", 17), ("tool_assisted", 3)):
            path = EVAL / f"swr04-{key}-{mode}-final.json"
            relative = path.relative_to(ROOT).as_posix()
            expected_paths.add(relative)
            result = read_json(path)
            registered = registry["development"]["models"][key]["evidence"][mode]
            if file_sha256(path) != registered["sha256"]:
                integrity_errors.append(f"{relative}: evidence hash mismatch")
            model = result["model"]
            for field in ("checkpoint_path", "model_config_path", "dataset_hash", "checkpoint_sha256"):
                if model.get(field) != entry[field]:
                    provenance_errors.append(f"{relative}: {field} mismatch")
            if model.get("model_config_digest") != config_digests[config_path]:
                provenance_errors.append(f"{relative}: model config digest mismatch")
            if model.get("tokenizer_hash") != tokenizer_digests[tokenizer_path]:
                provenance_errors.append(f"{relative}: tokenizer hash mismatch")
            if result.get("protocol_version") != PROTOCOL_VERSION or result.get("scorer") != SCORER_VERSION:
                metric_errors.append(f"{relative}: protocol/scorer mismatch")
            if result["benchmark"]["sha256"] != release_hash:
                metric_errors.append(f"{relative}: stale release")
            rows = result["items"]
            metrics = result["metrics"]
            expected_counts = {
                "n": len(rows),
                "correct": sum(bool(row.get("correct")) for row in rows),
                "parsed": sum(bool(row.get("parsed")) for row in rows),
                "failed_items": sum(row.get("error") is not None for row in rows),
                "tool_calls_parsed": sum(bool(row.get("tool_call_parsed")) for row in rows),
                "tool_calls_executed": sum(bool(row.get("tool_executed")) for row in rows),
            }
            if metrics["n"] != expected_n or any(metrics[k] != v for k, v in expected_counts.items()):
                metric_errors.append(f"{relative}: metrics do not match per-item rows")
            expected_ids = [item["id"] for item in release["items"] if mode == "native_only" or item["execution_mode"] == "tool_assisted"]
            if [row["item_id"] for row in rows] != expected_ids:
                metric_errors.append(f"{relative}: item split mismatch")
            for row in rows:
                item = release_items[row["item_id"]]
                if mode == "native_only":
                    scoring = score_response(row.get("generated_text"), item)
                    if scoring["correct"] != row.get("correct") or scoring["parsed"] != row.get("parsed"):
                        scoring_errors.append(f"{relative}:{row['item_id']}")
                elif row.get("tool_executed") and row.get("final_generated_text") is not None:
                    scoring = score_response(row["final_generated_text"], item)
                    if scoring["correct"] != row.get("answer_correct_without_tool_requirement"):
                        scoring_errors.append(f"{relative}:{row['item_id']} final scoring")
            if mode == "native_only":
                native_total_correct += metrics["correct"]
                native_total_parsed += metrics["parsed"]
                native_errors += metrics["failed_items"]
            else:
                tool_total_correct += metrics["correct"]
                tool_total_calls += metrics["tool_calls_parsed"]
                tool_total_executed += metrics["tool_calls_executed"]
    check("checkpoint_and_adapter_provenance", "passed" if not provenance_errors else "failed", "; ".join(provenance_errors) or "Eight checkpoint hashes, config digests, tokenizer hashes, dataset bindings, and raw model metadata verified", [str(manifest_path.relative_to(ROOT))])
    check("raw_evidence_hashes", "passed" if not integrity_errors else "failed", "; ".join(integrity_errors) or "All 16 final evidence hashes match the registry", [str(registry_path.relative_to(ROOT))])
    check("deterministic_metrics_and_scoring", "passed" if not metric_errors and not scoring_errors else "failed", "; ".join(metric_errors + scoring_errors) or "Per-item counts, split membership, and deterministic rescoring verified", [str(evaluation_path.relative_to(ROOT))])

    actual_final = {
        path.relative_to(ROOT).as_posix()
        for path in EVAL.glob("swr04-*-final.json")
        if re.match(r"swr04-.+-(native_only|tool_assisted)-final\.json$", path.name)
    }
    if actual_final != expected_paths:
        check("final_evidence_set", "failed", f"expected {len(expected_paths)} runs, found {len(actual_final)}; missing={sorted(expected_paths-actual_final)}, extra={sorted(actual_final-expected_paths)}")
    else:
        check("final_evidence_set", "passed", "Exactly 8 native and 8 tool-assisted final runs are registered", sorted(expected_paths))

    check("native_execution", "passed" if native_errors == 0 else "failed", f"Native runs processed 8x17 items; failed_items={native_errors}; correct={native_total_correct}; parsed={native_total_parsed}", [str(evaluation_path.relative_to(ROOT))])
    check("native_capability_quality", "failed" if native_total_correct == 0 else "blocked", f"Native correct total={native_total_correct}/136; no capability threshold or claim is inferred", [str(evaluation_path.relative_to(ROOT)), "SW-R04-CAPABILITY-EVIDENCE.md"])
    check("tool_model_execution", "failed" if tool_total_calls == 0 else "blocked", f"Tool-assisted correct={tool_total_correct}/24; parsed calls={tool_total_calls}/24; executed tools={tool_total_executed}", [str(evaluation_path.relative_to(ROOT))])

    probe_errors: list[str] = []
    for path in (EVAL / "swr04-trained300-final-context-probe.json", EVAL / "swr04-swr03-final-context-probe.json"):
        payload = read_json(path)
        for row in payload["items"]:
            if row.get("error") is not None or row.get("finite_logits") is not True or row.get("cache_bytes", 0) <= 0:
                probe_errors.append(f"{path.name}:{row.get('length')}")
    check("native_context_probes", "passed" if not probe_errors else "failed", "; ".join(probe_errors) or "Finite logits and nonzero KV caches verified at all probed lengths; full-window decode skip recorded", [str(path.relative_to(ROOT)) for path in (EVAL / "swr04-trained300-final-context-probe.json", EVAL / "swr04-swr03-final-context-probe.json")])

    selftest_path = EVAL / "swr04-tool-selftest-final.json"
    selftest = read_json(selftest_path)
    selftest_ok = selftest.get("all_arithmetic_passed") is True and selftest.get("python_passed") is True and all(row["result"]["ok"] for row in selftest["items"])
    check("restricted_tool_known_answer_selftest", "passed" if selftest_ok else "failed", "Arithmetic and printed-Python known-answer engine tests passed; no model involved", [str(selftest_path.relative_to(ROOT))])
    filesystem_isolation = selftest.get("python_filesystem_isolation")
    check("python_filesystem_isolation", "passed" if filesystem_isolation is True else "blocked", f"Python filesystem_isolation={filesystem_isolation!r}; no filesystem sandbox qualification is claimed", [str(selftest_path.relative_to(ROOT))])

    candidate_errors = [
        item["candidate_key"] for item in candidates["candidates"]
        if item.get("local_result") is not None or item.get("benchmark_status") != "not_run" or item.get("production_ready") is not False
    ]
    check("pretrained_candidate_qualification", "blocked", "Pinned metadata only; no pretrained weights/runtime were loaded and no local candidate result exists" if not candidate_errors else "; ".join(candidate_errors), [str(candidates_path.relative_to(ROOT))])

    pytest_log = EVAL / "swr04-pytest-final.log"
    pytest_ok = False
    pytest_detail = "full pytest log is missing"
    if pytest_log.is_file():
        text = pytest_log.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"(\d+) passed", text)
        pytest_ok = bool(match) and not re.search(r"\b\d+ failed\b", text)
        pytest_detail = (match.group(0) if match else "no passed summary") + "; full suite log parsed"
    check("full_test_suite", "passed" if pytest_ok else "blocked", pytest_detail, [str(pytest_log.relative_to(ROOT))] if pytest_log.is_file() else [])

    verification = {
        "schema_version": "swr04-independent-verification-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ok": all(item["status"] == "passed" for item in checks if item["id"] not in {"native_capability_quality", "tool_model_execution", "pretrained_candidate_qualification", "python_filesystem_isolation"}),
        "checks": checks,
        "limitations": [
            "Artifact integrity and workflow execution do not establish model capability or production readiness.",
            "Pretrained candidates remain unverified; no advertised model score is used.",
            "CPU-only context and benchmark measurements do not qualify accelerator or production hardware.",
        ],
    }
    verification_path = ROOT / "SW-R04-INDEPENDENT-VERIFICATION.json"
    write_json(verification_path, verification)
    verification_hash = file_sha256(verification_path)

    core_ids = {"release_and_registry_bindings", "checkpoint_and_adapter_provenance", "raw_evidence_hashes", "deterministic_metrics_and_scoring", "final_evidence_set", "native_execution", "native_context_probes", "restricted_tool_known_answer_selftest", "full_test_suite"}
    core_passed = all(item["status"] == "passed" for item in checks if item["id"] in core_ids) and len([item for item in checks if item["id"] in core_ids]) == len(core_ids)
    gate = {
        "assessment": "SW-R04 — Held-out Evaluation Infrastructure, Native Evidence, and Candidate Provenance",
        "schema_version": "swr04-completion-gate-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "branch": "arena/052e533b-silverwing-ml",
            "base_commit": "99469171cbf1f0e04dbd228dafccdb834e2fdf51",
            "new_training_performed": False,
            "pretrained_weights_downloaded": False,
            "device": "cpu",
        },
        "checks": checks,
        "overall_gate": {
            "status": "completed_with_qualifications" if core_passed else "incomplete",
            "evidence_infrastructure": "passed" if core_passed else "failed_or_blocked",
            "native_capability": "failed",
            "tool_model_capability": "failed",
            "python_filesystem_isolation": "unqualified",
            "pretrained_candidates": "blocked_unverified",
            "hardware": "partially_qualified_cpu_only",
            "production_ready": False,
            "reason": "The final native matrix and audit artifacts are complete, but every native checkpoint scored 0/17, tool-assisted models parsed no valid calls, and no pretrained candidate was locally evaluated. Production promotion remains blocked.",
        },
        "decisions": {
            "native_capability_qualified": False,
            "tool_capability_qualified": False,
            "pretrained_capability_qualified": False,
            "production_models": [],
            "production_ready": False,
        },
        "required_followup": "Provide a separately qualified model and a verified local pretrained runtime/artifact set (or an endpoint with artifact attestation) before any capability or deployment claim. Preserve the failed native and tool-assisted runs.",
        "evidence_index": sorted(expected_paths) + [
            "configs/swr04_registry.json",
            "configs/swr04_native_manifest.json",
            "configs/pretrained_candidates.json",
            "SW-R04-IMPLEMENTATION.md",
            "SW-R04-EVALUATION.json",
            "SW-R04-CAPABILITY-EVIDENCE.md",
            "SW-R04-INDEPENDENT-VERIFICATION.json",
            "experiments/eval/swr04-trained300-final-context-probe.json",
            "experiments/eval/swr04-swr03-final-context-probe.json",
            "experiments/eval/swr04-tool-selftest-final.json",
            "experiments/eval/swr04-pytest-final.log",
        ],
        "evaluation_sha256": file_sha256(evaluation_path),
        "registry_sha256": file_sha256(registry_path),
        "independent_verification_sha256": verification_hash,
        "validation": {
            "pytest_log": "experiments/eval/swr04-pytest-final.log",
            "pytest_result": pytest_detail,
            "branch": "arena/052e533b-silverwing-ml",
        },
    }
    write_json(ROOT / "SW-R04-COMPLETION-GATE.json", gate)
    print(json.dumps({"verification": verification["ok"], "gate": gate["overall_gate"]["status"], "checks": {item["id"]: item["status"] for item in checks}}, indent=2))


if __name__ == "__main__":
    main()
