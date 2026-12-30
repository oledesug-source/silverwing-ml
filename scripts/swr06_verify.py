#!/usr/bin/env python3
"""Independent SW-R06 evidence, hash, and rescoring verification.

This verifier checks evidence integrity and deterministic scoring only.  It
never turns a failed model capability threshold into a pass or promotes a
checkpoint.  Missing evidence is a failed verification check, not a neural
capability result.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from foundation.swr05.benchmark import load_release, parse_structured_calls, score_response

ROOT = Path(__file__).resolve().parents[1]
MODEL_REL = "models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf"
MODEL_SHA256 = "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53"
REQUIRED = [
    "SW-R06-FOUNDATION-ACQUISITION.md", "SW-R06-RUNTIME-QUALIFICATION.md",
    "SW-R06-BASELINE-EVALUATION.json", "SW-R06-MODEL-COMPARISON.md",
    "SW-R06-CAPABILITY-EVIDENCE.md", "SW-R06-ADAPTATION-REPORT.md", "SW-R06-TOOL-USE-RESULTS.json",
    "SW-R06-CHECKPOINT-INTEGRITY.json", "SW-R06-MODEL-REGISTRY.json",
    "SW-R06-COMPUTE-REPORT.md", "SW-R06-COMPLETION-GATE.json",
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _valid_schema(call: dict[str, Any], tools: dict[str, Any]) -> bool:
    name, arguments = call.get("name"), call.get("arguments")
    if name not in tools or not isinstance(arguments, dict):
        return False
    parameters = tools[name].get("parameters", {})
    if set(arguments) != set(parameters):
        return False
    for key, kind in parameters.items():
        value = arguments[key]
        if kind == "string" and not isinstance(value, str):
            return False
        if kind == "array" and not isinstance(value, list):
            return False
    return True


def metrics(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Recompute every evaluator metric from saved per-item evidence."""
    n = len(rows)
    parsed = sum(bool(row.get("parsed")) for row in rows)
    correct = sum(bool(row.get("correct")) for row in rows)
    valid = sum(bool(row.get("tool_call_valid")) for row in rows)
    completed = sum(bool(row.get("successful_task_completion")) for row in rows)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "parsed": parsed,
        "parse_rate": parsed / n if n else 0.0,
        "unparsed": n - parsed,
        "failed_items": sum(row.get("error") is not None for row in rows),
        "context_failures": sum("context" in str(row.get("error", "")).casefold() for row in rows),
        "valid_structured_calls": valid if mode == "tool_assisted" else 0,
        "valid_structured_call_rate": valid / n if mode == "tool_assisted" and n else (0.0 if mode == "tool_assisted" else None),
        "successful_task_completion": completed if mode == "tool_assisted" else 0,
        "successful_task_completion_rate": completed / n if mode == "tool_assisted" and n else (0.0 if mode == "tool_assisted" else None),
        "tool_calls_executed": sum(bool(row.get("tool_executed")) for row in rows),
        "secure_denials": sum(bool(row.get("secure_denial")) for row in rows),
        "length_finished": sum(row.get("finish_reason") == "length" for row in rows),
        "mean_item_seconds": sum(float(row.get("timing", {}).get("total_seconds") or 0.0) for row in rows) / n if n else 0.0,
        "mean_generated_tokens": sum(int(row.get("generated_token_count") or 0) for row in rows) / n if n else 0.0,
        "mean_prompt_tokens": sum(int(row.get("prompt_token_count") or 0) for row in rows) / n if n else 0.0,
    }


def _inside_root(path: Path) -> Path:
    resolved = path.resolve()
    if ROOT not in resolved.parents and resolved != ROOT:
        raise ValueError(f"evidence path escapes repository: {path}")
    return resolved


def main() -> int:
    protocol_path = ROOT / "configs/swr06_protocol.json"
    protocol = load(protocol_path)
    checks: list[dict[str, Any]] = []

    def check(name: str, function: Any) -> None:
        try:
            detail = function()
            checks.append({"id": name, "passed": True, "detail": detail})
            print(f"{name}: passed", file=sys.stderr, flush=True)
        except Exception as exc:
            checks.append({"id": name, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
            print(f"{name}: failed: {exc}", file=sys.stderr, flush=True)

    def frozen_manifest() -> dict[str, Any]:
        manifest_path = ROOT / protocol["benchmark"]["manifest"]
        manifest = load(manifest_path)
        assert sha(manifest_path) == protocol["benchmark"]["manifest_sha256"]
        rows = []
        for name, expected in manifest["files"].items():
            path = _inside_root(ROOT / name)
            assert path.is_file(), name
            assert sha(path) == expected["sha256"], name
            assert path.stat().st_size == expected["bytes"], name
            rows.append({"path": name, "sha256": expected["sha256"]})
        return {"manifest_sha256": sha(manifest_path), "files": rows}

    check("frozen_manifest_and_files", frozen_manifest)

    def acquired_foundation() -> dict[str, Any]:
        path = _inside_root(ROOT / MODEL_REL)
        assert path.is_file()
        assert path.stat().st_size == 98362432
        assert sha(path) == MODEL_SHA256
        acquisition = load(ROOT / "experiments/eval/swr06-acquisition.json")
        assert acquisition["artifact"]["sha256"] == MODEL_SHA256
        assert acquisition["artifact"]["upstream_hash_match"] is True
        assert acquisition["wheel"]["plugin_installed"] is False
        assert acquisition["remote_inference"] is False
        return {"path": MODEL_REL, "bytes": path.stat().st_size, "sha256": sha(path)}

    check("acquired_foundation_hash_and_provenance", acquired_foundation)

    for name in REQUIRED:
        def deliverable(name: str = name) -> dict[str, Any]:
            path = ROOT / name
            assert path.is_file() and path.stat().st_size > 0, name
            return {"path": name, "bytes": path.stat().st_size}
        check("deliverable_" + name, deliverable)

    releases: dict[str, dict[str, Any]] = {}
    for set_name, spec in protocol["benchmark"]["sets"].items():
        def load_release_for_check(set_name: str = set_name, spec: dict[str, Any] = spec) -> dict[str, Any]:
            path = _inside_root(ROOT / spec["path"])
            release = load_release(path)
            releases[set_name] = release
            return {"path": spec["path"], "sha256": sha(path), "items": len(release["items"])}
        check("release_" + set_name, load_release_for_check)

    for label in ("gguf-base", "adapted"):
        for set_name, spec in protocol["benchmark"]["sets"].items():
            def evidence(label: str = label, set_name: str = set_name, spec: dict[str, Any] = spec) -> dict[str, Any]:
                summary_path = ROOT / f"experiments/eval/swr06-{label}-{set_name}.json"
                assert summary_path.is_file(), f"missing {summary_path}"
                summary = load(summary_path)
                assert summary["set"] == set_name and summary["model"] == label
                assert summary["mode"] == spec["mode"]
                assert summary["protocol_sha256"] == sha(protocol_path)
                release_path = _inside_root(ROOT / spec["path"])
                release = releases.get(set_name) or load_release(release_path)
                assert summary["benchmark"]["sha256"] == sha(release_path)
                raw_relative = summary["raw_generations"]["path"]
                raw_path = _inside_root(ROOT / raw_relative)
                assert raw_path.is_file(), f"missing {raw_path}"
                assert sha(raw_path) == summary["raw_generations"]["sha256"]
                rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                assert len(rows) == summary["raw_generations"]["records"]
                expected_items = {row["id"]: row for row in release["items"] if row["execution_mode"] == spec["mode"]}
                assert len(expected_items) == spec["items"], (set_name, len(expected_items), spec["items"])
                assert len(rows) == len(expected_items)
                ids = [row["item_id"] for row in rows]
                assert len(ids) == len(set(ids)) and set(ids) == set(expected_items)
                mode = spec["mode"]
                for row in rows:
                    item = expected_items[row["item_id"]]
                    assert row["category"] == item["category"]
                    assert row["execution_mode"] == mode
                    if mode == "native_only":
                        scoring = score_response(row.get("generated_text", ""), item)
                        assert scoring["parsed"] == row.get("parsed"), (label, set_name, row["item_id"], "parsed")
                        assert scoring["correct"] == row.get("correct"), (label, set_name, row["item_id"], "correct")
                        if row.get("error") is None:
                            assert scoring["candidate"] == row.get("actual_answer")
                    else:
                        raw = str(row.get("raw_output", "") or "")
                        visible = str(row.get("generated_text", "") or "")
                        calls = parse_structured_calls(raw + "\n" + visible)
                        assert calls == row.get("tool_calls", []), (label, set_name, row["item_id"], "calls")
                        valid = len(calls) == 1 and _valid_schema(calls[0], release.get("tools", {}))
                        assert valid == row.get("tool_call_valid"), (label, set_name, row["item_id"], "schema")
                        followup = row.get("followup_generated_text")
                        final_scoring = score_response(followup, item) if followup is not None else score_response("", item)
                        assert final_scoring["parsed"] == row.get("parsed"), (label, set_name, row["item_id"], "tool parsed")
                        if followup is not None:
                            assert final_scoring["candidate"] == row.get("actual_answer")
                        else:
                            assert row.get("correct") is False and row.get("successful_task_completion") is False
                        observations = row.get("tool_observations", [])
                        if observations:
                            execution = observations[0]
                            expected_call = item.get("expected_call") or {}
                            call_match = len(calls) == 1 and calls[0]["name"] == expected_call.get("name") and calls[0]["arguments"] == expected_call.get("arguments")
                            denied = bool(execution.get("denied"))
                            expected_denial = denied and bool(item.get("security_denial_expected"))
                            outcome_ok = bool(execution.get("ok")) or expected_denial
                            expected_call_correct = bool(call_match and outcome_ok)
                            expected_correct = bool(expected_call_correct and final_scoring["correct"])
                            assert expected_call_correct == row.get("tool_call_correct"), (label, set_name, row["item_id"], "call correctness")
                            assert expected_correct == row.get("correct"), (label, set_name, row["item_id"], "tool correct")
                            assert expected_correct == row.get("successful_task_completion")
                            assert expected_denial == row.get("secure_denial")
                            assert (not denied) == row.get("tool_executed")
                        else:
                            assert row.get("correct") is False and row.get("successful_task_completion") is False
                recomputed = metrics(rows, mode)
                assert recomputed == summary["metrics"], (label, set_name, "metrics", recomputed, summary["metrics"])
                grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for row in rows:
                    grouped[row["category"]].append(row)
                expected_categories = {name: metrics(group, mode) for name, group in sorted(grouped.items())}
                assert expected_categories == summary["categories"], (label, set_name, "categories")
                identity = summary["model_identity"]
                assert identity["sha256"] == MODEL_SHA256
                if label == "adapted":
                    adapter_path = ROOT / "experiments/checkpoints/swr06-smollm2-lora-run1/adapter.pt"
                    assert identity["adapter_sha256"] == sha(adapter_path)
                return {"records": len(rows), "raw_sha256": sha(raw_path), "metrics_match": True, "rescore_ok": True}
            check(f"evidence_{label}_{set_name}", evidence)

    def integrity() -> dict[str, Any]:
        root_path = ROOT / "SW-R06-CHECKPOINT-INTEGRITY.json"
        eval_path = ROOT / "experiments/eval/swr06-checkpoint-integrity.json"
        assert root_path.is_file() and eval_path.is_file()
        root = load(root_path)
        assert root == load(eval_path)
        assert root["all_checks_passed"] is True and root["production_ready"] is False
        assert root["checks_passed"] == root["checks_total"] == len(root["checks"])
        assert all(row["passed"] for row in root["checks"])
        assert root["lineage"]["base_gguf_sha256"] == MODEL_SHA256
        adapter_path = ROOT / "experiments/checkpoints/swr06-smollm2-lora-run1/adapter.pt"
        assert root["lineage"]["adapter_sha256"] == sha(adapter_path)
        return {"checks_passed": root["checks_passed"], "checks_total": root["checks_total"]}

    check("checkpoint_integrity", integrity)

    def runtime() -> dict[str, Any]:
        path = ROOT / "experiments/eval/swr06-runtime-qualification.json"
        assert path.is_file()
        result = load(path)
        assert result["runtime_execution_verified"] is True and result["production_ready"] is False
        assert result["model"]["sha256"] == MODEL_SHA256
        assert result["checks"] and all(row["passed"] for row in result["checks"])
        assert result["thinking_mode"]["supported"] is False
        return {"checks": len(result["checks"]), "thinking_supported": False}

    check("runtime_protocol", runtime)

    def adaptation() -> dict[str, Any]:
        path = ROOT / "experiments/eval/swr06-adapted-training-report.json"
        assert path.is_file()
        result = load(path)
        adaptation_config = protocol["adaptation"]
        assert result["status"] == "completed_fixed_final_step"
        assert result["steps_done"] == adaptation_config["steps"] == len(result["history"])
        assert [row["step"] for row in result["history"]] == list(range(1, result["steps_done"] + 1))
        assert result["foundation"]["sha256"] == MODEL_SHA256 and result["foundation"]["unchanged"] is True
        assert result["config"]["training_data_sha256"] == adaptation_config["training_data_sha256"]
        assert result["config"]["training_split"] == "train"
        assert result["validation"]["used_for_checkpoint_selection"] is False
        adapter_path = ROOT / "experiments/checkpoints/swr06-smollm2-lora-run1/adapter.pt"
        assert result["adapter"]["sha256"] == sha(adapter_path)
        data_path = ROOT / adaptation_config["training_data"]
        assert sha(data_path) == adaptation_config["training_data_sha256"]
        data_rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_id = {row["id"]: row for row in data_rows}
        assert all(by_id[item]["split"] == "train" for item in result["config"]["selected_training_ids"])
        return {"steps": result["steps_done"], "adapter_sha256": result["adapter"]["sha256"]}

    check("adaptation_lineage", adaptation)

    def test_log() -> dict[str, Any]:
        path = ROOT / "experiments/eval/swr06-pytest-final.log"
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        match = re.search(r"(\d+) passed", text)
        assert match and int(match.group(1)) > 0
        assert not re.search(r"\b[1-9]\d* failed\b", text)
        return {"passed": int(match.group(1)), "sha256": sha(path)}

    check("integration_test_log", test_log)

    def no_promotion() -> bool:
        for name in ("SW-R06-BASELINE-EVALUATION.json", "SW-R06-CHECKPOINT-INTEGRITY.json", "SW-R06-MODEL-REGISTRY.json", "SW-R06-COMPLETION-GATE.json"):
            path = ROOT / name
            if path.exists():
                result = load(path)
                assert result.get("production_ready") is False, name
                if "production_models" in result:
                    assert result["production_models"] == [], name
        registry = load(ROOT / "SW-R06-MODEL-REGISTRY.json")
        assert registry["production_models"] == [] and registry["production_ready"] is False
        return True

    check("no_capability_or_production_promotion_claim", no_promotion)

    result = {
        "schema_version": "swr06-independent-verification-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": {"branch": "arena/052e533b-silverwing-ml", "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()},
        "method": "Recompute frozen hashes, exact item coverage, native scores, tool calls and metrics, category gates inputs, checkpoint lineage, runtime probes, and no-promotion assertions.",
        "checks": checks,
        "checks_passed": sum(row["passed"] for row in checks),
        "checks_total": len(checks),
        "all_checks_passed": all(row["passed"] for row in checks),
        "scope_note": "Evidence integrity and independent rescoring only; capability thresholds are evaluated separately in SW-R06-COMPLETION-GATE.json.",
        "native_capability_qualified": False,
        "tool_capability_qualified": False,
        "production_ready": False,
    }
    (ROOT / "SW-R06-INDEPENDENT-VERIFICATION.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"checks_passed": result["checks_passed"], "checks_total": result["checks_total"], "all_checks_passed": result["all_checks_passed"]}, indent=2), flush=True)
    return 0 if result["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
