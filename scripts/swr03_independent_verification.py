#!/usr/bin/env python3
"""Independently verify SW-R03 artifacts, bindings, metrics, and workflows."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from foundation.model import ModelConfig, build_model
from foundation.swr03 import ModelRegistry
from foundation.swr03.benchmark import SCORER_VERSION, load_items
from foundation.swr03.training import Swr03TrainingConfig, load_records
from foundation.tokenizer import TokenizerV2
from foundation.training import checkpoint_sha256, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
OLD_HELDOUT_HASH = "2a74a65784abf23ac48a71416dd31697d8f2a21ccdda42892bb7fb51211003f5"


def _path(relative: str) -> Path:
    return ROOT / relative


def _json(relative: str) -> Any:
    return json.loads(_path(relative).read_text(encoding="utf-8"))


def _sha(relative: str) -> str:
    digest = hashlib.sha256()
    with _path(relative).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def main() -> None:
    checks: list[dict[str, Any]] = []

    def check(identifier: str, function: Callable[[], str]) -> None:
        try:
            detail = function()
            checks.append({"id": identifier, "status": "passed", "detail": detail, "evidence": []})
        except Exception as exc:
            checks.append({
                "id": identifier,
                "status": "failed",
                "detail": f"{type(exc).__name__}: {exc}",
                "evidence": [],
            })

    def json_parse() -> str:
        paths = sorted(_path("experiments/eval").glob("swr03-*.json"))
        paths += sorted(ROOT.glob("SW-R03-*.json"))
        for path in paths:
            json.loads(path.read_text(encoding="utf-8"))
        return f"parsed {len(paths)} SW-R03 JSON artifacts"

    def dataset() -> str:
        manifest = _json("benchmarks/swr03/manifest.json")
        assert _sha(manifest["training_path"]) == manifest["training_sha256"]
        assert _sha(manifest["heldout_path"]) == manifest["heldout_sha256"]
        records = load_records(manifest["training_path"])
        items = load_items(manifest["heldout_path"])
        assert len(records) == 35 and len(items) == 12
        assert len({row["id"] for row in records}) == len(records)
        assert len({row["id"] for row in items}) == len(items)
        train = {_normalized(row["instruction"]) for row in records if row["split"] == "train"}
        validation = {_normalized(row["instruction"]) for row in records if row["split"] == "validation"}
        heldout = {_normalized(row["prompt"]) for row in items}
        assert not (train & validation or train & heldout or validation & heldout)
        assert manifest["split_disjointness"]["ok"] is True
        assert manifest["existing_swr02_exact_prompt_overlap"] == []
        for audit in manifest["corpus_contamination_audits"].values():
            if audit.get("available"):
                assert audit["ok"] is True and audit["flagged_count"] == 0
        return "dataset hashes, 35 training/validation records, 12 held-out items, split and corpus audits verified"

    def training() -> str:
        report = _json("experiments/checkpoints/swr03-native/training_report.json")
        cfg = Swr03TrainingConfig.from_yaml("configs/swr03_training.yaml")
        assert report["config_digest"] == cfg.digest()
        assert report["require_clean_repo"] is True
        assert report["steps_done"] == 120 and report["tokens_seen"] == 30720
        assert report["dataset_hash"] == _sha(cfg.dataset_path)
        assert report["init_checkpoint_sha256"] == _sha(cfg.init_from)
        assert report["final_checkpoint_sha256"] == _sha(report["final_checkpoint"])
        assert report["best_checkpoint_sha256"] == _sha(report["best_checkpoint"])
        assert report["telemetry_sha256"] == _sha(report["telemetry_path"])
        assert report["production_ready"] is False and report["native_capability_qualified"] is False
        subprocess.run(["git", "cat-file", "-e", report["git_commit"]], cwd=ROOT, check=True, capture_output=True)
        return f"training commit {report['git_commit']}, 120 steps, hashes and provenance verified"

    def checkpoint_hashes() -> str:
        report = _json("experiments/checkpoints/swr03-native/training_report.json")
        assert _sha(report["init_from"]) == report["init_checkpoint_sha256"]
        large = _json("experiments/eval/swr03-checkpoint-strict.json")
        assert large["checkpoint_unchanged"] is True
        assert _sha(large["checkpoint"]) == large["checkpoint_sha256_before"] == large["checkpoint_sha256_after"]
        failed = _json("experiments/eval/swr03-training-attempt-1.json")
        for artifact in failed["artifacts"]:
            path = _path(artifact["path"])
            assert path.stat().st_size == artifact["bytes"]
            assert _sha(artifact["path"]) == artifact["sha256"]
        return "initial/final/best, large checkpoint, and preserved failed-attempt hashes verified without large model loading"

    def compact_strict() -> str:
        validation = _json("experiments/eval/swr03-validation.json")
        for side in ("initial", "final"):
            assert validation[side]["strict_load"] is True
            assert validation[side]["finite_logits"] is True
            assert validation[side]["full_validation"]["blocks"] == 10
            assert validation[side]["full_validation"]["targets"] == 38
        report = _json("experiments/checkpoints/swr03-native/training_report.json")
        cfg = ModelConfig.from_yaml(report["model_config_path"])
        tokenizer = TokenizerV2.load("experiments/tokenizer")
        model = build_model(cfg)
        load_checkpoint(
            report["final_checkpoint"], model, None, "cpu",
            expected_model_config_digest=cfg.digest(),
            expected_tokenizer_hash=tokenizer.digest(),
            expected_dataset_hash=report["dataset_hash"],
            expected_checkpoint_sha256=report["final_checkpoint_sha256"],
            require_provenance=True,
        )
        del model
        gc.collect()
        return "full validation bindings and an independent strict compact-final load verified"

    def benchmarks() -> str:
        heldout_hash = _sha("benchmarks/swr03/heldout.jsonl")
        expected = {
            "baseline": ("experiments/eval/swr03-baseline-heldout-v2.json", "ea447c5890a74e176c0f3c0fafc2c31a1c0fbb44105734f04bea20056c9a21d6"),
            "adapted": ("experiments/eval/swr03-adapted-heldout-v2.json", "970c9db587e0690dcbb70a54f1a7ee6110eb3cb87e5b91e074e271e9077d3ba3"),
        }
        details = []
        for name, (relative, checkpoint_hash) in expected.items():
            report = _json(relative)
            assert report["configuration"]["benchmark_sha256"] == heldout_hash
            assert report["configuration"]["scorer"] == SCORER_VERSION
            assert report["configuration"]["external_tools_used"] is False
            items = report["items"]
            assert len(items) == 12
            parsed = sum(bool((item.get("parsing") or {}).get("parsed")) for item in items)
            correct = sum(bool(item.get("correctness")) for item in items)
            failed = sum(item.get("error") is not None for item in items)
            metrics = report["metrics"]
            assert metrics["n"] == 12 and metrics["parsed"] == parsed and metrics["correct"] == correct
            assert metrics["failed_items"] == failed
            assert math.isclose(metrics["accuracy"], correct / 12)
            assert math.isclose(metrics["parse_rate"], parsed / 12)
            assert correct == 0
            for item in items:
                ids = item.get("token_ids")
                assert isinstance(ids, list) and len(ids) <= report["configuration"]["max_new_tokens"]
                assert isinstance(item.get("prompt_token_ids"), list) and item["prompt_token_ids"]
                assert item["checkpoint_sha256"] == checkpoint_hash
                assert item["native"]["token_ids"] == ids
            details.append(f"{name}: parsed={parsed}/12 correct={correct}/12")
        for relative in ("experiments/eval/swr03-baseline-heldout.json", "experiments/eval/swr03-adapted-heldout.json"):
            old = _json(relative)
            assert old["configuration"]["scorer"].endswith("v1")
            assert old["configuration"]["benchmark_sha256"] == OLD_HELDOUT_HASH
        return "; ".join(details) + "; raw IDs, metrics, current bindings, and v1 preservation verified"

    def registry_service() -> str:
        registry = ModelRegistry("configs/swr03_registry.json")
        assert set(registry.models("development")) == {"swr02-compact-baseline", "swr03-compact-adapted"}
        assert registry.models("production") == {}
        for model_id in registry.models("development"):
            entry = registry.get(model_id, "development")
            assert _sha(entry["checkpoint_path"]) == entry["checkpoint_sha256"]
            assert entry["production_ready"] is False
        smoke = _json("experiments/eval/swr03-service-smoke.json")
        assert smoke["health_before"]["status"] == "no_model"
        assert smoke["health_after"]["loaded"] is True
        assert smoke["health_after"]["active_model_id"] == "swr03-compact-adapted"
        assert smoke["health_after"]["production_ready"] is False
        streamed = next(event["token_ids"] for event in reversed(smoke["stream_events"]) if "token_ids" in event)
        assert streamed == smoke["generation"]["token_ids"]
        assert smoke["stream_events"][-1]["done"] is True
        assert smoke["evaluation"]["configuration"]["benchmark_sha256"] == _sha("benchmarks/swr03/heldout.jsonl")
        return "development-only registry, checkpoint hashes, health/switch, generation/streaming, and smoke evaluation verified"

    def foundation_evidence() -> str:
        masking = _json("experiments/eval/swr03-masking-validation.json")
        assert masking["summary"]["all_after_masks_exact"] is True
        assert masking["summary"]["all_after_decode_roundtrips"] is True
        generator = _json("experiments/eval/swr03-generator-validation.json")
        assert generator["unequal_length_batch"]["equal"] is True
        assert generator["pad_id_batch"]["equal"] is True
        assert generator["context_overflow"]["rejected"] is True
        assert generator["streaming_conformance"]["equal"] is True
        return "masking round-trips, unequal/pad batch fallback, context rejection, and streaming conformance verified"

    def pytest_suite() -> str:
        log = _path("experiments/eval/swr03-pytest.log")
        text = log.read_text(encoding="utf-8")
        matches = re.findall(r"(\d+) passed", text)
        assert matches, "pytest summary not found"
        passed = int(matches[-1])
        assert passed >= 294, f"expected at least 294 passing tests, found {passed}"
        assert not re.search(r"\d+ failed", text)
        return f"full pytest log contains {passed} passed and no failed summary"

    check("json_artifacts_parse", json_parse)
    check("dataset_hashes_and_splits", dataset)
    check("training_provenance", training)
    check("checkpoint_hashes", checkpoint_hashes)
    check("compact_strict_validation", compact_strict)
    check("benchmark_v2_metrics_and_v1_preservation", benchmarks)
    check("registry_and_service_smoke", registry_service)
    check("foundation_regression_evidence", foundation_evidence)
    check("full_test_suite", pytest_suite)

    result = {
        "schema_version": "swr03-independent-verification-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ok": all(item["status"] == "passed" for item in checks),
        "checks": checks,
        "limitations": [
            "Verification establishes artifact integrity and workflow execution, not native capability or production readiness.",
            "The large checkpoint was hashed and inspected by its separate strict-validation report; it was not loaded by this verifier.",
        ],
    }
    for relative in ("experiments/eval/swr03-independent-verification.json", "SW-R03-INDEPENDENT-VERIFICATION.json"):
        _path(relative).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": result["ok"], "checks": [{ "id": item["id"], "status": item["status"], "detail": item["detail"]} for item in checks]}, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
