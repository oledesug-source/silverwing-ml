"""Focused SW-R07 infrastructure and fail-closed regression tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from foundation.swr07.artifacts import (
    ROOT,
    assert_disjoint_training_and_qualification,
    git_blob_sha1,
    load_json,
    sha256,
    verify_file,
)
from foundation.swr07.benchmark import (
    parse_model_tool_calls,
    score_response,
    validate_benchmark,
)
from foundation.swr07.comparison import compare_runs
from foundation.swr07.evaluation import check_gpu_report, read_items
from foundation.swr07.execution import execute_tool


def test_official_source_pins_are_complete() -> None:
    source = load_json(ROOT / "configs/swr07_foundation_sources.json")
    assert source["models"]["qwen3.5-4b"]["repository"] == "Qwen/Qwen3.5-4B"
    assert source["models"]["qwen3-4b"]["repository"] == "Qwen/Qwen3-4B"
    for model in source["models"].values():
        assert len(model["revision"]) == 40
        assert model["license"] == "apache-2.0"
        assert model["acquired"] is False
        assert model["files"]
        assert model["runtime_files"]
        for item in model["files"] + model["runtime_files"]:
            assert item["bytes"] > 0
            assert item.get("sha256") or item.get("git_blob_sha1")


def test_runtime_pin_records_verified_primary_compatibility() -> None:
    runtime = load_json(ROOT / "configs/swr07_runtime.json")
    assert runtime["transformers"]["version"] == "5.27.1"
    assert runtime["transformers"]["primary_architecture_present_in_wheel"] is True
    assert runtime["transformers"]["multimodal_auto_model_present_in_wheel"] is True
    assert len(runtime["transformers"]["wheel_sha256"]) == 64
    assert runtime["torch"]["cuda_build_required"] is True
    assert runtime["local_environment"]["compatible"] is False


def test_candidate_benchmark_hash_and_frozen_policy() -> None:
    manifest = load_json(ROOT / "benchmarks/swr07/manifest.json")
    held_out = ROOT / "benchmarks/swr07/held_out.jsonl"
    assert manifest["held_out_sha256"] == sha256(held_out)
    _, items = read_items(held_out)
    assert len(items) == manifest["item_count"] == 17
    assert all(item["training_allowed"] is False for item in items)
    assert all(item["split"] == "held_out" for item in items)
    assert any(item["allow_tools"] for item in items)
    assert any(not item["allow_tools"] and item["domain"] == "math" for item in items)
    assert manifest["semantic_independence_status"] == "unverified_external_contamination_audit_required"
    for key, filename, count in (
        ("native_items_sha256", "native-items.jsonl", manifest["native_item_count"]),
        ("tool_items_sha256", "tool-items.jsonl", manifest["tool_item_count"]),
    ):
        path = ROOT / "benchmarks/swr07" / filename
        assert manifest[key] == sha256(path)
        assert len(read_items(path)[1]) == count


def test_benchmark_validation_rejects_training_enabled_item() -> None:
    manifest = {"domains": ["math"]}
    item = {"id": "x", "prompt": "prompt", "answer": "answer", "domain": "math", "split": "held_out", "training_allowed": True}
    with pytest.raises(ValueError):
        validate_benchmark(manifest, [item])


def test_exact_contamination_guard_is_fail_closed() -> None:
    qualification = [{"id": "q", "prompt": "A unique held-out prompt", "answer": "a substantive held-out response"}]
    with pytest.raises(ValueError):
        assert_disjoint_training_and_qualification([{"prompt": "A unique held-out prompt", "response": "other"}], qualification)
    with pytest.raises(ValueError):
        assert_disjoint_training_and_qualification([{"prompt": "different", "response": "a substantive held-out response"}], qualification)
    # A short generic answer collision is not, by itself, leakage evidence.
    assert_disjoint_training_and_qualification([{"prompt": "different", "response": "yes"}], [{"id": "q", "prompt": "another", "answer": "yes"}])


def test_hash_and_git_blob_verification() -> None:
    path = Path(__file__).with_name("test_swr07.py")
    metadata = {"bytes": path.stat().st_size, "sha256": sha256(path), "git_blob_sha1": git_blob_sha1(path)}
    assert verify_file(path, metadata)["verified"] is True
    with pytest.raises(ValueError):
        verify_file(path, {"bytes": path.stat().st_size, "sha256": "0" * 64})


def test_deterministic_scoring_and_tool_parser() -> None:
    assert score_response(r"work\boxed{42}", {"answer": "42", "score": "boxed"})["correct"] is True
    assert score_response("not json", {"answer": {"x": 1}, "score": "json"})["correct"] is False
    calls = parse_model_tool_calls('<tool_call>{"name":"calculator","arguments":{"expression":"2+2"}}</tool_call>')
    assert calls == [{"name": "calculator", "arguments": {"expression": "2+2"}}]
    assert parse_model_tool_calls('{"name":"calculator","arguments":{}}') == []


def test_tool_execution_is_disabled_without_security_gate(tmp_path: Path) -> None:
    result = execute_tool({"name": "calculator", "arguments": {"expression": "2+2"}}, security_passed=False, workspace=tmp_path)
    assert result["denied"] is True
    assert result["ok"] is False
    assert "stdout" not in result


def test_gpu_report_cannot_be_self_declared(tmp_path: Path) -> None:
    path = tmp_path / "gpu.json"
    path.write_text(json.dumps({"model": "qwen3.5-4b", "device_requested": "cuda:0", "model_qualification": False}))
    with pytest.raises(ValueError):
        check_gpu_report(path, "qwen3.5-4b", "cuda:0")


def test_controlled_comparison_requires_protocol_and_reports_regressions(tmp_path: Path) -> None:
    def make_run(name: str, correctness: list[bool], adapted: bool) -> Path:
        directory = tmp_path / name
        directory.mkdir()
        runtime = {"model": "qwen3.5-4b", "base_revision": "r", "device": "cuda:0", "transformers_version": "5.27.1", "torch_version": "2.6.0", "torch_cuda_version": "12.4"}
        summary = {
            "status": "completed_native_text_only_unpromoted", "items_path": "items.jsonl",
            "seed": 0, "max_new_tokens": 256, "runtime": runtime,
            "adapter": {"lineage_verified": True} if adapted else None,
            "capability_qualified": False, "production_ready": False,
        }
        (directory / "summary.json").write_text(json.dumps(summary))
        rows = []
        for index, correct in enumerate(correctness):
            rows.append({"item_id": f"i{index}", "domain": "math", "prompt": "p", "rendered_prompt": "p", "seed": 0, "decoding": {"do_sample": True}, "score": {"correct": correct}})
        (directory / "raw-generations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return directory

    baseline = make_run("baseline", [True, False], False)
    adapted = make_run("adapted", [False, True], True)
    report = compare_runs(baseline, adapted, tmp_path / "comparison.json")
    assert report["baseline_correct"] == report["adapted_correct"] == 1
    assert report["regressed_item_ids"] == ["i0"]
    assert report["capability_qualified"] is False


def test_raw_candidate_has_no_generated_scores() -> None:
    raw = ROOT / "experiments/eval/swr07-raw-generations.json"
    if raw.exists():
        value = load_json(raw)
        assert value.get("status") == "not_run"
        assert value.get("generations") == []
