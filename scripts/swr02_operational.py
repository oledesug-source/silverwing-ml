#!/usr/bin/env python3
"""Operational workflows for SW-R02 validation, training, evaluation and status."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from foundation.training import TrainConfig, checkpoint_sha256, preflight_train, train
from foundation.corpus.verify import verify_dataset
from silverwing_platform.benchmarking import NativeCheckpointAdapter, Swr02BenchmarkRunner
from silverwing_platform.hardware import HardwareEngine
from silverwing_platform.tools import ToolRegistry

EVAL = ROOT / "experiments/eval"
DEFAULT_DATASET_HASH = "f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6"


def write(name: str, value: dict) -> Path:
    """Write a small operational report below experiments/eval."""
    EVAL.mkdir(parents=True, exist_ok=True)
    path = EVAL / name
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def validate() -> dict:
    cfg = TrainConfig.from_yaml(ROOT / "configs/swr02_training.yaml")
    inputs = preflight_train(cfg)
    full_manifest = json.loads((ROOT / "experiments/swr02/math-corrected-corpus/manifest.json").read_text(encoding="utf-8"))
    subset_manifest = json.loads((ROOT / cfg.corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    full_verification = verify_dataset(ROOT / "experiments/swr02/math-corrected-corpus", full_manifest["dataset_hash"]).to_dict()
    subset_verification = verify_dataset(ROOT / cfg.corpus_dir, subset_manifest["dataset_hash"]).to_dict()
    contamination_path = EVAL / "swr02-benchmark-contamination.json"
    contamination = json.loads(contamination_path.read_text(encoding="utf-8")) if contamination_path.exists() else {"ok": False, "error": "missing report"}
    result = {
        "schema_version": "swr02-workflow-validation-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ok": inputs.dataset_verification["ok"] and full_verification["ok"] and subset_verification["ok"] and contamination.get("ok") is True,
        "training_preflight": inputs.report(),
        "initialization": {
            "init_from": cfg.init_from,
            "require_init_provenance": cfg.require_init_provenance,
            "checkpoint_present": (ROOT / cfg.init_from).exists() if cfg.init_from else False,
        },
        "full_corrected_verification": full_verification,
        "subset_verification": subset_verification,
        "contamination_ok": contamination.get("ok"),
        "full_dataset_hash": full_manifest["dataset_hash"],
        "subset_dataset_hash": subset_manifest["dataset_hash"],
    }
    result["ok"] = result["ok"] and result["initialization"]["checkpoint_present"]
    write("swr02-workflow-validation.json", result)
    return result


def status() -> dict:
    paths = [
        "experiments/swr02/math-corrected-corpus/manifest.json",
        "experiments/swr02/training-corpus/manifest.json",
        "experiments/checkpoints/swr02-initial/initial.pt",
        "experiments/checkpoints/swr02-native/final.pt",
        "experiments/checkpoints/swr02-native/best.pt",
        "experiments/eval/swr02-native-raw.json",
        "experiments/eval/swr02-tool-math-raw.json",
        "experiments/eval/swr02-capabilities-raw.json",
    ]
    artifacts = {}
    for name in paths:
        path = ROOT / name
        artifacts[name] = {"present": path.exists(), "sha256": checkpoint_sha256(path) if path.exists() else None}
    result = {
        "schema_version": "swr02-operational-status-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": artifacts,
        "hardware": HardwareEngine().execute("inventory"),
        "diah": {"status": "not_integrated", "production_ready": False, "controls_permissions": True},
    }
    write("swr02-operational-status.json", result)
    return result


def add_eval_arguments(parser: argparse.ArgumentParser, default_benchmark: str) -> None:
    parser.add_argument("--checkpoint")
    parser.add_argument("--benchmark", default=default_benchmark)
    parser.add_argument("--model-config", default="configs/swr02_model.yaml")
    parser.add_argument("--tokenizer", default="experiments/tokenizer")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expected-dataset-hash", default=DEFAULT_DATASET_HASH)
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--no-native-diagnostic", action="store_true")
    parser.add_argument("--contamination-report", default="experiments/eval/swr02-benchmark-contamination.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    sub.add_parser("status")
    sub.add_parser("hardware")
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--no-clean-repo-check", action="store_true")
    native_parser = sub.add_parser("native-eval")
    add_eval_arguments(native_parser, "native-math.jsonl")
    tool_parser_eval = sub.add_parser("tool-eval")
    add_eval_arguments(tool_parser_eval, "capabilities.jsonl")
    tool_parser = sub.add_parser("tool")
    tool_parser.add_argument("tool")
    tool_parser.add_argument("operation")
    tool_parser.add_argument("arguments", help="JSON object")
    args = parser.parse_args()
    if args.command == "validate":
        result = validate()
    elif args.command == "status":
        result = status()
    elif args.command == "hardware":
        result = HardwareEngine().execute("inventory")
        write("swr02-hardware-inventory.json", result)
    elif args.command == "train":
        cfg = TrainConfig.from_yaml(ROOT / "configs/swr02_training.yaml")
        if args.no_clean_repo_check:
            cfg = replace(cfg, require_clean_repo=False)
        result = train(cfg)
        write("swr02-operational-training-report.json", result)
    elif args.command in {"native-eval", "tool-eval"}:
        if args.command == "native-eval" and not args.checkpoint:
            parser.error("native-eval requires --checkpoint")
        adapter = None
        if args.checkpoint:
            adapter = NativeCheckpointAdapter(
                args.checkpoint,
                args.model_config,
                args.tokenizer,
                args.device,
                require_provenance=True,
                expected_dataset_hash=args.expected_dataset_hash,
                expected_checkpoint_sha256=args.expected_checkpoint_sha256,
            )
        benchmark = Path(args.benchmark)
        if not benchmark.is_absolute():
            benchmark = ROOT / "benchmarks/swr02" / benchmark
        contamination = None
        contamination_path = Path(args.contamination_report)
        if contamination_path.exists():
            contamination = json.loads(contamination_path.read_text(encoding="utf-8"))
        runner = Swr02BenchmarkRunner(adapter=adapter)
        result = runner.run(
            benchmark,
            mode="native" if args.command == "native-eval" else "tool_augmented",
            limit=args.limit,
            max_new_tokens=args.max_new_tokens,
            include_native_diagnostic=not args.no_native_diagnostic,
            contamination_report=contamination,
        )
        output = runner.save(result, args.output)
        result = {"output": str(output), "metrics": result["metrics"], "configuration_digest": result["configuration_digest"]}
    elif args.command == "tool":
        result = ToolRegistry().execute(args.tool, args.operation, json.loads(args.arguments)).to_dict()
        write("swr02-tool-invocation.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("ok", True) is not False and result.get("metrics", {}).get("failed_items", 0) == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
