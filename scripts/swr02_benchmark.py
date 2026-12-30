#!/usr/bin/env python3
"""Run a reusable SW-R02 native or tool-augmented benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from silverwing_platform.benchmarking import NativeCheckpointAdapter, Swr02BenchmarkRunner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--mode", choices=("native", "tool_augmented"), required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--model-config", default="configs/swr02_model.yaml")
    parser.add_argument("--tokenizer", default="experiments/tokenizer")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expected-dataset-hash")
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--role", default="new_swr02")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--no-native-diagnostic", action="store_true")
    parser.add_argument("--contamination-report", default="experiments/eval/swr02-benchmark-contamination.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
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
            role=args.role,
        )
    elif args.mode == "native":
        parser.error("native mode requires --checkpoint")
    contamination = None
    contamination_path = Path(args.contamination_report)
    if contamination_path.exists():
        contamination = json.loads(contamination_path.read_text(encoding="utf-8"))
    runner = Swr02BenchmarkRunner(adapter=adapter)
    result = runner.run(
        args.benchmark,
        mode=args.mode,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        include_native_diagnostic=not args.no_native_diagnostic,
        contamination_report=contamination,
    )
    output = runner.save(result, args.output)
    print(json.dumps({"output": str(output), "metrics": result["metrics"], "configuration_digest": result["configuration_digest"]}, indent=2))
    return 0 if result["metrics"]["failed_items"] == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
