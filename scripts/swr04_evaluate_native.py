#!/usr/bin/env python3
"""Evaluate one preserved native checkpoint on the SW-R04 held-out release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr04 import BenchmarkRunner
from foundation.swr04.native import Swr04NativeAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--tokenizer-dir", default="experiments/tokenizer")
    parser.add_argument("--dataset-hash", required=True, help="checkpoint dataset provenance SHA-256")
    parser.add_argument("--checkpoint-sha256", required=True, help="exact checkpoint SHA-256")
    parser.add_argument("--benchmark", default="benchmarks/swr04/items.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id", default="silverwing-native")
    parser.add_argument("--mode", choices=("native_only", "tool_assisted"), default="native_only")
    parser.add_argument("--allow-tools", action="store_true", help="explicit permission for the two restricted SW-R04 tools")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.mode == "tool_assisted" and not args.allow_tools:
        parser.error("tool_assisted requires explicit --allow-tools; otherwise use a denial test with the runner API")
    import torch
    torch.set_num_threads(args.threads)
    adapter = Swr04NativeAdapter(
        args.checkpoint,
        args.model_config,
        args.tokenizer_dir,
        device=args.device,
        expected_dataset_hash=args.dataset_hash,
        expected_checkpoint_sha256=args.checkpoint_sha256,
        require_provenance=True,
        model_id=args.model_id,
    )
    try:
        result = BenchmarkRunner(
            adapter,
            args.benchmark,
            mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            allow_tools=args.allow_tools,
            limit=args.limit,
            model_metadata=adapter.metadata(),
        ).run()
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(json.dumps({"output": str(output), "mode": args.mode, "metrics": result["metrics"], "model": result["model"]}, indent=2, default=str))
    finally:
        # Do not load another checkpoint in this process.
        del adapter


if __name__ == "__main__":
    main()
