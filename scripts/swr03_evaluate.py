#!/usr/bin/env python3
"""Evaluate one SW-R03 checkpoint natively with raw IDs and exact scoring."""

from __future__ import annotations

import argparse
import gc
import json

from foundation.swr03 import NativeAdapter, NativeBenchmarkRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--tokenizer-dir", default="experiments/tokenizer")
    parser.add_argument("--dataset-hash", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--benchmark", default="benchmarks/swr03/heldout.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id", default="swr03-evaluation")
    parser.add_argument("--prompt-template", default="Question: {prompt}\nAnswer: ")
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    adapter = NativeAdapter(
        args.checkpoint,
        args.model_config,
        args.tokenizer_dir,
        expected_dataset_hash=args.dataset_hash,
        expected_checkpoint_sha256=args.checkpoint_sha256,
        require_provenance=True,
        model_id=args.model_id,
        prompt_template=None if args.raw_prompt else args.prompt_template,
    )
    try:
        result = NativeBenchmarkRunner(adapter).run(
            args.benchmark,
            max_new_tokens=args.max_new_tokens,
            limit=args.limit,
        )
        result["evaluation_metadata"] = {
            "adapter": adapter.metadata(),
            "prompt_template": None if args.raw_prompt else args.prompt_template,
            "production_ready": False,
            "native_capability_qualified": False,
            "quality_gate": "not_qualified_by_this_script",
        }
        NativeBenchmarkRunner(adapter).save(result, args.output)
        print(json.dumps({
            "output": args.output,
            "metrics": result["metrics"],
            "track_metrics": result["track_metrics"],
            "checkpoint_sha256": adapter.checkpoint_sha256,
        }, indent=2))
    finally:
        del adapter
        gc.collect()


if __name__ == "__main__":
    main()
