#!/usr/bin/env python3
"""Measure native prefill/decode time and KV-cache bytes by context length."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from foundation.swr04.native import Swr04NativeAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--tokenizer-dir", default="experiments/tokenizer")
    parser.add_argument("--dataset-hash", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--lengths", default="32,128,512,2048")
    parser.add_argument("--model-id", default="native-context-probe")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    lengths = [int(value) for value in args.lengths.split(",") if value.strip()]
    if not lengths or any(value < 1 for value in lengths):
        parser.error("--lengths must contain positive integers")
    torch.set_num_threads(2)
    adapter = Swr04NativeAdapter(
        args.checkpoint, args.model_config, args.tokenizer_dir,
        expected_dataset_hash=args.dataset_hash,
        expected_checkpoint_sha256=args.checkpoint_sha256,
        require_provenance=True, model_id=args.model_id,
    )
    try:
        native = adapter._adapter
        model = native.model
        tokenizer = native.tokenizer
        block_size = model.cfg.block_size
        if any(value > block_size for value in lengths):
            parser.error(f"lengths exceed model block_size {block_size}")
        token_id = next(token for token in tokenizer.encode("hello") if token >= len(tokenizer.special_ids))
        rows = []
        for length in lengths:
            row = {"length": length, "block_size": block_size}
            try:
                ids = torch.tensor([[token_id] * length], dtype=torch.long)
                started = time.perf_counter()
                with torch.no_grad():
                    logits, cache = model(ids, use_cache=True)
                prefill = time.perf_counter() - started
                cache_bytes = sum(
                    tensor.nbytes for pair in cache for tensor in pair if tensor is not None
                )
                row.update({
                    "prefill_seconds": prefill,
                    "cache_bytes": cache_bytes,
                    "logits_shape": list(logits.shape),
                    "finite_logits": bool(torch.isfinite(logits).all()),
                    "error": None,
                })
                if length < block_size:
                    started = time.perf_counter()
                    with torch.no_grad():
                        next_logits, cache = model(
                            torch.tensor([[token_id]], dtype=torch.long),
                            use_cache=True, past_key_values=cache,
                        )
                    row["decode_seconds"] = time.perf_counter() - started
                    row["finite_next_logits"] = bool(torch.isfinite(next_logits).all())
                    del next_logits
                else:
                    row["decode_seconds"] = None
                    row["decode_skipped"] = "context window is full"
                del ids, logits, cache
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["memory"] = {
                "peak_rss_bytes": int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss) * 1024,
            }
            rows.append(row)
            gc.collect()
        payload = {
            "schema_version": "swr04-native-context-probe-v1",
            "model": adapter.metadata(),
            "method": "one checkpoint per process; full prefill then one cached decode; no generation quality claim",
            "items": rows,
            "production_ready": False,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(json.dumps(payload, indent=2, default=str))
    finally:
        del adapter
        gc.collect()


if __name__ == "__main__":
    main()
