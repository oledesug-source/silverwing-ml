#!/usr/bin/env python3
"""Strictly validate one existing SW-R03 checkpoint without loading another."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from foundation.model import ModelConfig, build_model
from foundation.tokenizer import TokenizerV2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/checkpoints/trained-300/final.pt")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--tokenizer-dir", default="experiments/tokenizer")
    parser.add_argument("--dataset-hash", default="ef67702cf3157dba482d1d4777719c57c1a50deea36db88bfba31a72a3310aca")
    parser.add_argument("--output", default="experiments/eval/swr03-checkpoint-strict.json")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    before_hash = sha256(checkpoint_path)
    model_cfg = ModelConfig.from_yaml(args.model_config)
    tokenizer = TokenizerV2.load(args.tokenizer_dir)
    # This script accepts exactly one checkpoint path.  Do not add a loop over
    # historical files: large models must be released between processes/runs.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    required = ("model_config_digest", "tokenizer_hash", "dataset_hash", "model_state")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"checkpoint missing required fields: {missing}")
    expected = {
        "model_config_digest": model_cfg.digest(),
        "tokenizer_hash": tokenizer.digest(),
        "dataset_hash": args.dataset_hash,
    }
    for key, value in expected.items():
        if checkpoint[key] != value:
            raise ValueError(f"checkpoint {key} mismatch: {checkpoint[key]!r} != {value!r}")

    model = build_model(model_cfg)
    result = model.load_state_dict(checkpoint["model_state"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"strict state dict mismatch: {result}")
    finite_parameters = all(bool(torch.isfinite(parameter).all().item()) for parameter in model.parameters())
    if not finite_parameters:
        raise ValueError("checkpoint contains non-finite model parameters")

    prompt = "Compute 123 + 456."
    ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids)
        cached_logits, cache = model(input_ids, use_cache=True)
    finite_logits = bool(torch.isfinite(logits).all().item())
    if not finite_logits:
        raise ValueError("forward pass produced non-finite logits")
    max_abs_diff = float((logits - cached_logits).abs().max().item())
    cache_allclose = bool(torch.allclose(logits, cached_logits, atol=1e-4, rtol=1e-5))
    next_id = int(logits[0, -1].argmax().item())
    report = {
        "schema_version": "swr03-checkpoint-strict-v1",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "method": "one checkpoint per invocation; torch.load(weights_only=True, mmap=True); strict state dict; CPU forward",
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256_before": before_hash,
        "checkpoint_sha256_after": sha256(checkpoint_path),
        "checkpoint_unchanged": before_hash == sha256(checkpoint_path),
        "metadata": {
            key: checkpoint.get(key)
            for key in ("run_id", "step", "model_config_digest", "tokenizer_hash", "dataset_hash", "git_commit")
        },
        "strict_state_dict": {
            "passed": True,
            "missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys),
            "model_state_tensors": len(checkpoint["model_state"]),
        },
        "parameters": {
            "unique": model.num_parameters(),
            "expected_from_config": model_cfg.expected_parameter_count(),
            "all_finite": finite_parameters,
        },
        "forward": {
            "prompt": prompt,
            "prompt_token_ids": ids,
            "logits_shape": list(logits.shape),
            "finite_logits": finite_logits,
            "next_token_id_greedy": next_id,
            "next_token_raw_text": tokenizer.decode([next_id]),
            "cache_equivalence": {
                "max_abs_diff": max_abs_diff,
                "allclose": cache_allclose,
                "atol": 1e-4,
                "rtol": 1e-5,
            },
        },
        "quality_qualified": False,
        "production_ready": False,
        "limitations": [
            "Strict loading and a finite forward pass are compatibility evidence, not capability qualification.",
            "This invocation did not load the other large checkpoint.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "checkpoint_sha256": before_hash,
        "strict_state_dict": True,
        "finite_parameters": finite_parameters,
        "finite_logits": finite_logits,
        "cache_allclose": cache_allclose,
        "next_token_id": next_id,
        "quality_qualified": False,
    }, indent=2))

    # Release the large model and mmap-backed payload before process exit.
    del checkpoint, model, logits, cached_logits, cache
    gc.collect()


if __name__ == "__main__":
    main()
