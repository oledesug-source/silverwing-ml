#!/usr/bin/env python3
"""Saved independent full-validation driver for SW-R02 checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch
import torch.nn.functional as F

from foundation.model import ModelConfig, build_model
from foundation.tokenizer import TokenizerV2
from foundation.training import TrainConfig, checkpoint_sha256, load_checkpoint
from foundation.training.data import PretrainingData
from foundation.training.preflight import preflight_train
from silverwing_platform.benchmarking import environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/swr02_training.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--role", default="new_swr02")
    args = parser.parse_args()
    cfg = TrainConfig.from_yaml(ROOT / args.config)
    inputs = preflight_train(cfg)
    model_cfg = inputs.model_config
    tokenizer = inputs.tokenizer
    model = build_model(model_cfg).to(cfg.device)
    checkpoint_hash = checkpoint_sha256(args.checkpoint)
    metadata = load_checkpoint(
        args.checkpoint,
        model,
        None,
        cfg.device,
        expected_model_config_digest=model_cfg.digest(),
        expected_tokenizer_hash=tokenizer.digest(),
        expected_dataset_hash=inputs.dataset_hash,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256 or checkpoint_hash,
        require_provenance=True,
    )
    data = inputs.validation_data
    if data.n_blocks == 0:
        raise SystemExit("validation split has no blocks")
    model.eval()
    total_loss = 0.0
    total_targets = 0
    block_losses = []
    started = time.perf_counter()
    with torch.no_grad():
        for index in range(data.n_blocks):
            x, y = data.batch([index])
            logits = model(x.to(cfg.device))
            if not torch.isfinite(logits).all():
                raise SystemExit(f"non-finite logits in validation block {index}")
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(cfg.device).reshape(-1), ignore_index=tokenizer.special_ids["<|pad|>"])
            targets = int((y != tokenizer.special_ids["<|pad|>"]).sum().item())
            total_loss += float(loss.item()) * targets
            total_targets += targets
            block_losses.append({"block": index, "loss": float(loss.item()), "targets": targets})
    elapsed = time.perf_counter() - started
    mean_loss = total_loss / total_targets
    report = {
        "schema_version": "swr02-independent-validation-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(Path(args.checkpoint)),
        "checkpoint_sha256": checkpoint_hash,
        "expected_checkpoint_sha256": args.expected_checkpoint_sha256,
        "checkpoint_metadata": {key: metadata.get(key) for key in ("run_id", "step", "model_config_digest", "tokenizer_hash", "dataset_hash", "git_commit")},
        "model_config_digest": model_cfg.digest(),
        "tokenizer_hash": tokenizer.digest(),
        "dataset_hash": inputs.dataset_hash,
        "dataset_verification": inputs.dataset_verification,
        "validation_documents": data.n_documents,
        "validation_tokens": data.num_tokens(),
        "validation_blocks": data.n_blocks,
        "validation_targets": total_targets,
        "validation_loss": mean_loss,
        "validation_perplexity": math.exp(mean_loss),
        "block_losses": block_losses,
        "elapsed_seconds": elapsed,
        "environment": environment(),
        "num_parameters": model.num_parameters(),
        "role": args.role,
        "weight_provenance": "newly_initialized_not_recovered_historical_weights" if args.role == "new_swr02" else "unverified_checkpoint_provenance",
        "historical_weights_recovered": False if args.role == "new_swr02" else None,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("checkpoint_sha256", "validation_blocks", "validation_targets", "validation_loss", "validation_perplexity", "elapsed_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
