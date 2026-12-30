#!/usr/bin/env python3
"""Save the explicitly newly initialized SW-R02 baseline checkpoint."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch

from foundation.model import ModelConfig, build_model
from foundation.training import TrainConfig, checkpoint_sha256, git_commit, save_checkpoint
from foundation.tokenizer import TokenizerV2


def main() -> int:
    cfg = TrainConfig.from_yaml(ROOT / "configs/swr02_training.yaml")
    model_cfg = ModelConfig.from_yaml(ROOT / cfg.model_config_path)
    tokenizer = TokenizerV2.load(ROOT / cfg.tokenizer_dir)
    manifest = json.loads((ROOT / cfg.corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    torch.manual_seed(cfg.seed)
    model = build_model(model_cfg)
    output = ROOT / "experiments/checkpoints/swr02-initial/initial.pt"
    path = save_checkpoint(
        output.parent,
        step=0,
        model=model,
        optimizer=None,
        run_id="swr02-newly-initialized-seed-42",
        config_digest=cfg.digest(),
        tokenizer_hash=tokenizer.digest(),
        dataset_hash=manifest["dataset_hash"],
        git_commit=git_commit(),
        model_config_digest=model_cfg.digest(),
        filename="initial.pt",
    )
    report = {
        "role": "newly_initialized_not_recovered_historical_weights",
        "checkpoint": str(path.relative_to(ROOT)),
        "checkpoint_sha256": checkpoint_sha256(path),
        "seed": cfg.seed,
        "num_parameters": model.num_parameters(),
        "model_config_digest": model_cfg.digest(),
        "tokenizer_hash": tokenizer.digest(),
        "dataset_hash": manifest["dataset_hash"],
        "git_commit": git_commit(),
    }
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
