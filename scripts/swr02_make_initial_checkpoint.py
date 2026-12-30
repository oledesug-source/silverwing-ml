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

from foundation.model import build_model
from foundation.training import TrainConfig, checkpoint_sha256, git_commit, preflight_train, save_checkpoint


def main() -> int:
    cfg = TrainConfig.from_yaml(ROOT / "configs/swr02_training.yaml")
    inputs = preflight_train(cfg)
    model_cfg = inputs.model_config
    tokenizer = inputs.tokenizer
    dataset_hash = inputs.dataset_hash
    if dataset_hash is None:
        raise ValueError("SW-R02 initialization requires a verified dataset hash")
    commit = git_commit()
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
        dataset_hash=dataset_hash,
        git_commit=commit,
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
        "dataset_hash": dataset_hash,
        "dataset_verification": inputs.dataset_verification,
        "require_init_provenance": cfg.require_init_provenance,
        "config_digest": cfg.digest(),
        "git_commit": commit,
    }
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
