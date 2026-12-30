#!/usr/bin/env python3
"""Strictly evaluate full SW-R03 validation for initialization and final weights."""

from __future__ import annotations

import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from foundation.model import ModelConfig, build_model
from foundation.swr03.training import Swr03TrainingConfig, Swr03Dataset, _evaluate, load_records
from foundation.tokenizer import TokenizerV2
from foundation.training import checkpoint_sha256, load_checkpoint


def _hash(path: str | Path) -> str:
    return checkpoint_sha256(path)


def _run(checkpoint: str, model_config: str, dataset_hash: str, expected_hash: str, data, tokenizer, device: str) -> dict:
    cfg = ModelConfig.from_yaml(model_config)
    model = build_model(cfg).to(device)
    metadata = load_checkpoint(
        checkpoint,
        model,
        None,
        device,
        expected_model_config_digest=cfg.digest(),
        expected_tokenizer_hash=tokenizer.digest(),
        expected_dataset_hash=dataset_hash,
        expected_checkpoint_sha256=expected_hash,
        require_provenance=True,
    )
    result = _evaluate(model, data, data.n_blocks, device)
    with torch.no_grad():
        x, _ = data.block(0)
        logits = model(x.unsqueeze(0).to(device))
        finite = bool(torch.isfinite(logits).all().item())
    if not finite:
        raise ValueError(f"non-finite logits for {checkpoint}")
    return {
        "checkpoint": checkpoint,
        "checkpoint_sha256": _hash(checkpoint),
        "strict_load": True,
        "run_id": metadata.get("run_id"),
        "step": metadata.get("step"),
        "model_config_digest": cfg.digest(),
        "dataset_hash": metadata.get("dataset_hash"),
        "full_validation": result,
        "finite_logits": finite,
    }


def main() -> None:
    cfg = Swr03TrainingConfig.from_yaml("configs/swr03_training.yaml")
    tokenizer = TokenizerV2.load(cfg.tokenizer_dir)
    records = load_records(cfg.dataset_path)
    data = Swr03Dataset(records, tokenizer, cfg.block_size, "validation")
    initial_hash = _hash(cfg.init_from)
    report = json.loads(Path("experiments/checkpoints/swr03-native/training_report.json").read_text(encoding="utf-8"))
    final_hash = report["final_checkpoint_sha256"]
    initial = _run(
        cfg.init_from,
        cfg.source_model_config_path,
        cfg.init_dataset_hash,
        initial_hash,
        data,
        tokenizer,
        cfg.device,
    )
    # Release the initialization model before constructing the final model.
    gc.collect()
    final = _run(
        report["final_checkpoint"],
        cfg.model_config_path,
        report["dataset_hash"],
        final_hash,
        data,
        tokenizer,
        cfg.device,
    )
    result = {
        "schema_version": "swr03-full-validation-v1",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "validation_examples": data.n_examples,
        "validation_blocks": data.n_blocks,
        "supervised_tokens_validation": data.supervised_tokens,
        "initial": initial,
        "final": final,
        "loss_change": final["full_validation"]["loss"] - initial["full_validation"]["loss"],
        "trainer_subset_note": "The training report evaluates 8 blocks/24 targets; this report evaluates all 10 blocks/38 targets.",
        "quality_qualified": False,
        "production_ready": False,
    }
    output = Path("experiments/eval/swr03-validation.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    del initial, final, data, tokenizer
    gc.collect()


if __name__ == "__main__":
    main()
