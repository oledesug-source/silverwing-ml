#!/usr/bin/env python3
"""Run the configured bounded SW-R03 CPU adaptation."""

from __future__ import annotations

import argparse
import json

from foundation.swr03.training import Swr03TrainingConfig, train_swr03


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/swr03_training.yaml")
    args = parser.parse_args()
    cfg = Swr03TrainingConfig.from_yaml(args.config)
    report = train_swr03(cfg)
    print(json.dumps({
        "run_id": report["run_id"],
        "steps_done": report["steps_done"],
        "tokens_seen": report["tokens_seen"],
        "final_train_loss": report["final_train_loss"],
        "final_eval_loss": report["final_eval_loss"],
        "final_checkpoint": report["final_checkpoint"],
        "final_checkpoint_sha256": report["final_checkpoint_sha256"],
        "production_ready": report["production_ready"],
        "native_capability_qualified": report["native_capability_qualified"],
    }, indent=2))


if __name__ == "__main__":
    main()
