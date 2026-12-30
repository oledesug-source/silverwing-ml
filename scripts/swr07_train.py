#!/usr/bin/env python3
"""Run fixed-step Silverwing-specific LoRA adaptation after GPU qualification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr07.artifacts import write_json
from foundation.swr07.runtime import train_adapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen3.5-4b", "qwen3-4b"], required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--qualification-data", type=Path, required=True)
    parser.add_argument("--gpu-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.steps < 1:
            raise ValueError("steps must be positive")
        report = train_adapter(
            args.model, args.model_path, args.training_data, args.output,
            qualification_data=args.qualification_data, qualification_report=args.gpu_report,
            steps=args.steps, seed=args.seed, device=args.device,
        )
    except Exception as exc:
        report = {
            "schema_version": "swr07-training-report-v1",
            "status": "blocked_or_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "steps_completed": 0,
            "qualification_answers_used_for_training": False,
            "production_ready": False,
            "adapter_status": "not_created",
        }
        write_json(args.output / "training_report.json", report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
