#!/usr/bin/env python3
"""Run gated SW-R07 tool evaluation using only model-emitted calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr07.evaluation import run_tool_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen3.5-4b", "qwen3-4b"], required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-report", type=Path, required=True)
    parser.add_argument("--security-report", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--training-report", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    try:
        report = run_tool_evaluation(
            args.model, args.model_path, args.items, args.output,
            gpu_report_path=args.gpu_report, security_report_path=args.security_report,
            workspace=args.workspace, device=args.device,
            adapter_path=args.adapter, training_report_path=args.training_report,
            seed=args.seed, max_new_tokens=args.max_new_tokens,
        )
    except Exception as exc:
        report = {
            "schema_version": "swr07-tool-evaluation-v1",
            "status": "blocked_or_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "production_ready": False,
            "capability_qualified": False,
            "tool_execution_attempted": False,
        }
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
