#!/usr/bin/env python3
"""Run the real SW-R07 GPU qualification probe on an authorized host.

This command does not download weights.  It requires an already verified
official checkpoint and returns nonzero unless forward, backward, optimizer,
save and reload checks all pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr07.runtime import qualify_gpu


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen3.5-4b", "qwen3-4b"], required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--external-allocation", action="store_true")
    parser.add_argument("--approval-reference", default=None)
    args = parser.parse_args()
    report = qualify_gpu(
        args.model, args.model_path, args.output, device=args.device,
        external_allocation=args.external_allocation,
        approval_reference=args.approval_reference,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("model_qualification") else 2


if __name__ == "__main__":
    raise SystemExit(main())
