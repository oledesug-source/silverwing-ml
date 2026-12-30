#!/usr/bin/env python3
"""Run fixed SW-R07 isolation self-tests; never executes a model tool call."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr07.artifacts import ROOT, write_json
from foundation.swr07.execution import security_selftest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/eval/swr07-security-evidence.json")
    args = parser.parse_args()
    result = security_selftest(workspace=args.workspace)
    write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
