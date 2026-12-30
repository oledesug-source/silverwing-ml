#!/usr/bin/env python3
"""Compare matched SW-R07 baseline and adapted raw evaluation runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr07.comparison import compare_runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare_runs(args.baseline, args.adapted, args.output)
    except Exception as exc:
        report = {"schema_version": "swr07-controlled-comparison-v1", "status": "blocked_or_failed", "error": f"{type(exc).__name__}: {exc}", "production_ready": False, "capability_qualified": False}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
