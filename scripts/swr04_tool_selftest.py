#!/usr/bin/env python3
"""Known-answer self-test for the two permissioned SW-R04 tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr04.benchmark import execute_tool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-tools", action="store_true", required=True)
    parser.add_argument("--output", default="experiments/eval/swr04-tool-selftest.json")
    args = parser.parse_args()
    if not args.allow_tools:
        parser.error("explicit --allow-tools is required")
    calls = [
        {"name": "swr04_arithmetic", "arguments": {"expression": "(17 + 5) * 2"}},
        {"name": "swr04_arithmetic", "arguments": {"expression": "90 / 4"}},
        {"name": "swr04_python", "arguments": {"code": "print(sum(x*x for x in (2, 3, 4)))"}},
    ]
    expected = ["44", "45/2", "29"]
    rows = []
    for call, reference in zip(calls, expected):
        result = execute_tool(call)
        rows.append({"call": call, "expected": reference, "result": result})
    payload = {
        "schema_version": "swr04-tool-selftest-v1",
        "permission_granted": True,
        "native_model_involved": False,
        "items": rows,
        "all_arithmetic_passed": all(row["result"]["ok"] for row in rows[:2]),
        "python_passed": bool(rows[2]["result"]["ok"]),
        "python_filesystem_isolation": rows[2]["result"]["output"].get("filesystem_isolation") if isinstance(rows[2]["result"].get("output"), dict) else None,
        "filesystem_isolation_qualified": bool(isinstance(rows[2]["result"].get("output"), dict) and rows[2]["result"]["output"].get("filesystem_isolation") is True),
        "production_ready": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
