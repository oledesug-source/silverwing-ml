#!/usr/bin/env python3
"""Create deterministic SW-R02 benchmark fixtures and audit contamination."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from benchmarks.dataset import BenchmarkItem
from benchmarks.guard import audit_contamination
from silverwing_platform.math_engine import MathEngine

OUT = ROOT / "benchmarks/swr02"
EVAL = ROOT / "experiments/eval"


def math_item(item_id, category, prompt, task_type="numeric"):
    answer = MathEngine().solve(prompt, category).answer
    return {
        "id": item_id,
        "category": category,
        "prompt": prompt,
        "reference": answer,
        "task_type": task_type,
        "tool_call": {"tool": "math", "operation": "solve", "arguments": {"question": prompt, "topic": category}},
        "response_path": "answer",
    }


def capability(item_id, category, prompt, reference, tool, operation, arguments, task_type="numeric", response_path=None):
    value = {"id": item_id, "category": category, "prompt": prompt, "reference": str(reference), "task_type": task_type}
    value["tool_call"] = {"tool": tool, "operation": operation, "arguments": arguments}
    if response_path:
        value["response_path"] = response_path
    return value


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    native = [
        math_item("native-arithmetic-01", "arithmetic", "Compute 123 + 456."),
        math_item("native-arithmetic-02", "arithmetic", "What is 37% of 200?"),
        math_item("native-algebra-01", "algebra", "Expand (3x + 2) * (5x - 4).", "exact_match"),
        math_item("native-algebra-02", "algebra", "Solve x^2 + 7x + 12 = 0.", "exact_match"),
        math_item("native-linear-01", "linear_equations", "Solve for x: 4x + 3 = 10x - 9."),
        math_item("native-linear-02", "linear_equations", "Solve for x: 2x - 5 = 8x + 7."),
        math_item("native-functions-01", "functions", "Evaluate f(x) = 5x - 7 at x = 6."),
        math_item("native-functions-02", "functions", "Evaluate f(x) = 7x + 4 at x = -3."),
        math_item("native-differentiation-01", "differentiation", "Find the derivative of f(x) = 4x^3 + 2x - 1.", "exact_match"),
        math_item("native-differentiation-02", "differentiation", "Find the derivative of f(x) = 2*sin(3x).", "exact_match"),
        math_item("native-integration-01", "integration", "Evaluate the indefinite integral ∫ 5x^3 dx.", "exact_match"),
        math_item("native-integration-02", "integration", "Evaluate the indefinite integral ∫ (4x^2 + 3x + 2) dx.", "exact_match"),
        math_item("native-geometry-01", "geometry", "A triangle has base 7 and height 9.  Find its area."),
        math_item("native-geometry-02", "geometry", "A triangle has base 11 and height 7.  Find its area."),
        math_item("native-probability-01", "probability", "A fair coin is flipped 4 times.  What is the probability of 4 heads in a row?"),
        math_item("native-probability-02", "probability", "A fair coin is flipped 5 times.  What is the probability of 5 heads in a row?"),
        math_item("native-number-theory-01", "number_theory", "Find gcd(84, 30)."),
        math_item("native-number-theory-02", "number_theory", "Is 97 a prime number?", "exact_match"),
        math_item("native-trigonometry-01", "trigonometry", "Find the exact value of sin(45°).", "exact_match"),
        math_item("native-trigonometry-02", "trigonometry", "Solve cos(x) = 1/2 for x in [0°, 360°].", "exact_match"),
    ]
    capabilities = [
        capability("cap-math-01", "mathematical", "Compute 40 + 2 with the exact math tool.", 42, "math", "solve", {"question": "Compute 40 + 2."}),
        capability("cap-science-01", "scientific", "Solve a two-variable linear system.", 1, "scientific", "linear_solve", {"matrix": [[2, 1], [1, 3]], "rhs": [5, 10]}, response_path="solution.0"),
        capability("cap-science-02", "scientific", "Integrate x squared from zero to three.", 9, "scientific", "integrate", {"expression": "x^2", "lower": 0, "upper": 3}, response_path="value"),
        capability("cap-quantum-01", "quantum", "Evaluate the first Bell-state probability.", 0.5, "quantum", "bell_state", {}, response_path="probabilities.0"),
        capability("cap-quantum-02", "quantum", "Evaluate the last Bell-state probability.", 0.5, "quantum", "bell_state", {}, response_path="probabilities.3"),
        capability("cap-statistics-01", "statistical", "Compute the sample mean.", 2.5, "statistics", "describe", {"values": [1, 2, 3, 4]}, response_path="mean"),
        capability("cap-statistics-02", "statistical", "Compute perfect linear correlation.", 1, "statistics", "correlation", {"x": [1, 2, 3], "y": [2, 4, 6]}, response_path="pearson_r"),
        capability("cap-code-01", "code_execution", "Execute an isolated Python arithmetic program.", 42, "code", "execute", {"code": "print(6 * 7)", "timeout_seconds": 2, "memory_mb": 256}, response_path="stdout"),
        capability("cap-database-01", "database", "Insert two rows into the temporary SQLite database.", 2, "database", "insert", {"rows": [{"name": "a", "value": 2}, {"name": "b", "value": 4}]}, response_path="inserted"),
        capability("cap-database-02", "database", "Query the temporary SQLite rows in insertion order.", '[["a", 2.0], ["b", 4.0]]', "database", "query", {"sql": "SELECT name, value FROM items ORDER BY id"}, task_type="json", response_path="rows"),
        capability("cap-file-01", "file", "Write a confined text file.", 5, "file", "write", {"path": "note.txt", "content": "hello"}, response_path="bytes"),
        capability("cap-file-02", "file", "Read the confined text file.", "hello", "file", "read", {"path": "note.txt"}, task_type="exact_match", response_path="content"),
        capability("cap-file-03", "file", "Hash the confined text file.", "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824", "file", "hash", {"path": "note.txt"}, task_type="exact_match", response_path="sha256"),
        capability("cap-internet-01", "internet", "Fetch the public Silverwing repository metadata.", 200, "internet", "fetch", {"url": "https://api.github.com/repos/oledesug-source/silverwing-ml", "timeout_seconds": 15}, response_path="status"),
        capability("cap-hardware-01", "hardware", " inventory the exposed compute devices.", "cpu_only", "hardware", "inventory", {}, task_type="exact_match", response_path="accelerator"),
        capability("cap-hardware-02", "hardware", "Run a finite CPU matrix probe.", "true", "hardware", "cpu_probe", {"size": 16}, task_type="boolean", response_path="finite"),
    ]
    for name, rows in (("native-math.jsonl", native), ("capabilities.jsonl", capabilities)):
        path = OUT / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    # The legacy contamination item type has a smaller task enum; contamination
    # depends only on prompt/reference text, not on the SW-R02 scoring type.
    items = [BenchmarkItem(item_id=row["id"], prompt=row["prompt"], reference=row["reference"], category=row["category"], task_type="exact_match") for row in native + capabilities]
    reports = {}
    for label, corpus in (("original", ROOT / "experiments/corpus"), ("corrected", ROOT / "experiments/swr02/math-corrected-corpus")):
        reports[label] = audit_contamination(items, corpus, n=8, threshold=0.6)
    report = {
        "schema_version": "swr02-contamination-v1",
        "benchmark_files": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in ("native-math.jsonl", "capabilities.jsonl")},
        "audits": reports,
        "ok": all(report["ok"] for report in reports.values()),
        "policy": "Any flagged item must be removed or replaced before scoring; no flagged item is silently discarded.",
    }
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "swr02-benchmark-contamination.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "native_items": len(native), "capability_items": len(capabilities), "flagged": {key: value["flagged_items"] for key, value in reports.items()}}, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
