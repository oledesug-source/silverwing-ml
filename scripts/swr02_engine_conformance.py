#!/usr/bin/env python3
"""Direct computational-engine conformance evidence for SW-R02.

This report is deliberately separate from neural benchmark generations and
from fixture-directed ToolRegistry benchmark results.  Expected values are
calculated independently where practical; external services are not required
for the local qualification decision.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sympy as sp
from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations

from silverwing_platform.code_execution import CodeExecutionEngine
from silverwing_platform.database import DatabaseEngine
from silverwing_platform.files import FileEngine
from silverwing_platform.hardware import HardwareEngine
from silverwing_platform.math_engine import MathEngine
from silverwing_platform.quantum import QuantumEngine
from silverwing_platform.scientific import ScientificEngine
from silverwing_platform.statistics import StatisticsEngine


def main() -> int:
    checks: list[dict] = []

    def run(engine: str, operation: str, function, expected, *, independent: str, passed=None, status: str | None = None) -> None:
        started = time.perf_counter()
        try:
            actual = function()
            error = None
        except Exception as exc:  # preserve a failed conformance result
            actual = None
            error = f"{type(exc).__name__}: {exc}"
        if error is not None and status is None:
            status = "failed"
            passed = False
        if status is None:
            if passed is not None:
                status = "passed" if passed else "failed"
            else:
                status = "passed" if error is None and actual is not None else "failed"
        if passed is None:
            passed = status == "passed"
        checks.append({
            "engine": engine,
            "operation": operation,
            "status": status,
            "passed": bool(passed) if status == "passed" else False if status == "failed" else None,
            "expected": expected,
            "actual": actual,
            "error": error,
            "independent_method": independent,
            "elapsed_seconds": time.perf_counter() - started,
        })

    math_engine = MathEngine()
    percentage_expected = Fraction(37 * 200, 100)
    run(
        "math", "exact_percentage",
        lambda: math_engine.solve("What is 37% of 200?").answer,
        str(percentage_expected),
        independent="Fraction(37 * 200, 100)",
        passed=math_engine.solve("What is 37% of 200?").answer == str(percentage_expected),
    )
    # Use direct SymPy integration, not MathEngine.solve or its comparator, as
    # the independent mathematical reference for the polynomial integral.
    x = sp.Symbol("x")
    expected_integral = sp.integrate(4 * x**2 + 3 * x + 2, x)
    integral_answer = math_engine.solve("Evaluate the indefinite integral ∫ (4x^2 + 3x + 2) dx.").answer
    actual_integral = parse_expr(
        integral_answer.removesuffix(" + C").replace("^", "**"),
        local_dict={"x": x},
        transformations=standard_transformations + (implicit_multiplication_application,),
    )
    run(
        "math", "exact_polynomial_integral",
        lambda: integral_answer,
        sp.sstr(expected_integral) + " + C",
        independent="direct SymPy integrate(4*x**2 + 3*x + 2, x)",
        passed=sp.simplify(actual_integral - expected_integral) == 0,
    )
    run(
        "math", "scientific_notation_exactness",
        lambda: math_engine.solve("Evaluate 1e-3 + 2e-3.").answer,
        str(Fraction(3, 1000)),
        independent="Fraction(1, 1000) + Fraction(2, 1000)",
        passed=math_engine.solve("Evaluate 1e-3 + 2e-3.").answer == "3/1000",
    )

    science = ScientificEngine()
    run(
        "scientific", "linear_solve",
        lambda: science.execute("linear_solve", matrix=[[2, 1], [1, 3]], rhs=[5, 10]),
        {"solution": [1.0, 3.0]},
        independent="2*a+b=5 and a+3*b=10 => a=1, b=3",
        passed=(lambda value: all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(value["solution"], [1, 3])))(science.execute("linear_solve", matrix=[[2, 1], [1, 3]], rhs=[5, 10])),
    )
    run(
        "scientific", "definite_integral",
        lambda: science.execute("integrate", expression="x^2", lower=0, upper=3),
        {"value": 9.0},
        independent="integral_0^3 x^2 dx = 3^3/3 = 9",
        passed=math.isclose(science.execute("integrate", expression="x^2", lower=0, upper=3)["value"], 9.0, abs_tol=1e-8),
    )

    quantum = QuantumEngine()
    bell = quantum.execute("bell_state")
    run(
        "quantum", "bell_statevector",
        lambda: bell,
        {"probabilities": [0.5, 0.0, 0.0, 0.5], "backend": "local statevector"},
        independent="H then CX gives (|00> + |11>)/sqrt(2)",
        passed=all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(bell["probabilities"], [0.5, 0, 0, 0.5])),
    )

    statistics = StatisticsEngine()
    described = statistics.execute("describe", values=[1, 2, 3, 4])
    run(
        "statistics", "describe",
        lambda: described,
        {"mean": 2.5, "variance_sample": float(Fraction(5, 3))},
        independent="mean=(1+2+3+4)/4; sample variance=5/3",
        passed=math.isclose(described["mean"], 2.5) and math.isclose(described["variance_sample"], float(Fraction(5, 3))),
    )

    with tempfile.TemporaryDirectory(prefix="swr02-conformance-") as directory:
        root = Path(directory)
        database = DatabaseEngine(root / "conformance.sqlite")
        database.execute("insert", rows=[{"name": "a", "value": 2}, {"name": "b", "value": 4}])
        rows = database.execute("query", sql="SELECT name, value FROM items ORDER BY id")["rows"]
        run(
            "database", "temporary_readonly_query",
            lambda: rows,
            [["a", 2.0], ["b", 4.0]],
            independent="two inserted rows in primary-key order",
            passed=rows == [["a", 2.0], ["b", 4.0]],
        )
        files = FileEngine(root / "files")
        files.execute("write", path="note.txt", content="hello")
        digest = hashlib.sha256(b"hello").hexdigest()
        run(
            "file", "confined_write_read_hash",
            lambda: files.execute("read", path="note.txt"),
            {"content": "hello", "sha256": digest},
            independent="SHA-256 of the literal UTF-8 bytes b'hello'",
            passed=files.execute("read", path="note.txt")["content"] == "hello" and files.execute("hash", path="note.txt")["sha256"] == digest,
        )

    code = CodeExecutionEngine()
    if code.unshare is None:
        run("code", "isolated_arithmetic", lambda: None, "stdout 42", independent="print(6 * 7)", status="constrained")
    else:
        positive = code.execute("print(6 * 7)")
        run(
            "code", "isolated_arithmetic", lambda: positive,
            {"exit_code": 0, "stdout": "42\\n"},
            independent="6 * 7 = 42 in a fresh Python subprocess",
            passed=positive.get("ok") is True and positive.get("stdout", "").strip() == "42",
        )
        blocked = code.execute("import socket; socket.create_connection(('api.github.com', 443))")
        run(
            "code", "network_namespace_boundary",
            lambda: blocked,
            {"ok": False, "note": "DNS/network is expected to be unavailable in the namespace"},
            independent="the isolated socket connection must not succeed",
            passed=blocked.get("ok") is False,
        )

    hardware = HardwareEngine()
    inventory = hardware.execute("inventory")
    run(
        "hardware", "inventory",
        lambda: inventory,
        {"cpu_count_at_least": 1, "accelerator_declared": True},
        independent="local os/torch/device-node inventory",
        passed=bool(inventory.get("cpu_count", 0) >= 1 and inventory.get("accelerator")),
    )
    probe = hardware.execute("cpu_probe", size=16)
    run(
        "hardware", "finite_cpu_probe",
        lambda: probe,
        {"finite": True, "device": "cpu"},
        independent="finite NumPy matrix product on the exposed CPU",
        passed=probe.get("finite") is True and probe.get("device") == "cpu",
    )
    try:
        accelerator = hardware.execute("accelerator_probe")
        run("hardware", "accelerator_probe", lambda: accelerator, {"finite": True}, independent="local accelerator probe", passed=accelerator.get("finite") is True)
    except RuntimeError as exc:
        run("hardware", "accelerator_probe", lambda: None, "accelerator execution", independent="no accelerator is exposed", status="constrained")

    failed = [check for check in checks if check["status"] == "failed"]
    constrained = [check for check in checks if check["status"] == "constrained"]
    report = {
        "schema_version": "swr02-engine-conformance-v1",
        "ok": not failed,
        "qualification": "passed_with_documented_constraints" if constrained else "passed",
        "checks": checks,
        "failed_count": len(failed),
        "constrained_count": len(constrained),
        "separateness": {
            "neural_outputs": "experiments/eval/swr02-native-raw.json",
            "benchmark_tool_execution": ["experiments/eval/swr02-tool-math-raw.json", "experiments/eval/swr02-capabilities-raw.json"],
            "this_report": "direct engine conformance only; no neural correctness credit",
        },
        "limitations": [
            "Code execution uses user/network/mount/PID namespaces when available; filesystem isolation is false and is not claimed.",
            "Quantum execution is a local Qiskit statevector simulation, not QPU or cloud execution.",
            "Internet results are external-service observations, not a local mathematical conformance requirement.",
            "No accelerator or production hardware qualification is inferred when no accelerator is exposed.",
        ],
    }
    path = ROOT / "experiments/eval/swr02-engine-conformance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "qualification": report["qualification"], "checks": len(checks), "failed": len(failed), "constrained": len(constrained)}, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
