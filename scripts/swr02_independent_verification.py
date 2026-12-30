#!/usr/bin/env python3
"""Independent artifact, provenance, and raw-evidence checks for SW-R02."""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sympy as sp
from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations

from foundation.training import checkpoint_sha256


def load(name: str) -> dict:
    return json.loads((ROOT / "experiments/eval" / name).read_text(encoding="utf-8"))


def main() -> int:
    checks: list[dict] = []

    def check(name: str, passed: bool, evidence) -> None:
        checks.append({"name": name, "passed": bool(passed), "evidence": evidence})

    native = load("swr02-native-raw.json")
    tool_math = load("swr02-tool-math-raw.json")
    capabilities = load("swr02-capabilities-raw.json")
    conformance = load("swr02-engine-conformance.json")
    training = json.loads((ROOT / "experiments/checkpoints/swr02-native/training_report.json").read_text(encoding="utf-8"))
    initial_validation = load("swr02-initial-validation.json")
    final_validation = load("swr02-final-validation.json")

    # Independent exact arithmetic checks against saved tool outputs.  These
    # do not call MathEngine or use its answer comparator.
    percentage_item = next(item for item in tool_math["items"] if item["item_id"] == "native-arithmetic-02")
    percentage_actual = percentage_item["tool_execution"]["output"]["answer"]
    percentage_expected = str(Fraction(37 * 200, 100))
    check("independent_exact_percentage", percentage_actual == percentage_expected, {"actual": percentage_actual, "expected": percentage_expected, "method": "Fraction(37*200,100)"})

    integral_item = next(item for item in tool_math["items"] if item["item_id"] == "native-integration-02")
    integral_actual = integral_item["tool_execution"]["output"]["answer"]
    x = sp.Symbol("x")
    expected_integral = sp.integrate(4 * x**2 + 3 * x + 2, x)
    actual_integral = parse_expr(
        integral_actual.removesuffix(" + C").replace("^", "**"),
        local_dict={"x": x},
        transformations=standard_transformations + (implicit_multiplication_application,),
    )
    check("independent_exact_integral", sp.simplify(actual_integral - expected_integral) == 0, {"actual": integral_actual, "direct_sympy_integral": sp.sstr(expected_integral) + " + C"})

    bell = next(item for item in capabilities["items"] if item["item_id"] == "cap-quantum-01")
    bell_probabilities = bell["tool_execution"]["output"]["probabilities"]
    analytical = [0.5, 0.0, 0.0, 0.5]
    check("bell_state_analytical", len(bell_probabilities) == 4 and all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(bell_probabilities, analytical)), {"simulator_probabilities": bell_probabilities, "analytical_probabilities": analytical})
    check("direct_engine_conformance", conformance["ok"] is True and conformance["failed_count"] == 0, {"qualification": conformance["qualification"], "checks": len(conformance["checks"]), "constrained": conformance["constrained_count"]})

    # Check internal consistency rather than demanding a particular neural
    # accuracy.  A poor native model is a quality result, not evidence corruption.
    native_correct = sum(bool(item["correctness"]) for item in native["items"])
    tool_correct = sum(bool(item["correctness"]) for item in tool_math["items"])
    check(
        "native_and_tool_separation",
        native["metrics"]["correct"] == native_correct
        and tool_math["metrics"]["correct"] == tool_correct
        and tool_math["metrics"]["native_diagnostic_n"] == len(tool_math["items"])
        and all(item["native"]["role"] == "diagnostic_only_not_tool_planner" for item in tool_math["items"]),
        {"native_correct": native_correct, "tool_correct": tool_correct, "native_diagnostic_correct": tool_math["metrics"]["native_diagnostic_correct"]},
    )

    required_native = {"raw_output", "raw_text", "generated_text", "token_ids", "generated_token_ids", "prompt_text", "prompt_token_ids", "elapsed_seconds"}
    native_items = native["items"] + tool_math["items"] + capabilities["items"]
    check(
        "raw_prompt_generation_evidence_schema",
        all(item.get("native") and required_native <= set(item["native"]) for item in native_items),
        {"items": len(native_items), "required_fields": sorted(required_native)},
    )
    check(
        "raw_tool_execution_schema",
        all(item.get("tool_execution") and item["tool_execution"].get("raw_output") and item["tool_execution"].get("elapsed_seconds", -1) >= 0 for item in tool_math["items"] + capabilities["items"]),
        {"items": len(tool_math["items"]) + len(capabilities["items"])},
    )
    check(
        "per_item_timing_and_scoring",
        all(item["timing"].get("total_seconds", -1) >= 0 and isinstance(item["parsing"], dict) and isinstance(item["correctness"], bool) for item in native_items),
        {"items": len(native_items)},
    )

    initial_path = ROOT / "experiments/checkpoints/swr02-initial/initial.pt"
    final_path = ROOT / "experiments/checkpoints/swr02-native/final.pt"
    initial_hash = checkpoint_sha256(initial_path)
    final_hash = checkpoint_sha256(final_path)
    provenance_ok = (
        training["init_from"] == "experiments/checkpoints/swr02-initial/initial.pt"
        and training["require_init_provenance"] is True
        and training["init_checkpoint_sha256"] == initial_hash
        and training["init_checkpoint_provenance"]["dataset_hash"] == training["dataset_hash"]
        and training["final_checkpoint_sha256"] == final_hash
        and training["require_clean_repo"] is True
    )
    check("checkpoint_and_initialization_binding", provenance_ok, {"initial_sha256": initial_hash, "final_sha256": final_hash, "init_from": training["init_from"], "require_init_provenance": training["require_init_provenance"]})
    check(
        "full_validation_binding_and_improvement",
        initial_validation["checkpoint_sha256"] == initial_hash
        and final_validation["checkpoint_sha256"] == final_hash
        and final_validation["validation_loss"] < initial_validation["validation_loss"]
        and final_validation["validation_blocks"] == initial_validation["validation_blocks"] == 56,
        {"initial_loss": initial_validation["validation_loss"], "final_loss": final_validation["validation_loss"], "blocks": final_validation["validation_blocks"]},
    )

    report = {
        "schema_version": "swr02-independent-verification-v1",
        "ok": all(item["passed"] for item in checks),
        "checks": checks,
        "native_quality": {"correct": native_correct, "n": len(native["items"]), "accuracy": native["metrics"]["accuracy"], "qualified_for_capability_claim": False},
        "note": "Independent checks use separate arithmetic/SymPy references and artifact/schema validation. Native quality and external service observations are reported separately.",
    }
    path = ROOT / "experiments/eval/swr02-independent-verification.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "checks": len(checks), "failed": [item["name"] for item in checks if not item["passed"]]}, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
