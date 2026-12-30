"""Controlled native/text and gated tool evaluation for SW-R07."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from foundation.swr07.artifacts import directory_manifest, load_json, source_model, write_json
from foundation.swr07.benchmark import normalize_text, numeric_equal, parse_model_tool_calls, read_jsonl, validate_benchmark
from foundation.swr07.execution import execute_tool
from foundation.swr07.runtime import assert_qualification_runtime, evaluate_items, generate_text, load_official_model


def read_items(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = Path(path)
    if source.suffix == ".jsonl":
        rows = read_jsonl(source)
        manifest = {"domains": sorted({row["domain"] for row in rows})}
        validate_benchmark(manifest, rows)
        return manifest, rows
    value = load_json(source)
    rows = value["items"] if isinstance(value, dict) else value
    manifest = value if isinstance(value, dict) else {"domains": sorted({row["domain"] for row in rows})}
    validate_benchmark(manifest, rows)
    return manifest, rows


def check_gpu_report(path: str | Path, model_name: str, device: str) -> dict[str, Any]:
    report = load_json(path)
    required = {"allocation", "forward_finite_loss", "backward_completed", "optimizer_changed_lora_parameters", "checkpoint_saved", "checkpoint_reloaded_equal"}
    if not report.get("model_qualification") or report.get("model") != model_name:
        raise ValueError("evaluation requires a passed GPU qualification for the same model")
    if report.get("device_requested") != device:
        raise ValueError("evaluation device differs from the qualified device")
    assert_qualification_runtime(report)
    if not required.issubset(report.get("checks", {})) or not all(report["checks"].get(name) for name in required):
        raise ValueError("GPU qualification checks are incomplete")
    return report


def check_adapter_lineage(adapter_path: str | Path, training_report_path: str | Path, model_name: str) -> dict[str, Any]:
    report = load_json(training_report_path)
    if report.get("model") != model_name or report.get("base_revision") != source_model(model_name)["revision"]:
        raise ValueError("adapter training report does not match the selected official base")
    if report.get("adapter_status") != "unpromoted" or report.get("production_ready") is not False:
        raise ValueError("adapter is not in the required unpromoted state")
    if report.get("qualification_answers_used_for_training") is not False:
        raise ValueError("training lineage does not certify qualification-answer exclusion")
    if report.get("steps_completed") != report.get("steps_requested"):
        raise ValueError("training did not complete its fixed step count")
    if Path(report.get("adapter_path", "")).resolve() != Path(adapter_path).resolve():
        raise ValueError("adapter path differs from the training report")
    actual = directory_manifest(adapter_path)
    if actual != report.get("adapter_files"):
        raise ValueError("adapter files differ from the training hash manifest")
    return {"training_report": str(training_report_path), "adapter_path": str(adapter_path), "adapter_files": actual, "lineage_verified": True}


def _write_raw(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True, default=str) + "\n" for row in rows), encoding="utf-8")


def _runtime_metadata(model_name: str, device: str, gpu_report: dict[str, Any]) -> dict[str, Any]:
    import torch
    import transformers
    return {
        "model": model_name,
        "base_revision": source_model(model_name)["revision"],
        "device": device,
        "gpu_qualification_report": gpu_report,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
    }


def run_native_evaluation(model_name: str, model_path: str | Path, items_path: str | Path, output_dir: str | Path, *, gpu_report_path: str | Path, device: str = "cuda:0", adapter_path: str | Path | None = None, training_report_path: str | Path | None = None, seed: int = 0, max_new_tokens: int = 256) -> dict[str, Any]:
    """Run native/text items only; tool-assisted items are rejected."""
    gpu_report = check_gpu_report(gpu_report_path, model_name, device)
    _, items = read_items(items_path)
    if any(item.get("allow_tools") for item in items):
        raise ValueError("native evaluator received a tool-assisted item; use the separate tool evaluator")
    lineage = None
    if adapter_path is not None:
        if training_report_path is None:
            raise ValueError("adapted evaluation requires its training report")
        lineage = check_adapter_lineage(adapter_path, training_report_path, model_name)
    model, tokenizer = load_official_model(model_name, model_path, device=device, adapter_path=adapter_path)
    raw, summary = evaluate_items(model, tokenizer, items, seed=seed, max_new_tokens=max_new_tokens)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_raw(output / "raw-generations.jsonl", raw)
    report = {
        "schema_version": "swr07-native-evaluation-v1",
        "status": "completed_native_text_only_unpromoted",
        "mode": "native_text_only",
        "items_path": str(items_path),
        "adapter": lineage,
        "summary": summary,
        "raw_generations": str(output / "raw-generations.jsonl"),
        "runtime": _runtime_metadata(model_name, device, gpu_report),
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "production_ready": False,
        "capability_qualified": False,
        "notes": "Scores are raw deterministic results, not a capability or production promotion decision.",
    }
    write_json(output / "summary.json", report)
    return report


def _security_gate(path: str | Path) -> dict[str, Any]:
    report = load_json(path)
    if report.get("passed") is not True or report.get("python_execution_enabled") is not True:
        raise ValueError("independent filesystem/process isolation self-test did not pass")
    if "infrastructure security evidence" not in report.get("scope", ""):
        raise ValueError("security report has the wrong scope")
    if not report.get("cases") or not all(case.get("passed") for case in report["cases"]):
        raise ValueError("one or more isolation cases failed")
    return report


def _actual_output(result: dict[str, Any]) -> str:
    if result.get("stdout") is not None:
        return str(result["stdout"]).strip()
    if result.get("output") is not None:
        return json.dumps(result["output"], sort_keys=True, default=str)
    return ""


def _tool_correct(actual: str, item: dict[str, Any]) -> bool:
    accepted = item.get("accept", [item.get("expected")])
    if not isinstance(accepted, list):
        accepted = [accepted]
    for candidate in accepted:
        if candidate is None:
            continue
        if numeric_equal(actual, candidate, tolerance=__import__("decimal").Decimal(str(item.get("tolerance", 0)))):
            return True
        if normalize_text(actual) == normalize_text(candidate):
            return True
    return False


def run_tool_evaluation(model_name: str, model_path: str | Path, items_path: str | Path, output_dir: str | Path, *, gpu_report_path: str | Path, security_report_path: str | Path, workspace: str | Path, device: str = "cuda:0", adapter_path: str | Path | None = None, training_report_path: str | Path | None = None, seed: int = 0, max_new_tokens: int = 256) -> dict[str, Any]:
    """Evaluate model-emitted tool calls with an independently passed sandbox."""
    gpu_report = check_gpu_report(gpu_report_path, model_name, device)
    security = _security_gate(security_report_path)
    _, all_items = read_items(items_path)
    items = [item for item in all_items if item.get("allow_tools")]
    if not items:
        raise ValueError("tool evaluator requires items with allow_tools=true")
    lineage = None
    if adapter_path is not None:
        if training_report_path is None:
            raise ValueError("adapted tool evaluation requires its training report")
        lineage = check_adapter_lineage(adapter_path, training_report_path, model_name)
    model, tokenizer = load_official_model(model_name, model_path, device=device, adapter_path=adapter_path)
    raw: list[dict[str, Any]] = []
    valid_calls = 0
    execution_attempts = 0
    successful_executions = 0
    completed = 0
    for index, item in enumerate(items):
        generation = generate_text(model, tokenizer, item["prompt"], seed=seed + index, max_new_tokens=max_new_tokens, tools=item["tools"])
        calls = parse_model_tool_calls(generation["raw_output"])
        expected_tool = item.get("expected_tool")
        allowed_arguments = {"calculator": {"expression"}, "python_exec": {"code"}, "file_read": {"path"}}
        valid = (
            len(calls) == 1
            and calls[0]["name"] in allowed_arguments
            and set(calls[0]["arguments"]) == allowed_arguments[calls[0]["name"]]
            and (expected_tool is None or calls[0]["name"] == expected_tool)
        )
        if valid:
            valid_calls += 1
        execution: dict[str, Any] = {"attempted": False, "result": None}
        actual = ""
        if valid:
            execution_attempts += 1
            execution["attempted"] = True
            execution["result"] = execute_tool(calls[0], security_passed=True, workspace=workspace)
            successful_executions += int(bool(execution["result"].get("ok")))
            actual = _actual_output(execution["result"])
        correct = valid and _tool_correct(actual, item)
        completed += int(correct)
        raw.append({
            "item_id": item["id"], "domain": item["domain"], **generation,
            "parsed_calls": calls, "valid_structured_call": valid,
            "execution": execution, "correct": correct,
            "security_report": str(security_report_path),
        })
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_raw(output / "raw-generations.jsonl", raw)
    report = {
        "schema_version": "swr07-tool-evaluation-v1",
        "status": "completed_gated_tool_evaluation_unpromoted",
        "mode": "tool_assisted_only",
        "items_path": str(items_path),
        "adapter": lineage,
        "summary": {
            "items": len(items), "valid_structured_calls": valid_calls,
            "execution_attempts": execution_attempts,
            "successful_executions": successful_executions,
            "task_completion": completed,
            "task_completion_rate": completed / len(items) if items else None,
        },
        "raw_generations": str(output / "raw-generations.jsonl"),
        "runtime": _runtime_metadata(model_name, device, gpu_report),
        "security": {"report": str(security_report_path), "passed": True, "scope": security["scope"]},
        "seed": seed, "max_new_tokens": max_new_tokens,
        "production_ready": False, "capability_qualified": False,
        "notes": "Only model-emitted structured calls were executed. Fixed security probes are infrastructure evidence, not model tool capability.",
    }
    write_json(output / "summary.json", report)
    return report


__all__ = [
    "check_adapter_lineage", "check_gpu_report", "read_items", "run_native_evaluation",
    "run_tool_evaluation",
]
