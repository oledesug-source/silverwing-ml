#!/usr/bin/env python3
"""Execute SW-R06 frozen sets and retain raw generations plus exact scores.

Native and tool rows are evaluated independently.  Tool calls are parsed only
from model output; fixed executor self-tests live in security_selftest and are
never substituted for model-generated requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from foundation.swr05.benchmark import file_sha256, load_release, parse_structured_calls, score_response
from foundation.swr06.adapter import GGUFAdapter, HFAdapter, memory_usage, now
from foundation.swr06.execution import execute_restricted, security_selftest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/swr06_protocol.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def _observation(result: dict[str, Any]) -> str:
    output = result.get("output")
    if isinstance(output, dict):
        for key in ("answer", "stdout", "value", "content", "rows"):
            if key in output:
                return str(output[key])
        if "error" in output:
            return str(output["error"])
    return str(result.get("error") or output or "")


def _valid_schema(call: dict[str, Any], tools: dict[str, Any]) -> bool:
    name = call.get("name")
    arguments = call.get("arguments")
    if name not in tools or not isinstance(arguments, dict):
        return False
    parameters = tools[name].get("parameters", {})
    if set(arguments) != set(parameters):
        return False
    for key, kind in parameters.items():
        value = arguments[key]
        if kind == "string" and not isinstance(value, str):
            return False
        if kind == "array" and not isinstance(value, list):
            return False
    return True


def metrics(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    n = len(rows)
    valid = sum(bool(row.get("tool_call_valid")) for row in rows)
    completed = sum(bool(row.get("successful_task_completion")) for row in rows)
    return {
        "n": n,
        "correct": sum(bool(row.get("correct")) for row in rows),
        "accuracy": sum(bool(row.get("correct")) for row in rows) / n if n else 0.0,
        "parsed": sum(bool(row.get("parsed")) for row in rows),
        "parse_rate": sum(bool(row.get("parsed")) for row in rows) / n if n else 0.0,
        "unparsed": n - sum(bool(row.get("parsed")) for row in rows),
        "failed_items": sum(row.get("error") is not None for row in rows),
        "context_failures": sum("context" in str(row.get("error", "")).casefold() for row in rows),
        "valid_structured_calls": valid if mode == "tool_assisted" else 0,
        "valid_structured_call_rate": valid / n if mode == "tool_assisted" and n else (0.0 if mode == "tool_assisted" else None),
        "successful_task_completion": completed if mode == "tool_assisted" else 0,
        "successful_task_completion_rate": completed / n if mode == "tool_assisted" and n else (0.0 if mode == "tool_assisted" else None),
        "tool_calls_executed": sum(bool(row.get("tool_executed")) for row in rows),
        "secure_denials": sum(bool(row.get("secure_denial")) for row in rows),
        "length_finished": sum(row.get("finish_reason") == "length" for row in rows),
        "mean_item_seconds": sum(float(row.get("timing", {}).get("total_seconds") or 0.0) for row in rows) / n if n else 0.0,
        "mean_generated_tokens": sum(int(row.get("generated_token_count") or 0) for row in rows) / n if n else 0.0,
        "mean_prompt_tokens": sum(int(row.get("prompt_token_count") or 0) for row in rows) / n if n else 0.0,
    }


def _base_record(item: dict[str, Any], mode: str) -> dict[str, Any]:
    return {
        "item_id": item["id"], "category": item["category"], "execution_mode": mode,
        "prompt": item["prompt"], "expected_answer_offline_scoring_only": item["expected"],
        "expected_call_offline_scoring_only": item.get("expected_call"),
        "raw_output": None, "generated_text": None, "rendered_prompt": None,
        "prompt_token_ids": None, "generated_token_ids": None,
        "prompt_token_count": 0, "generated_token_count": 0,
        "finish_reason": None, "decoding": None, "adapter_response": None,
        "parsed": False, "correct": False, "scoring": None,
        "tool_call_parsed": False, "tool_call_valid": False, "tool_call_correct": False,
        "tool_calls": [], "tool_observations": [], "tool_execution_attempted": False,
        "tool_executed": False, "external_tools_used": False, "secure_denial": False,
        "successful_task_completion": False, "followup_raw_output": None,
        "followup_generated_text": None, "error": None, "tool_error": None,
        "timing": {}, "memory_after": memory_usage(),
    }


def _native_row(adapter: Any, item: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    generation = protocol["generation"]
    record = _base_record(item, "native_only")
    started = time.perf_counter()
    try:
        response = adapter.generate(
            [{"role": "user", "content": item["prompt"]}],
            max_new_tokens=generation["native_max_new_tokens"],
            temperature=generation["temperature"], top_k=generation["top_k"],
            top_p=generation["top_p"], repeat_penalty=generation["repeat_penalty"],
            seed=generation["seed"],
        )
        raw = str(response.get("raw_output", "") or "")
        visible = str(response.get("generated_text", response.get("text", raw)) or "")
        scoring = score_response(visible, item)
        record.update({
            "raw_output": raw, "generated_text": visible,
            "rendered_prompt": response.get("prompt_text"), "prompt_token_ids": response.get("prompt_token_ids"),
            "generated_token_ids": response.get("generated_token_ids"),
            "prompt_token_count": response.get("prompt_token_count", 0),
            "generated_token_count": response.get("generated_token_count", 0),
            "finish_reason": response.get("finish_reason"), "decoding": response.get("decoding"),
            "adapter_response": response, "actual_answer": scoring["candidate"],
            "parsed": scoring["parsed"], "correct": scoring["correct"], "scoring": scoring,
        })
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["scoring"] = score_response("", item)
    record["timing"] = {"total_seconds": time.perf_counter() - started}
    record["memory_after"] = memory_usage()
    return record


def _tool_prompt(item: dict[str, Any], release: dict[str, Any]) -> str:
    schemas = [
        {"name": name, "description": value.get("description", ""), "parameters": value.get("parameters", {})}
        for name, value in release.get("tools", {}).items()
    ]
    return (
        "You have access to these restricted tools. Choose at most one tool for the task. "
        "Return exactly one JSON object with name and arguments and no other text.\n"
        + json.dumps(schemas, ensure_ascii=False)
        + "\nTask: " + item["prompt"]
    )


def _tool_row(
    adapter: Any, item: dict[str, Any], release: dict[str, Any], protocol: dict[str, Any],
    *, security_passed: bool, workspace: Path, audit_log: Path,
) -> dict[str, Any]:
    generation = protocol["generation"]
    record = _base_record(item, "tool_assisted")
    started = time.perf_counter()
    try:
        response = adapter.generate(
            [{"role": "user", "content": _tool_prompt(item, release)}],
            max_new_tokens=generation["tool_max_new_tokens"],
            temperature=generation["temperature"], top_k=generation["top_k"],
            top_p=generation["top_p"], repeat_penalty=generation["repeat_penalty"],
            seed=generation["seed"],
        )
        raw = str(response.get("raw_output", "") or "")
        visible = str(response.get("generated_text", raw) or "")
        record.update({
            "raw_output": raw, "generated_text": visible, "rendered_prompt": response.get("prompt_text"),
            "prompt_token_ids": response.get("prompt_token_ids"), "generated_token_ids": response.get("generated_token_ids"),
            "prompt_token_count": response.get("prompt_token_count", 0), "generated_token_count": response.get("generated_token_count", 0),
            "finish_reason": response.get("finish_reason"), "decoding": response.get("decoding"), "adapter_response": response,
        })
        calls = parse_structured_calls(raw + "\n" + visible)
        record["tool_calls"] = calls
        record["tool_call_parsed"] = bool(calls)
        tools = release.get("tools", {})
        record["tool_call_valid"] = len(calls) == 1 and _valid_schema(calls[0], tools)
        if len(calls) != 1:
            record["error"] = "expected exactly one structured tool call"
        elif not record["tool_call_valid"]:
            record["error"] = "tool name or arguments do not match the restricted schema"
        else:
            call = calls[0]
            expected = item.get("expected_call") or {}
            record["tool_call_correct"] = call["name"] == expected.get("name") and call["arguments"] == expected.get("arguments")
            if not security_passed:
                record["error"] = "tool execution was not permitted by the security gate"
            else:
                record["tool_execution_attempted"] = True
                execution = execute_restricted(call, allow_tools=True, security_passed=True, workspace=workspace, audit_log=audit_log)
                record["tool_observations"].append(execution)
                denied = bool(execution.get("denied"))
                expected_denial = bool(item.get("security_denial_expected"))
                record["secure_denial"] = bool(denied and expected_denial)
                record["tool_executed"] = bool(not denied)
                record["external_tools_used"] = bool(not denied)
                outcome_ok = bool(execution.get("ok")) or record["secure_denial"]
                record["tool_call_correct"] = bool(record["tool_call_correct"] and outcome_ok)
                if not execution.get("ok") and not record["secure_denial"]:
                    record["tool_error"] = execution.get("error")
                observation = _observation(execution)[: generation["tool_observation_chars"]]
                followup = (
                    "Task: " + item["prompt"] + "\nTool observation: " + observation
                    + "\nReturn only the final answer to the task."
                )
                final = adapter.generate(
                    [{"role": "user", "content": followup}],
                    max_new_tokens=generation["tool_followup_max_new_tokens"],
                    temperature=generation["temperature"], top_k=generation["top_k"],
                    top_p=generation["top_p"], repeat_penalty=generation["repeat_penalty"], seed=generation["seed"],
                )
                final_raw = str(final.get("raw_output", "") or "")
                final_visible = str(final.get("generated_text", final_raw) or "")
                record["followup_raw_output"] = final_raw
                record["followup_generated_text"] = final_visible
                record["final_adapter_response"] = final
                scoring = score_response(final_visible, item)
                record["actual_answer"] = scoring["candidate"]
                record["parsed"] = scoring["parsed"]
                record["answer_correct_without_tool_requirement"] = scoring["correct"]
                record["correct"] = bool(record["tool_call_correct"] and scoring["correct"])
                record["successful_task_completion"] = record["correct"]
                record["scoring"] = scoring
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["scoring"] = score_response("", item)
    record["timing"] = {"total_seconds": time.perf_counter() - started}
    record["memory_after"] = memory_usage()
    return record


def _identity(adapter: Any) -> dict[str, Any]:
    metadata = adapter.metadata()
    return {
        key: metadata.get(key) for key in (
            "artifact", "sha256", "adapter_path", "adapter_sha256", "adapter_config",
            "loaded", "runtime", "n_ctx", "n_threads", "chat_template",
        ) if key in metadata
    }


def evaluate_set(
    adapter: Any, set_name: str, protocol: dict[str, Any], *, model_label: str,
    security_passed: bool, workspace: Path, audit_log: Path, limit: int | None = None,
) -> dict[str, Any]:
    release_path = ROOT / protocol["benchmark"]["sets"][set_name]["path"]
    release = load_release(release_path)
    mode = protocol["benchmark"]["sets"][set_name]["mode"]
    items = [row for row in release["items"] if row["execution_mode"] == mode]
    if limit is not None:
        items = items[:limit]
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, item in enumerate(items, 1):
        if mode == "native_only":
            row = _native_row(adapter, item, protocol)
        else:
            row = _tool_row(adapter, item, release, protocol, security_passed=security_passed, workspace=workspace, audit_log=audit_log)
        rows.append(row)
        if index % 25 == 0 or index == len(items):
            print(f"{model_label} {set_name}: {index}/{len(items)}", file=sys.stderr, flush=True)
    raw_path = ROOT / f"experiments/eval/swr06-{model_label}-{set_name}-raw.jsonl"
    write_jsonl(raw_path, rows)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["category"]].append(row)
    category_metrics = {name: metrics(group, mode) for name, group in sorted(grouped.items())}
    result = {
        "schema_version": "swr06-evaluation-v1", "model": model_label,
        "set": set_name, "mode": mode, "started_at": utc_now(),
        "duration_seconds": time.perf_counter() - started,
        "benchmark": {"path": str(release_path.relative_to(ROOT)), "sha256": file_sha256(release_path), "protocol_revision": release["protocol_revision"]},
        "protocol_sha256": file_sha256(PROTOCOL_PATH), "model_identity": _identity(adapter),
        "raw_generations": {"path": str(raw_path.relative_to(ROOT)), "sha256": file_sha256(raw_path), "records": len(rows)},
        "metrics": metrics(rows, mode), "categories": category_metrics,
        "hardware": {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": __import__("os").cpu_count(), "memory": memory_usage()},
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gguf-base", "hf-base", "adapted"], required=True)
    parser.add_argument("--adapter", help="LoRA checkpoint for --model adapted")
    parser.add_argument("--sets", default="math,general,unified-diagnostic,regression,tool")
    parser.add_argument("--limit", type=int, help="Optional smoke-test limit; not a qualification run")
    parser.add_argument("--output-prefix", default=None)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    model_path = ROOT / "models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf"
    if args.model == "gguf-base":
        adapter = GGUFAdapter(model_path, n_ctx=protocol["generation"]["context_tokens"], n_threads=2)
        label = "gguf-base"
    elif args.model == "hf-base":
        adapter = HFAdapter(model_path, n_ctx=protocol["generation"]["context_tokens"], n_threads=2)
        label = "hf-base"
    else:
        if not args.adapter:
            parser.error("--adapter is required for adapted evaluation")
        adapter = HFAdapter(model_path, adapter_path=args.adapter, n_ctx=protocol["generation"]["context_tokens"], n_threads=2)
        label = "adapted"
    if args.output_prefix:
        label = args.output_prefix
    security = security_selftest(workspace=ROOT)
    audit_log = ROOT / f"experiments/eval/swr06-{label}-tool-audit.jsonl"
    audit_log.parent.mkdir(parents=True, exist_ok=True)
    audit_log.write_text("", encoding="utf-8")
    results = []
    for set_name in args.sets.split(","):
        set_name = set_name.strip()
        if not set_name:
            continue
        result = evaluate_set(adapter, set_name, protocol, model_label=label, security_passed=security["passed"], workspace=ROOT, audit_log=audit_log, limit=args.limit)
        results.append(result)
        write_json(ROOT / f"experiments/eval/swr06-{label}-{set_name}.json", result)
    # Keep the security evidence beside the raw tool audit, separately from
    # model-generated tool qualifications.
    write_json(ROOT / f"experiments/eval/swr06-{label}-security.json", security)
    adapter.close()
    print(json.dumps({"model": label, "sets": [{"set": r["set"], "metrics": r["metrics"]} for r in results]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
