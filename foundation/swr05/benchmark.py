"""Independent SW-R05 benchmark execution and exact scoring.

Native-only items never construct an executor.  Tool-assisted items require an
explicit permission flag, use only the restricted executor, and retain raw model
outputs and all failures.  No reference answer is ever supplied to the model.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from foundation.swr04.benchmark import _final_candidate, _memory, _normalize, _number

SCORER_VERSION = "swr05-independent-exact-v1"
PROTOCOL_VERSION = "swr05-protocol-v1"
SCHEMA_VERSION = "swr05-held-out-v1"
TOOL_OBSERVATION_CHARS = 32


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _accepted(item: dict[str, Any]) -> list[str]:
    values = item.get("accept", [])
    if not isinstance(values, list):
        values = [values]
    return [str(item.get("expected", ""))] + [str(value) for value in values if str(value)]


def _json_values(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    values: list[Any] = []
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, (dict, list)):
            values.append(value)
    return values


def score_response(response: Any, item: dict[str, Any]) -> dict[str, Any]:
    """Score a visible model response without executing or evaluating it.

    Numeric scoring only parses a number/fraction and compares it with the
    independently stored reference.  It never evaluates a model-generated
    expression with a calculator.
    """
    kind = str(item.get("task_type", "exact_text"))
    if kind == "exact_match":
        kind = "exact_text"
    candidate = _final_candidate(response)
    accepted = _accepted(item)
    result: dict[str, Any] = {
        "task_type": kind, "candidate": candidate, "expected": str(item.get("expected", "")),
        "parsed": False, "correct": False, "scorer": SCORER_VERSION,
    }
    if kind == "numeric":
        # SW-R05 native mathematics accepts a bare numeric/fraction literal or
        # an explicit ANSWER:/Final Answer: marker.  In particular, do not turn
        # an arbitrary expression such as ``2+2=4`` into a calculator-assisted
        # native answer by extracting its last number.
        has_marker = bool(re.search(r"(?:^|\n)\s*(?:final\s+answer|answer)\s*:\s*", str(response or ""), re.I))
        bare = re.fullmatch(r"[-+]?\d+(?:\s*/\s*\d+)?(?:\.\d+)?(?:[eE][-+]?\d+)?", _normalize(candidate).replace(",", ""))
        predicted = _number(candidate) if (has_marker or bare) else None
        references = [_number(value) for value in accepted]
        result["predicted_value"] = str(predicted) if predicted is not None else None
        result["reference_values"] = [str(value) for value in references if value is not None]
        result["parsed"] = predicted is not None
        result["correct"] = bool(predicted is not None and any(predicted == ref for ref in references if ref is not None))
        return result
    if kind == "boolean":
        normalized = _normalize(candidate).casefold()
        match = re.match(r"^(yes|no)\b", normalized)
        predicted = match.group(1) if match else normalized
        result["predicted_value"] = predicted
        result["parsed"] = predicted in {"yes", "no"}
        result["correct"] = bool(result["parsed"] and predicted == _normalize(item["expected"]).casefold())
        return result
    if kind == "classification":
        folded = _normalize(candidate).casefold()
        allowed = [_normalize(value).casefold() for value in accepted]
        result["predicted_value"] = _normalize(candidate)
        result["parsed"] = folded in allowed
        result["correct"] = result["parsed"]
        return result
    if kind == "json":
        expected_values = _json_values(str(item.get("expected", "")))
        predicted_values = _json_values(str(response or ""))
        result["predicted_value"] = predicted_values[-1] if predicted_values else None
        result["parsed"] = bool(predicted_values)
        result["correct"] = any(value in expected_values for value in predicted_values)
        return result
    if kind in {"exact_text", "code", "phrase"}:
        normalized = _normalize(candidate)
        folded = normalized.casefold()
        accepted_normalized = [_normalize(value).casefold() for value in accepted]
        if kind == "code":
            folded = re.sub(r"\s+", "", folded)
            accepted_normalized = [re.sub(r"\s+", "", value) for value in accepted_normalized]
        result["predicted_value"] = normalized
        result["parsed"] = bool(normalized)
        if kind == "phrase":
            result["correct"] = any(_normalize(value).casefold() in folded for value in accepted if len(_normalize(value)) >= 4)
        else:
            result["correct"] = folded in accepted_normalized
        return result
    raise ValueError(f"unsupported SW-R05 task type: {kind}")


def load_release(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("SW-R05 release has an invalid schema_version")
    if raw.get("protocol_revision") != PROTOCOL_VERSION:
        raise ValueError("SW-R05 release has an invalid protocol_revision")
    items = raw.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("SW-R05 release has no items")
    ids: set[str] = set()
    for row in items:
        if not isinstance(row, dict):
            raise ValueError("SW-R05 items must be objects")
        item_id = str(row.get("id", ""))
        if not item_id or item_id in ids:
            raise ValueError("SW-R05 item IDs must be present and unique")
        ids.add(item_id)
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"missing prompt for {item_id}")
        if "expected" not in row or not str(row["expected"]).strip():
            raise ValueError(f"missing reference for {item_id}")
        if row.get("execution_mode") not in {"native_only", "tool_assisted"}:
            raise ValueError(f"invalid execution mode for {item_id}")
        if row["execution_mode"] == "tool_assisted" and not isinstance(row.get("expected_call"), dict):
            raise ValueError(f"tool item {item_id} needs expected_call")
    return raw


def parse_structured_calls(text: Any) -> list[dict[str, Any]]:
    """Parse JSON and the small XML tool forms without executing anything."""
    clean = re.sub(r"<\|[^|]*\|>", "", str(text or ""))
    calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", clean):
        try:
            value, _ = decoder.raw_decode(clean[match.start():])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        if isinstance(value.get("name"), str) and isinstance(value.get("arguments"), dict):
            calls.append({"name": value["name"], "arguments": value["arguments"], "format": "json"})
        function = value.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(arguments, dict):
                calls.append({"name": function["name"], "arguments": arguments, "format": "openai_json"})
    # XML forms are also scanned as JSON objects above when their payload is a
    # complete object.  These expressions cover whitespace/newline variants.
    for tag in ("tool", "tool_call"):
        pattern = "<" + tag + r">\s*(\{.*?\})\s*</" + tag + ">"
        for match in re.finditer(pattern, clean, re.S):
            try:
                value = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(value.get("name"), str) and isinstance(value.get("arguments"), dict):
                calls.append({"name": value["name"], "arguments": value["arguments"], "format": "xml"})
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for call in calls:
        key = call["name"] + json.dumps(call["arguments"], sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            unique.append(call)
    return unique


def _observation_text(execution: dict[str, Any]) -> str:
    output = execution.get("output")
    if isinstance(output, dict):
        for key in ("answer", "stdout", "value", "content", "rows"):
            if key in output:
                return str(output[key])
        if "error" in output:
            return str(output["error"])
    return str(execution.get("error") or output or "")


def _metrics(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    n = len(rows)
    correct = sum(bool(row.get("correct")) for row in rows)
    parsed = sum(bool(row.get("parsed")) for row in rows)
    valid_calls = sum(bool(row.get("tool_call_valid")) for row in rows)
    successful = sum(bool(row.get("successful_task_completion")) for row in rows)
    return {
        "n": n, "correct": correct, "accuracy": correct / n if n else 0.0,
        "parsed": parsed, "parse_rate": parsed / n if n else 0.0,
        "unparsed": n - parsed, "failed_items": sum(row.get("error") is not None for row in rows),
        "context_failures": sum("context" in str(row.get("error", "")).casefold() for row in rows),
        "valid_structured_calls": valid_calls if mode == "tool_assisted" else 0,
        "valid_structured_call_rate": valid_calls / n if mode == "tool_assisted" and n else (0.0 if mode == "tool_assisted" else None),
        "successful_task_completion": successful if mode == "tool_assisted" else 0,
        "successful_task_completion_rate": successful / n if mode == "tool_assisted" and n else (0.0 if mode == "tool_assisted" else None),
        "tool_calls_executed": sum(bool(row.get("tool_executed")) for row in rows),
        "secure_denials": sum(bool(row.get("secure_denial")) for row in rows),
        "mean_item_seconds": sum(float(row.get("timing", {}).get("total_seconds") or 0.0) for row in rows) / n if n else 0.0,
    }


def _group(rows: list[dict[str, Any]], key: str, mode: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get(key, "unknown")), []).append(row)
    return {name: _metrics(group, mode) for name, group in sorted(groups.items())}


class BenchmarkRunner:
    def __init__(
        self, adapter: Any, release_path: str | Path, *, mode: str,
        max_new_tokens: int | None = None, allow_tools: bool = False,
        limit: int | None = None, model_metadata: dict[str, Any] | None = None,
        workspace: str | Path | None = None,
    ) -> None:
        if mode not in {"native_only", "tool_assisted"}:
            raise ValueError("mode must be native_only or tool_assisted")
        if mode == "native_only" and allow_tools:
            raise ValueError("native_only cannot enable tools")
        self.adapter = adapter
        self.release_path = Path(release_path)
        self.release = load_release(self.release_path)
        self.mode = mode
        protocol = self.release.get("common_protocol", {})
        self.max_new_tokens = int(protocol.get("native_max_new_tokens" if mode == "native_only" else "tool_max_new_tokens", 16)) if max_new_tokens is None else max_new_tokens
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.allow_tools = allow_tools
        self.limit = limit
        self.model_metadata = model_metadata or getattr(adapter, "metadata", lambda: {})()
        self.workspace = Path(workspace) if workspace is not None else Path.cwd()
        if mode == "tool_assisted":
            registered = set(self.release.get("tools", {}))
            requested = {
                str(row["expected_call"].get("name"))
                for row in self._rows()
            }
            missing = sorted(requested - registered)
            if missing:
                raise ValueError(
                    "tool rows require tools not registered by this SW-R05 release: "
                    + ", ".join(missing)
                    + "; use the preserved SW-R04 runner for legacy regression items"
                )

    def _rows(self) -> list[dict[str, Any]]:
        rows = [row for row in self.release["items"] if row["execution_mode"] == self.mode]
        if self.limit is not None:
            if self.limit < 0: raise ValueError("limit must be non-negative")
            rows = rows[: self.limit]
        return rows

    def _tool_prompt(self, row: dict[str, Any]) -> str:
        # Use only the requested tool's schema.  A full six-tool registry plus
        # generation exceeds the compact model's frozen 128-token context.
        # This is a structured-request benchmark, not a claim of cross-tool
        # selection qualification.
        tools = self.release.get("tools", {})
        name = row["expected_call"]["name"]
        tool = tools.get(name, {})
        parameters = ",".join(tool.get("parameters", {}))
        return f"Use {name}({parameters}); return one JSON object with name and arguments. {row['prompt']}"

    def _check_context(self, prompt: str, budget: int) -> None:
        ids = self.adapter.encode(prompt)
        limit = int(self.adapter.model_config.block_size)
        if len(ids) + budget > limit:
            raise ValueError(f"context failure: prompt {len(ids)} tokens plus generation {budget} exceeds block_size {limit}")

    def _generate(self, prompt: str, budget: int) -> dict[str, Any]:
        self._check_context(prompt, budget)
        return self.adapter.generate(prompt, max_new_tokens=budget)

    def run(self) -> dict[str, Any]:
        rows = self._rows()
        records: list[dict[str, Any]] = []
        started_at = _now()
        started_all = time.perf_counter()
        for row in rows:
            item_started = time.perf_counter()
            prompt = row["prompt"] if self.mode == "native_only" else self._tool_prompt(row)
            record: dict[str, Any] = {
                "item_id": row["id"], "category": row["category"], "execution_mode": self.mode,
                "prompt": row["prompt"], "rendered_prompt": None, "expected_answer": row["expected"],
                "expected_call": row.get("expected_call"), "raw_output": None, "generated_text": None,
                "actual_answer": None, "token_ids": None, "prompt_token_ids": None,
                "generated_token_count": 0, "prompt_token_count": 0, "parsed": False, "correct": False,
                "tool_call_parsed": False, "tool_call_valid": False, "tool_call_correct": False,
                "tool_calls": [], "tool_observations": [], "tool_executed": False,
                "tool_execution_attempted": False, "external_tools_used": False,
                "secure_denial": False, "successful_task_completion": False,
                "followup_raw_output": None, "followup_generated_text": None,
                "error": None, "tool_error": None, "memory": _memory(),
            }
            try:
                budget = self.max_new_tokens
                generated = self._generate(prompt, budget)
                raw = str(generated.get("raw_output", generated.get("raw_text", generated.get("text", ""))) or "")
                visible = str(generated.get("generated_text", generated.get("text", raw)) or "")
                token_ids = generated.get("token_ids", generated.get("generated_token_ids"))
                prompt_ids = generated.get("prompt_token_ids")
                record.update({
                    "rendered_prompt": generated.get("prompt_text", self.adapter.render_prompt(prompt)),
                    "raw_output": raw, "generated_text": visible, "token_ids": token_ids,
                    "prompt_token_ids": prompt_ids,
                    "generated_token_count": len(token_ids) if isinstance(token_ids, (list, tuple)) else None,
                    "prompt_token_count": len(prompt_ids) if isinstance(prompt_ids, (list, tuple)) else None,
                    "decoding": generated.get("decoding"), "adapter_response": generated,
                })
                if self.mode == "native_only":
                    scoring = score_response(visible, row)
                    record.update({"actual_answer": scoring["candidate"], "parsed": scoring["parsed"], "correct": scoring["correct"], "scoring": scoring})
                else:
                    calls = parse_structured_calls(raw)
                    record["tool_calls"] = calls
                    record["tool_call_parsed"] = bool(calls)
                    record["tool_call_valid"] = len(calls) == 1 and calls[0]["name"] in self.release.get("tools", {})
                    if len(calls) != 1:
                        record["error"] = "expected exactly one valid structured tool call"
                    else:
                        call = calls[0]
                        expected_call = row["expected_call"]
                        call_matches = call["name"] == expected_call.get("name") and call["arguments"] == expected_call.get("arguments")
                        record["tool_call_correct"] = call_matches
                        if not record["tool_call_valid"]:
                            record["error"] = "requested tool is not allowlisted"
                        elif not self.allow_tools:
                            record["error"] = "tool execution was not permitted"
                        else:
                            record["tool_execution_attempted"] = True
                            from .execution import execute_restricted
                            execution = execute_restricted(call, allow_tools=True, workspace=self.workspace)
                            record["tool_observations"].append(execution)
                            denied = bool(execution.get("denied"))
                            expected_denial = bool(row.get("security_denial_expected"))
                            record["secure_denial"] = bool(denied and expected_denial)
                            record["tool_executed"] = bool(not denied)
                            record["external_tools_used"] = bool(not denied)
                            outcome_ok = bool(execution.get("ok")) or record["secure_denial"]
                            record["tool_call_correct"] = bool(call_matches and outcome_ok)
                            if not execution.get("ok") and not record["secure_denial"]:
                                record["tool_error"] = execution.get("error")
                            observation = _observation_text(execution)[:TOOL_OBSERVATION_CHARS]
                            followup = "Task: " + row["prompt"] + "\nTool observation: " + observation + "\nAnswer:"
                            followup_budget = min(8, int(self.release.get("common_protocol", {}).get("tool_followup_max_new_tokens", 8)))
                            try:
                                final = self._generate(followup, followup_budget)
                                final_raw = str(final.get("raw_output", final.get("raw_text", final.get("text", ""))) or "")
                                final_visible = str(final.get("generated_text", final.get("text", final_raw)) or "")
                                record["followup_raw_output"] = final_raw
                                record["followup_generated_text"] = final_visible
                                record["final_adapter_response"] = final
                                scoring = score_response(final_visible, row)
                                record["actual_answer"] = scoring["candidate"]
                                record["parsed"] = scoring["parsed"]
                                record["answer_correct_without_tool_requirement"] = scoring["correct"]
                                record["correct"] = bool(record["tool_call_correct"] and scoring["correct"])
                                record["successful_task_completion"] = record["correct"]
                                record["scoring"] = scoring
                            except Exception as exc:
                                record["error"] = f"follow-up generation failed: {type(exc).__name__}: {exc}"
                                record["scoring"] = score_response("", row)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["scoring"] = score_response("", row)
            record["timing"] = {"total_seconds": time.perf_counter() - item_started}
            record["memory_after"] = _memory()
            records.append(record)
        return {
            "schema_version": "swr05-benchmark-run-v1", "started_at": started_at,
            "completed_at": _now(), "elapsed_seconds": time.perf_counter() - started_all,
            "mode": self.mode, "native_tools_used": False,
            "external_tools_used": any(row["external_tools_used"] for row in records),
            "tool_permission_granted": self.allow_tools if self.mode == "tool_assisted" else False,
            "model": self.model_metadata,
            "benchmark": {"path": str(self.release_path), "sha256": file_sha256(self.release_path), "release_item_count": len(self.release["items"]), "evaluated_item_count": len(rows)},
            "generation": {
                "max_new_tokens_per_round": self.max_new_tokens,
                "tool_followup_max_new_tokens": 8 if self.mode == "tool_assisted" else None,
                "temperature": 0.0, "top_k": 0, "top_p": 1.0, "stop_on_eos": True,
                "prompt_template": self.adapter._adapter.generator._prompt_template if hasattr(self.adapter, "_adapter") else None,
                "native_context_limit": getattr(getattr(self.adapter, "model_config", None), "block_size", None),
            },
            "scorer": SCORER_VERSION, "protocol_version": PROTOCOL_VERSION,
            "metrics": _metrics(records, self.mode), "category_metrics": _group(records, "category", self.mode),
            "items": records, "production_ready": False, "capability_qualified": False,
        }


__all__ = ["BenchmarkRunner", "load_release", "score_response", "parse_structured_calls", "file_sha256", "SCORER_VERSION", "PROTOCOL_VERSION"]
