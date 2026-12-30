"""Deterministic SW-R04 benchmark execution and raw evidence.

The module deliberately has no model-specific imports.  An adapter supplies
raw generation evidence; this module supplies the common task split, exact
scoring, optional permissioned tools, and metrics.  Native-only execution never
constructs or calls a tool engine.
"""

from __future__ import annotations

import hashlib
import json
import re
import resource
import time
import unicodedata
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

SCORER_VERSION = "swr04-exact-held-out-scorer-v2"
PROTOCOL_VERSION = "swr04-protocol-v3"
TOOL_OBSERVATION_PROMPT_CHARS = 32
TOOL_FOLLOWUP_MAX_NEW_TOKENS = 16
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\s*/\s*\d+)?(?:\.\d+)?(?:[eE][-+]?\d+)?")
_ANSWER_MARKER = re.compile(r"(?:^|\n)\s*(?:final\s+answer|answer)\s*:\s*", re.I)
_SPECIAL = re.compile(r"<\|[^|]*\|>")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _memory() -> dict[str, int]:
    """Return process RSS/high-water telemetry without inventing GPU memory."""
    rss = 0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    peak_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {"rss_bytes": rss, "peak_rss_bytes": peak_kib * 1024}


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).replace("−", "-").replace("–", "-")
    text = re.sub(r"\s+", " ", text).strip()
    # A trailing sentence period is not part of a short answer label.
    return text.rstrip(".").strip()


def _number(value: Any) -> Fraction | None:
    if value is None:
        return None
    text = _normalize(value).replace(",", "")
    matches = list(_NUMBER.finditer(text))
    if not matches:
        return None
    token = matches[-1].group(0).replace(" ", "")
    try:
        if "/" in token:
            left, right = token.split("/", 1)
            return Fraction(int(left), int(right))
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def _task_type(item: dict[str, Any]) -> str:
    explicit = item.get("task_type")
    if explicit:
        return str(explicit)
    category = item.get("category")
    item_id = str(item.get("id", ""))
    if category in {"mathematics"} or item_id in {"programming-001", "tool-use-001", "tool-use-002", "tool-use-003"}:
        return "numeric"
    if category == "reasoning" and str(item.get("expected", "")).casefold() in {"yes", "no"}:
        return "boolean"
    if item_id == "lang-001":
        return "phrase"
    if item_id == "programming-002":
        return "code"
    if category in {"general_language", "science", "reasoning"}:
        return "classification"
    return "exact_text"


def _accepted(item: dict[str, Any]) -> list[str]:
    values = item.get("accept", [])
    if not isinstance(values, list):
        values = [values]
    return [str(item.get("expected", ""))] + [str(value) for value in values]


def _final_candidate(response: Any) -> str:
    """Extract a short answer, preferring an explicit ANSWER marker.

    Without a marker the complete visible response is retained as the candidate;
    the scorer then decides whether it is a valid numeric/label/text answer.  Raw
    output is never discarded: this function is only for scoring.
    """
    text = _SPECIAL.sub("", str(response or "")).strip()
    if not text:
        return ""
    matches = list(_ANSWER_MARKER.finditer(text))
    if matches:
        return text[matches[-1].end():].strip().splitlines()[0].strip()
    # Keep the whole response for exact/phrase scorers.  Numeric scorers use
    # the final numeric token, and boolean/classification scorers use labels.
    return text


def score_response(response: Any, item: dict[str, Any]) -> dict[str, Any]:
    """Score one visible response without a judge model or external tools."""
    kind = _task_type(item)
    candidate = _final_candidate(response)
    accepted = _accepted(item)
    result: dict[str, Any] = {
        "task_type": kind,
        "candidate": candidate,
        "expected": str(item.get("expected", "")),
        "parsed": False,
        "correct": False,
        "scorer": SCORER_VERSION,
    }
    if kind == "numeric":
        predicted = _number(candidate)
        references = [_number(value) for value in accepted]
        result["predicted_value"] = str(predicted) if predicted is not None else None
        result["reference_values"] = [str(value) for value in references if value is not None]
        result["parsed"] = predicted is not None
        result["correct"] = bool(predicted is not None and any(predicted == ref for ref in references if ref is not None))
        return result
    if kind == "boolean":
        normalized = _normalize(candidate).casefold()
        # Accept a leading yes/no followed by an explanation, but not an
        # arbitrary sentence containing both words.
        match = re.match(r"^(yes|no)\b", normalized)
        predicted = match.group(1) if match else normalized
        result["predicted_value"] = predicted
        result["parsed"] = predicted in {"yes", "no"}
        result["correct"] = bool(result["parsed"] and predicted == _normalize(item["expected"]).casefold())
        return result
    if kind in {"classification", "phrase", "exact_text", "code"}:
        normalized = _normalize(candidate)
        folded = normalized.casefold()
        accepted_normalized = [_normalize(value).casefold() for value in accepted]
        if kind == "code":
            # Whitespace is insignificant in the small Python expressions used
            # by this release; all other characters remain significant.
            folded = re.sub(r"\s+", "", folded)
            accepted_normalized = [re.sub(r"\s+", "", value) for value in accepted_normalized]
        result["predicted_value"] = normalized
        if kind == "classification":
            # A nonempty gibberish string is not a parsed classification.
            result["parsed"] = folded in accepted_normalized
            result["correct"] = result["parsed"]
        else:
            result["parsed"] = bool(normalized)
            if kind == "phrase":
                result["correct"] = any(
                    _normalize(value).casefold() in folded for value in accepted
                    if len(_normalize(value)) >= 4
                )
            else:
                result["correct"] = folded in accepted_normalized
        return result
    raise ValueError(f"unsupported SW-R04 task type: {kind}")


def load_release(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != "swr04-held-out-v1":
        raise ValueError("SW-R04 release must use schema_version swr04-held-out-v1")
    if raw.get("protocol_revision") != PROTOCOL_VERSION:
        raise ValueError(f"SW-R04 release must use protocol_revision {PROTOCOL_VERSION}")
    items = raw.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("SW-R04 release has no items")
    ids: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("SW-R04 items must be objects")
        item_id = str(item.get("id", ""))
        if not item_id or item_id in ids:
            raise ValueError("SW-R04 item IDs must be present and unique")
        ids.append(item_id)
        if not isinstance(item.get("prompt"), str) or not item["prompt"].strip():
            raise ValueError(f"missing prompt for {item_id}")
        if not isinstance(item.get("expected"), str) or not item["expected"].strip():
            raise ValueError(f"missing expected answer for {item_id}")
        if item.get("execution_mode") not in {"native_only", "tool_assisted"}:
            raise ValueError(f"invalid execution_mode for {item_id}")
        if item.get("execution_mode") == "tool_assisted" and not isinstance(item.get("expected_call"), dict):
            raise ValueError(f"tool item {item_id} needs expected_call")
    return raw


def _json_objects(text: str) -> Iterable[dict[str, Any]]:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value


def parse_tool_call(text: str) -> dict[str, Any] | None:
    """Parse only the small JSON/XML tool-call forms used by the release."""
    clean = _SPECIAL.sub("", str(text or ""))
    for value in _json_objects(clean):
        name = value.get("name")
        arguments = value.get("arguments")
        if isinstance(name, str) and isinstance(arguments, dict):
            return {"name": name, "arguments": arguments, "format": "xml" if "<tool_call>" in clean else "json"}
        function = value.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str) and isinstance(function.get("arguments"), (dict, str)):
            arguments = function["arguments"]
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(arguments, dict):
                return {"name": function["name"], "arguments": arguments, "format": "openai_json"}
    # Vendor XML form: <tool_call>{"name": ..., "arguments": ...}</tool_call>
    for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", clean, re.S):
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(value.get("name"), str) and isinstance(value.get("arguments"), dict):
            return {"name": value["name"], "arguments": value["arguments"], "format": "xml"}
    # Olala channel form, retained as a parser rather than an executor.
    for match in re.finditer(r"<call\b[^>]*>.*?<name>(.*?)</name>.*?<arguments>(.*?)</arguments>.*?</call>", clean, re.S):
        try:
            arguments = json.loads(match.group(2))
        except json.JSONDecodeError:
            continue
        if isinstance(arguments, dict):
            return {"name": match.group(1).strip(), "arguments": arguments, "format": "olala_xml"}
    return None


def _tool_result_text(result: dict[str, Any]) -> str:
    output = result.get("output")
    if isinstance(output, dict):
        for key in ("answer", "stdout", "result", "value"):
            if key in output:
                return str(output[key])
    return str(result.get("raw_output", output or ""))


def execute_tool(call: dict[str, Any]) -> dict[str, Any]:
    """Execute only the two explicitly whitelisted SW-R04 tools."""
    name = call["name"]
    arguments = call["arguments"]
    started = time.perf_counter()
    try:
        if name == "swr04_arithmetic":
            if set(arguments) != {"expression"} or not isinstance(arguments["expression"], str):
                raise ValueError("arithmetic requires only an expression string")
            from silverwing_platform.math_engine import MathEngine
            result = MathEngine().evaluate(arguments["expression"])
            payload = {"ok": True, "tool": name, "output": {"answer": result.answer, "method": result.method}}
        elif name == "swr04_python":
            if set(arguments) != {"code"} or not isinstance(arguments["code"], str):
                raise ValueError("python requires only a code string")
            from silverwing_platform.code_execution import CodeExecutionEngine
            output = CodeExecutionEngine().execute(arguments["code"], timeout_seconds=2.0, memory_mb=256)
            if output.get("ok") and not str(output.get("stdout", "")).strip():
                output = dict(output)
                output["ok"] = False
                output["error"] = "program produced no stdout result"
            payload = {"ok": bool(output.get("ok")), "tool": name, "output": output}
        else:
            raise ValueError(f"tool is not in the SW-R04 allowlist: {name}")
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return {"call": call, "ok": bool(payload["ok"]), "raw_output": raw, "output": payload["output"], "elapsed_seconds": time.perf_counter() - started, "error": None if payload["ok"] else "tool returned an unsuccessful result"}
    except Exception as exc:  # errors are evidence, never a fabricated result
        payload = {"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"}
        return {"call": call, "ok": False, "raw_output": json.dumps(payload, sort_keys=True), "output": None, "elapsed_seconds": time.perf_counter() - started, "error": payload["error"]}


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    parsed = sum(bool(row.get("parsed")) for row in rows)
    correct = sum(bool(row.get("correct")) for row in rows)
    generated = [int(row.get("generated_token_count") or 0) for row in rows]
    prompts = [int(row.get("prompt_token_count") or 0) for row in rows]
    generated_measurements = sum(row.get("generated_token_count") is not None for row in rows)
    prompt_measurements = sum(row.get("prompt_token_count") is not None for row in rows)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "parsed": parsed,
        "parse_rate": parsed / n if n else 0.0,
        "unparsed": n - parsed,
        "failed_items": sum(row.get("error") is not None for row in rows),
        "mean_item_seconds": sum(float(row.get("timing", {}).get("total_seconds") or 0.0) for row in rows) / n if n else 0.0,
        "total_generated_tokens": sum(generated) if n and generated_measurements == n else None,
        "generated_tokens_known_sum": sum(generated),
        "total_prompt_tokens": sum(prompts) if n and prompt_measurements == n else None,
        "generated_token_measurements": generated_measurements,
        "mean_generated_tokens": sum(generated) / generated_measurements if generated_measurements else None,
        "prompt_token_measurements": prompt_measurements,
        "mean_prompt_tokens": sum(prompts) / prompt_measurements if prompt_measurements else None,
        "tool_calls_parsed": sum(bool(row.get("tool_call_parsed")) for row in rows),
        "tool_calls_executed": sum(bool(row.get("tool_executed")) for row in rows),
        "tool_call_accuracy": (sum(bool(row.get("tool_call_correct")) for row in rows) / n) if n and any(row.get("execution_mode") == "tool_assisted" for row in rows) else None,
    }


def _group(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get(key, "unknown")), []).append(row)
    return {name: _metrics(group) for name, group in sorted(groups.items())}


class BenchmarkRunner:
    """Run one model in exactly one explicitly labelled execution track."""

    def __init__(
        self,
        adapter: Any,
        release_path: str | Path,
        *,
        mode: str,
        max_new_tokens: int = 48,
        allow_tools: bool = False,
        limit: int | None = None,
        model_metadata: dict[str, Any] | None = None,
    ) -> None:
        if mode not in {"native_only", "tool_assisted"}:
            raise ValueError("mode must be native_only or tool_assisted")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if mode == "native_only" and allow_tools:
            raise ValueError("native_only cannot enable tools")
        self.adapter = adapter
        self.release_path = Path(release_path)
        self.release = load_release(self.release_path)
        self.mode = mode
        self.max_new_tokens = max_new_tokens
        self.allow_tools = allow_tools
        self.limit = limit
        self.model_metadata = model_metadata or getattr(adapter, "metadata", lambda: {})()

    def _rows(self) -> list[dict[str, Any]]:
        if self.mode == "native_only":
            rows = list(self.release["items"])
        else:
            rows = [row for row in self.release["items"] if row["execution_mode"] == "tool_assisted"]
        if self.limit is not None:
            if self.limit < 0:
                raise ValueError("limit must be non-negative")
            rows = rows[: self.limit]
        return rows

    def _messages(self, row: dict[str, Any], mode: str) -> list[dict[str, str]]:
        if mode == "native_only":
            # Keep the compact checkpoints' 128-token context usable.  The
            # empty system message is intentional; native-only tool prohibition
            # is enforced by the runner and by not passing tool schemas.
            system = ""
            prompt = row.get("native_prompt", row["prompt"]) if row["execution_mode"] == "tool_assisted" else row["prompt"]
            prompt += "\nANSWER:"
        else:
            system = ""
            prompt = row["prompt"]
            if "ANSWER" not in prompt.upper():
                prompt += "\nThen ANSWER: <answer>"
        return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

    @staticmethod
    def _native_prompt(messages: list[dict[str, str]]) -> str:
        # Use the same message text for native and chat-template adapters;
        # role labels are added by each native tokenizer/chat template instead.
        return "\n".join(message["content"] for message in messages)

    def _generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        budget = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if self.mode == "native_only":
            return self.adapter.generate(self._native_prompt(messages), max_new_tokens=budget)
        # The adapter receives the messages and schemas.  Native adapters ignore
        # messages/tools and use the textual prompt; they never execute tools.
        return self.adapter.generate(
            self._native_prompt(messages), max_new_tokens=budget,
            messages=messages, tools=tools,
        )

    def run(self) -> dict[str, Any]:
        rows = self._rows()
        records: list[dict[str, Any]] = []
        started_at = _now()
        started_all = time.perf_counter()
        for row in rows:
            item_started = time.perf_counter()
            messages = self._messages(row, self.mode)
            tools = list(self.release.get("tools", {}).values()) if self.mode == "tool_assisted" else None
            record: dict[str, Any] = {
                "item_id": row["id"], "category": row["category"],
                "execution_mode": self.mode, "source_execution_mode": row["execution_mode"],
                "prompt": row.get("native_prompt", row["prompt"]) if self.mode == "native_only" else row["prompt"],
                "messages": messages, "expected_answer": row["expected"],
                "expected_call": row.get("expected_call"), "raw_output": None,
                "generated_text": None, "actual_answer": None, "token_ids": None,
                "prompt_token_ids": None, "generated_token_count": 0,
                "prompt_token_count": 0, "parsed": False, "correct": False,
                "tool_call_parsed": False, "tool_call_correct": False,
                "tool_executed": False, "tool_calls": [], "tool_observations": [],
                "followup_messages": None, "final_adapter_response": None,
                "followup_observation": None, "followup_observation_truncated": False,
                "final_raw_output": None, "final_generated_text": None,
                "final_token_ids": None, "final_prompt_token_ids": None,
                "final_generated_token_count": None, "final_prompt_token_count": None,
                "final_token_ids_available": False,
                "answer_correct_without_tool_requirement": None,
                "native_tools_used": False,
                "external_tools_used": False, "error": None, "memory": _memory(),
            }
            try:
                generated = self._generate(messages, tools)
                raw = str(generated.get("raw_output", generated.get("raw_text", generated.get("text", ""))) or "")
                visible = str(generated.get("generated_text", generated.get("text", raw)) or "")
                token_ids = generated.get("token_ids", generated.get("generated_token_ids"))
                prompt_token_ids = generated.get("prompt_token_ids")
                record.update({
                    "raw_output": raw, "generated_text": visible,
                    "rendered_prompt": generated.get("prompt_text", self._native_prompt(messages)),
                    "token_ids": token_ids,
                    "prompt_token_ids": prompt_token_ids,
                    "generated_token_count": len(token_ids) if isinstance(token_ids, (list, tuple)) else None,
                    "prompt_token_count": len(prompt_token_ids) if isinstance(prompt_token_ids, (list, tuple)) else None,
                    "token_ids_available": isinstance(token_ids, (list, tuple)),
                    "decoding": generated.get("decoding"),
                    "adapter_response": generated,
                })
                if self.mode == "native_only":
                    scoring = score_response(visible, row)
                    record.update({"actual_answer": scoring["candidate"], "parsed": scoring["parsed"], "correct": scoring["correct"], "scoring": scoring})
                else:
                    call = parse_tool_call(raw)
                    record["tool_call_parsed"] = call is not None
                    if call is None:
                        record["error"] = "no valid tool call parsed"
                        record["actual_answer"] = ""
                        record["scoring"] = score_response("", row)
                    else:
                        record["tool_calls"].append(call)
                        expected_name = row["expected_call"]["name"]
                        allowed = {str(tool.get("name")) for tool in self.release.get("tools", {}).values()}
                        if call["name"] not in allowed:
                            record["error"] = "requested tool is not allowlisted"
                        elif not self.allow_tools:
                            record["error"] = "tool execution was not permitted by --allow-tools"
                        else:
                            execution = execute_tool(call)
                            record["tool_observations"].append(execution)
                            record["tool_executed"] = True
                            record["external_tools_used"] = True
                            observation = _tool_result_text(execution)
                            expected_value = _number(row["expected"])
                            observed_value = _number(observation)
                            record["tool_call_correct"] = bool(call["name"] == expected_name and execution["ok"] and observed_value is not None and expected_value is not None and observed_value == expected_value)
                            # A second, bounded generation retains the task and
                            # observation, but not the verbose original call.
                            # The original call and raw output remain above.
                            task = row.get("native_prompt", row["prompt"])
                            # Keep even adversarial tool output from exceeding a
                            # compact context.  Full output stays in the evidence.
                            observation_for_prompt = observation[:TOOL_OBSERVATION_PROMPT_CHARS]
                            truncated = len(observation) > TOOL_OBSERVATION_PROMPT_CHARS
                            if truncated:
                                observation_for_prompt += " ...[truncated]"
                            record["followup_observation"] = observation_for_prompt
                            record["followup_observation_truncated"] = truncated
                            followup = [
                                {"role": "system", "content": ""},
                                {"role": "user", "content": "Task: " + task + "\nTool observation: " + observation_for_prompt + "\nThen ANSWER: <answer>"},
                            ]
                            record["followup_messages"] = followup
                            final = self._generate(followup, None, max_new_tokens=min(self.max_new_tokens, TOOL_FOLLOWUP_MAX_NEW_TOKENS))
                            record["final_adapter_response"] = final
                            final_raw = str(final.get("raw_output", final.get("raw_text", final.get("text", ""))) or "")
                            final_visible = str(final.get("generated_text", final.get("text", final_raw)) or "")
                            record["final_raw_output"] = final_raw
                            record["final_generated_text"] = final_visible
                            final_token_ids = final.get("token_ids", final.get("generated_token_ids"))
                            final_prompt_token_ids = final.get("prompt_token_ids")
                            record["final_token_ids"] = final_token_ids
                            record["final_prompt_token_ids"] = final_prompt_token_ids
                            record["final_generated_token_count"] = len(final_token_ids) if isinstance(final_token_ids, (list, tuple)) else None
                            record["final_prompt_token_count"] = len(final_prompt_token_ids) if isinstance(final_prompt_token_ids, (list, tuple)) else None
                            record["final_token_ids_available"] = isinstance(final_token_ids, (list, tuple))
                            if record["generated_token_count"] is not None and record["final_generated_token_count"] is not None:
                                record["generated_token_count"] += record["final_generated_token_count"]
                            else:
                                record["generated_token_count"] = None
                            if record["prompt_token_count"] is not None and record["final_prompt_token_count"] is not None:
                                record["prompt_token_count"] += record["final_prompt_token_count"]
                            else:
                                record["prompt_token_count"] = None
                            scoring = score_response(final_visible, row)
                            record.update({"actual_answer": scoring["candidate"], "parsed": scoring["parsed"], "correct": bool(record["tool_call_correct"] and scoring["correct"]), "answer_correct_without_tool_requirement": scoring["correct"], "scoring": scoring})
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["scoring"] = score_response("", row)
            record["timing"] = {"total_seconds": time.perf_counter() - item_started}
            record["memory_after"] = _memory()
            records.append(record)
        result = {
            "schema_version": "swr04-benchmark-run-v1",
            "started_at": started_at, "completed_at": _now(),
            "elapsed_seconds": time.perf_counter() - started_all,
            "mode": self.mode,
            "native_tools_used": False,
            "external_tools_used": any(row["external_tools_used"] for row in records),
            "tool_permission_granted": self.allow_tools if self.mode == "tool_assisted" else False,
            "model": self.model_metadata,
            "benchmark": {
                "path": str(self.release_path), "sha256": file_sha256(self.release_path),
                "schema_version": self.release["schema_version"],
                "release_item_count": len(self.release["items"]),
                "evaluated_item_count": len(rows),
                "source": "newly authored SW-R04 held-out items; SW-R03 heldout.jsonl preserved separately",
            },
            "generation": {
                "max_new_tokens_per_round": self.max_new_tokens,
                "max_new_tokens_tool_followup": min(self.max_new_tokens, TOOL_FOLLOWUP_MAX_NEW_TOKENS) if self.mode == "tool_assisted" else None,
                "tool_observation_prompt_char_cap": TOOL_OBSERVATION_PROMPT_CHARS if self.mode == "tool_assisted" else None,
                "max_rounds": 2 if self.mode == "tool_assisted" else 1,
                "temperature": 0.0, "seed": 0,
                "native_context_limit": self.release.get("common_protocol", {}).get("generation", {}).get("native_context_limit", 128),
            },
            "scorer": SCORER_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "metrics": _metrics(records),
            "category_metrics": _group(records, "category"),
            "items": records,
            "production_ready": False,
            "capability_qualified": False,
        }
        return result


__all__ = ["BenchmarkRunner", "load_release", "score_response", "parse_tool_call", "execute_tool", "file_sha256", "SCORER_VERSION", "PROTOCOL_VERSION"]
