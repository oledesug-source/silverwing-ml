"""Deterministic, non-learning scoring helpers for SW-R07.

These functions score supplied text; they never generate a response, execute a
model-supplied program, or call a tool.  Qualification requires a separate raw
generation record and an independent verifier.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_JSON_OBJECT = re.compile(r"\{[^{}]*\}", re.DOTALL)


def normalize_text(value: Any) -> str:
    return " ".join(str(value).strip().lower().split())


def extract_boxed(text: str) -> str | None:
    matches = _BOXED.findall(text)
    return matches[-1].strip() if matches else None


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Parse a bounded JSON object without evaluating any model content."""
    if not isinstance(text, str) or len(text) > 16384:
        return None
    candidates = [text.strip()]
    candidates.extend(match.group(0) for match in _JSON_OBJECT.finditer(text))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_model_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse only explicit <tool_call> objects emitted by the model.

    No fallback synthetic call is created.  malformed, multiple, or missing
    calls are left for the evaluator to count as invalid rather than executed.
    """
    if not isinstance(text, str) or len(text) > 65536:
        return []
    calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"<tool_call>", text):
        start = match.end()
        while start < len(text) and text[start].isspace():
            start += 1
        try:
            value, end = decoder.raw_decode(text, start)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
            continue
        if not isinstance(value["name"], str) or not isinstance(value["arguments"], dict):
            continue
        remainder = text[end:].lstrip()
        if not remainder.startswith("</tool_call>"):
            continue
        calls.append({"name": value["name"], "arguments": value["arguments"]})
    return calls


def numeric_equal(actual: Any, expected: Any, *, tolerance: Decimal = Decimal("0")) -> bool:
    try:
        left = Decimal(str(actual).strip())
        right = Decimal(str(expected).strip())
    except (InvalidOperation, ValueError):
        return False
    return abs(left - right) <= tolerance


def score_response(response: str, item: dict[str, Any]) -> dict[str, Any]:
    """Score one item using its declared deterministic scoring rule.

    Supported rules are ``exact``, ``boxed``, ``numeric`` and ``json``.  Other
    rules fail closed and must be implemented by the independent evaluator.
    """
    response = str(response)
    rule = item.get("score", "exact")
    expected = item.get("answer")
    actual: Any = response.strip()
    if rule == "boxed":
        boxed = extract_boxed(response)
        if boxed is None:
            return {"correct": False, "rule": rule, "reason": "missing_boxed_answer"}
        actual = boxed
    elif rule == "json":
        parsed = parse_json_object(response)
        if parsed is None:
            return {"correct": False, "rule": rule, "reason": "invalid_json"}
        actual = parsed
    if rule == "numeric":
        correct = numeric_equal(actual, expected, tolerance=Decimal(str(item.get("tolerance", 0))))
    elif rule == "json":
        correct = actual == expected
    else:
        correct = normalize_text(actual) == normalize_text(expected)
    return {"correct": bool(correct), "rule": rule, "actual": actual, "expected": expected}


def validate_benchmark(manifest: dict[str, Any], items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate frozen item structure and uniqueness without claiming independence."""
    rows = list(items)
    ids = [str(row["id"]) for row in rows]
    prompts = [normalize_text(row["prompt"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate benchmark item id")
    if len(prompts) != len(set(prompts)):
        raise ValueError("duplicate normalized benchmark prompt")
    domains = set(manifest.get("domains", []))
    for row in rows:
        for field in ("id", "prompt", "domain", "split"):
            if field not in row:
                raise ValueError(f"item {row.get('id', '<unknown>')} missing {field}")
        if row.get("allow_tools"):
            for field in ("expected", "tools"):
                if field not in row:
                    raise ValueError(f"tool item {row.get('id', '<unknown>')} missing {field}")
        elif "answer" not in row:
            raise ValueError(f"native item {row.get('id', '<unknown>')} missing answer")
        if row["domain"] not in domains:
            raise ValueError(f"undeclared domain: {row['domain']}")
        if row["split"] not in {"held_out", "frozen"}:
            raise ValueError("qualification items must be frozen/held_out")
        if row.get("training_allowed") is not False:
            raise ValueError("qualification item must set training_allowed=false")
    return rows


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


__all__ = [
    "extract_boxed", "normalize_text", "numeric_equal", "parse_json_object", "parse_model_tool_calls",
    "read_jsonl", "score_response", "validate_benchmark",
]
