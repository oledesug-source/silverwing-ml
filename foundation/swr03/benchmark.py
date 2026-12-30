"""Native-only SW-R03 benchmark execution and exact, independent scoring."""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from .abstractions import ModelAdapter

SCORER_VERSION = "swr03-exact-native-scorer-v2"
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\s*/\s*\d+)?(?:\.\d+)?(?:[eE][-+]?\d+)?%?")
_TASK_TYPES = {"numeric", "exact_match", "json", "boolean", "classification"}


def _number(text: Any) -> Fraction | None:
    """Parse the final numeric token exactly, without binary-float tolerance."""
    if not isinstance(text, str):
        return None
    matches = list(_NUMBER.finditer(text.strip().replace("−", "-").replace(",", "")))
    if not matches:
        return None
    token = matches[-1].group(0).replace(" ", "")
    percent = token.endswith("%")
    token = token.rstrip("%")
    try:
        if "/" in token:
            left, right = token.split("/", 1)
            value = Fraction(int(left), int(right))
        elif "." in token or "e" in token.lower():
            value = Fraction(token)
        else:
            value = Fraction(int(token))
    except (ValueError, ZeroDivisionError):
        return None
    # Percentages are probabilities in this SW-R03 scorer: 25% == 1/4.
    return value / 100 if percent else value


def _exact_text(value: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value)).strip())


def score_native_response(response: Any, reference: Any, task_type: str, labels: Any = None) -> dict[str, Any]:
    """Score without SymPy, tools, fuzzy matching, or neural assistance.

    Numeric answers use exact rational equality and the final numeric token.
    Exact-match answers use Unicode NFKC and whitespace normalization only;
    case and punctuation remain significant. JSON answers must decode to
    exactly equal JSON values.
    """
    if task_type not in _TASK_TYPES:
        raise ValueError(f"unsupported task type: {task_type}")
    if task_type == "numeric":
        predicted = _number(response if isinstance(response, str) else str(response))
        expected = _number(reference if isinstance(reference, str) else str(reference))
        parsed = predicted is not None and expected is not None
        return {
            "parsed": parsed,
            "correct": bool(parsed and predicted == expected),
            "predicted_value": str(predicted) if predicted is not None else None,
            "reference_value": str(expected) if expected is not None else None,
            "scoring": "exact_rational_final_number_percent_as_fraction",
        }
    if task_type == "json":
        try:
            predicted = response if isinstance(response, (dict, list)) else json.loads(str(response))
            expected = reference if isinstance(reference, (dict, list)) else json.loads(str(reference))
            return {
                "parsed": True,
                "correct": predicted == expected,
                "predicted_value": predicted,
                "reference_value": expected,
                "scoring": "exact_json",
            }
        except (json.JSONDecodeError, TypeError) as exc:
            return {"parsed": False, "correct": False, "error": str(exc), "scoring": "exact_json"}
    if task_type in {"boolean", "classification"}:
        predicted = _exact_text(response).casefold()
        expected = _exact_text(reference).casefold()
        if task_type == "boolean":
            # Boolean answers have a fixed inventory; an optional labels
            # field must not make arbitrary text parseable.
            allowed = {"yes", "true", "1", "no", "false", "0"}
            parsed = predicted in allowed and expected in allowed
            scoring = "normalized_boolean_recognized_values"
        else:
            # Classification is only parseable when the benchmark supplies
            # its label inventory.  Without one, arbitrary nonempty text must
            # not be counted as a successful classification parse.
            if not isinstance(labels, (list, tuple, set)) or not labels:
                parsed = False
                scoring = "normalized_classification_label_inventory_required"
            else:
                if any(not isinstance(label, str) or not label for label in labels):
                    raise ValueError("labels must contain non-empty strings")
                allowed = {_exact_text(label).casefold() for label in labels}
                parsed = predicted in allowed and expected in allowed
                scoring = "normalized_classification_with_label_inventory"
        return {
            "parsed": parsed,
            "correct": bool(parsed and predicted == expected),
            "predicted_value": predicted,
            "reference_value": expected,
            "scoring": scoring,
        }
    predicted_text = _exact_text(response)
    expected_text = _exact_text(reference)
    parsed = bool(predicted_text)
    return {
        "parsed": parsed,
        "correct": bool(parsed and predicted_text == expected_text),
        "predicted_value": predicted_text,
        "reference_value": expected_text,
        "scoring": "exact_text_nfkc_whitespace",
    }


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_items(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, (list, dict)):
            raise ValueError(f"benchmark JSON must be a list or object: {path}")
        rows = raw if isinstance(raw, list) else raw.get("items", [])
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"benchmark must contain items: {path}")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"benchmark rows must be objects: {path}")
    ids = [str(row.get("id", row.get("item_id", ""))) for row in rows]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"benchmark IDs must be present and unique: {path}")
    for row in rows:
        if not isinstance(row.get("prompt"), str) or not row["prompt"] or "reference" not in row:
            raise ValueError(f"benchmark row missing prompt/reference: {path}")
        if row.get("task_type", "exact_match") not in _TASK_TYPES:
            raise ValueError(f"unsupported task type in {path}")
        if "labels" in row and (
            not isinstance(row["labels"], (list, tuple)) or not row["labels"]
            or any(not isinstance(label, str) or not label for label in row["labels"])
        ):
            raise ValueError(f"labels must be a non-empty string list in {path}")
    return rows


class NativeBenchmarkRunner:
    """Run held-out items with no tool registry and retain complete raw evidence."""

    def __init__(self, adapter: ModelAdapter) -> None:
        self.adapter = adapter

    def run(
        self,
        benchmark_path: str | Path,
        *,
        max_new_tokens: int = 12,
        limit: int | None = None,
    ) -> dict[str, Any]:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        path = Path(benchmark_path)
        rows = load_items(path)
        if limit is not None:
            rows = rows[:limit]
        records: list[dict[str, Any]] = []
        started_at = datetime.now(timezone.utc).isoformat()
        started_all = time.perf_counter()
        for row in rows:
            item_started = time.perf_counter()
            record: dict[str, Any] = {
                "item_id": str(row.get("id", row.get("item_id"))),
                "category": row.get("category", "general"),
                "track": row.get("track", "general"),
                "prompt": row["prompt"],
                "reference": row["reference"],
                "task_type": row.get("task_type", "exact_match"),
                "labels": row.get("labels"),
                "verification": row.get("verification"),
                "mode": "native_no_tools",
                "response": None,
                "native": None,
                "raw_output": None,
                "token_ids": None,
                "prompt_token_ids": None,
                "parsing": None,
                "correctness": False,
                "timing": {},
                "error": None,
                "checkpoint_sha256": getattr(self.adapter, "checkpoint_sha256", None),
                "model_id": getattr(self.adapter, "model_id", None),
            }
            try:
                generated = self.adapter.generate(row["prompt"], max_new_tokens=max_new_tokens)
                response = generated.get("generated_text")
                if response is None:
                    response = generated.get("raw_output", "")
                parsing = score_native_response(
                    response, row["reference"], record["task_type"], labels=row.get("labels")
                )
                record.update({
                    "response": response,
                    "native": generated,
                    "raw_output": generated.get("raw_output"),
                    "raw_text": generated.get("raw_text"),
                    "generated_text": generated.get("generated_text"),
                    "token_ids": generated.get("token_ids"),
                    "generated_token_ids": generated.get("generated_token_ids"),
                    "prompt_text": generated.get("prompt_text", row["prompt"]),
                    "prompt_token_ids": generated.get("prompt_token_ids"),
                    "decoding": generated.get("decoding"),
                    "parsing": parsing,
                    "correctness": parsing["correct"],
                    "native_elapsed_seconds": generated.get("elapsed_seconds"),
                })
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["parsing"] = {"parsed": False, "correct": False, "error": record["error"]}
            record["timing"] = {"total_seconds": time.perf_counter() - item_started}
            records.append(record)
        return {
            "schema_version": "swr03-native-benchmark-v1",
            "started_at": started_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - started_all,
            "configuration": {
                "benchmark_path": str(path),
                "benchmark_sha256": _file_hash(path),
                "max_new_tokens": max_new_tokens,
                "limit": limit,
                "mode": "native_no_tools",
                "external_tools_used": False,
                "scorer": SCORER_VERSION,
                "checkpoint": self.adapter.metadata() if hasattr(self.adapter, "metadata") else None,
            },
            "metrics": self._metrics(records),
            "category_metrics": self._group_metrics(records, "category"),
            "track_metrics": self._group_metrics(records, "track"),
            "items": records,
        }

    @staticmethod
    def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        parsed = sum(bool((row.get("parsing") or {}).get("parsed")) for row in rows)
        correct = sum(bool(row.get("correctness")) for row in rows)
        return {
            "n": n,
            "parsed": parsed,
            "correct": correct,
            "unparsed": n - parsed,
            "accuracy": correct / n if n else 0.0,
            "parse_rate": parsed / n if n else 0.0,
            "failed_items": sum(row.get("error") is not None for row in rows),
            "mean_item_seconds": sum(row["timing"].get("total_seconds", 0.0) for row in rows) / n if n else 0.0,
        }

    @classmethod
    def _group_metrics(cls, rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(str(row.get(key, "general")), []).append(row)
        return {name: cls._metrics(group) for name, group in sorted(groups.items())}

    def save(self, result: dict[str, Any], path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return path


# A descriptive alias for callers that prefer the SW-R02 runner naming style.
Swr03BenchmarkRunner = NativeBenchmarkRunner


__all__ = ["NativeBenchmarkRunner", "Swr03BenchmarkRunner", "score_native_response", "load_items", "SCORER_VERSION"]
