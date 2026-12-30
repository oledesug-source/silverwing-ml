"""Reproducible native and tool-augmented SW-R02 benchmark execution."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

from .math_engine import answers_equivalent
from .tools import ToolRegistry


@dataclass(frozen=True)
class Swr02Item:
    item_id: str
    prompt: str
    reference: str
    category: str = "general"
    task_type: str = "exact_match"
    tool_call: dict[str, Any] | None = None
    response_path: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any], index: int) -> "Swr02Item":
        item = cls(
            item_id=str(value.get("id", value.get("item_id", index))),
            prompt=str(value.get("prompt", "")),
            reference=str(value.get("reference", value.get("answer", ""))),
            category=str(value.get("category", "general")),
            task_type=str(value.get("task_type", "exact_match")),
            tool_call=value.get("tool_call"),
            response_path=value.get("response_path"),
        )
        if not item.prompt or item.task_type not in {"numeric", "exact_match", "classification", "json", "boolean"}:
            raise ValueError(f"invalid benchmark item at index {index}")
        if item.tool_call is not None and not isinstance(item.tool_call, dict):
            raise ValueError(f"tool_call must be an object for {item.item_id}")
        return item


def load_swr02_items(path: str | Path) -> list[Swr02Item]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        values = raw if isinstance(raw, list) else raw.get("items", [])
    else:
        values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [Swr02Item.from_dict(value, index) for index, value in enumerate(values)]
    ids = [item.item_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("benchmark item IDs must be unique")
    return items


def _json_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False)
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict[str, Any]:
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "git_commit": _git_commit(),
    }


def _number_from_text(text: str) -> Fraction | float | None:
    if not isinstance(text, str):
        return None
    value = text.strip().replace("−", "-").replace(",", "").replace("$", "")
    # Use the final numeric token, which is the conventional final-answer
    # position and avoids crediting a number merely echoed from the prompt.
    pattern = re.compile(r"(?<![\w.])[-+]?\d+(?:\s*/\s*\d+)?(?:\.\d+)?(?:[eE][-+]?\d+)?%?")
    matches = list(pattern.finditer(value))
    if not matches:
        return None
    token = matches[-1].group(0).replace(" ", "")
    percent = token.endswith("%")
    token = token.rstrip("%")
    try:
        if "/" in token:
            numerator, denominator = token.split("/", 1)
            result: Fraction | float = Fraction(int(numerator), int(denominator))
        elif "." in token or "e" in token.lower():
            # Decimal engine output is a floating-point measurement.  Keep it
            # as float so the scorer can apply its explicit numerical tolerance
            # instead of treating 0.4999999999999999 as an exact rational.
            result = float(Decimal(token))
        else:
            result = Fraction(int(token))
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None
    # Percentages retain the repository's existing convention: 25% parses as
    # the numeric value 25, not as a probability of 0.25.
    return result


def _normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text).lower())).strip()


def score_response(response: Any, reference: Any, task_type: str) -> dict[str, Any]:
    """Return parsing and correctness separately for one benchmark response."""
    if task_type == "numeric":
        predicted = _number_from_text(response if isinstance(response, str) else str(response))
        expected = _number_from_text(reference if isinstance(reference, str) else str(reference))
        parsed = predicted is not None and expected is not None
        correct = False
        if parsed:
            if isinstance(predicted, Fraction) and isinstance(expected, Fraction):
                correct = predicted == expected
            else:
                correct = math.isclose(float(predicted), float(expected), rel_tol=1e-9, abs_tol=1e-9)
        return {"parsed": parsed, "correct": correct, "predicted_value": str(predicted) if predicted is not None else None, "reference_value": str(expected) if expected is not None else None}
    if task_type == "json":
        try:
            predicted = response if isinstance(response, (dict, list)) else json.loads(response)
            expected = reference if isinstance(reference, (dict, list)) else json.loads(str(reference))
            return {"parsed": True, "correct": predicted == expected, "predicted_value": predicted, "reference_value": expected}
        except (json.JSONDecodeError, TypeError) as exc:
            return {"parsed": False, "correct": False, "error": str(exc)}
    if task_type == "boolean":
        predicted = _normalize_text(response)
        expected = _normalize_text(reference)
        yes = {"yes", "true", "1"}
        no = {"no", "false", "0"}
        parsed = predicted in yes | no and expected in yes | no
        return {"parsed": parsed, "correct": parsed and (predicted in yes) == (expected in yes), "predicted_value": predicted, "reference_value": expected}
    if not str(response).strip():
        return {"parsed": False, "correct": False, "error": "empty response"}
    predicted_text = _normalize_text(response)
    expected_text = _normalize_text(reference)
    predicted_number = _number_from_text(str(response))
    expected_number = _number_from_text(str(reference))
    numeric_equal = predicted_number is not None and expected_number is not None and predicted_number == expected_number
    mathematical_equal = answers_equivalent(str(reference), str(response))
    return {"parsed": True, "correct": mathematical_equal or predicted_text == expected_text or numeric_equal, "predicted_value": predicted_text, "reference_value": expected_text}


def _extract_path(value: Any, path: str | None) -> Any:
    if not path:
        if isinstance(value, dict) and "answer" in value:
            return value["answer"]
        return value
    current = value
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise KeyError(f"response path not found: {path}")
    return current


def _default_response_path(tool: str, output: Any) -> str | None:
    if not isinstance(output, dict):
        return None
    candidates = {
        "math": "answer",
        "scientific": "value",
        "quantum": "probabilities",
        "statistics": "mean",
        "code": "stdout",
        "database": "rows",
        "file": "content",
        "internet": "status",
        "hardware": "accelerator",
    }
    path = candidates.get(tool)
    return path if path in output else None


class NativeCheckpointAdapter:
    """Safe native checkpoint loading and greedy generation with raw IDs."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_config_path: str | Path = "configs/model.yaml",
        tokenizer_dir: str | Path = "experiments/tokenizer",
        device: str = "cpu",
        *,
        require_provenance: bool = True,
        expected_dataset_hash: str | None = None,
        expected_checkpoint_sha256: str | None = None,
        role: str = "new_swr02",
    ) -> None:
        from foundation.inference import Generator
        from foundation.model import ModelConfig, build_model
        from foundation.tokenizer import TokenizerV2
        from foundation.training import checkpoint_sha256, load_checkpoint

        self.checkpoint_path = Path(checkpoint_path)
        self.model_config_path = Path(model_config_path)
        self.tokenizer_dir = Path(tokenizer_dir)
        self.role = role
        self.model_cfg = ModelConfig.from_yaml(self.model_config_path)
        self.tokenizer = TokenizerV2.load(self.tokenizer_dir)
        self.device = device
        self.checkpoint_sha256 = expected_checkpoint_sha256 or checkpoint_sha256(self.checkpoint_path)
        self.expected_checkpoint_sha256 = expected_checkpoint_sha256
        self.model = build_model(self.model_cfg).to(device)
        self.checkpoint = load_checkpoint(
            self.checkpoint_path,
            self.model,
            None,
            device,
            expected_model_config_digest=self.model_cfg.digest(),
            expected_tokenizer_hash=self.tokenizer.digest(),
            expected_dataset_hash=expected_dataset_hash,
            expected_checkpoint_sha256=self.checkpoint_sha256,
            require_provenance=require_provenance,
        )
        self.generator = Generator(
            self.model,
            self.tokenizer,
            device=device,
            max_new_tokens=16,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            stop_on_eos=True,
        )
        self.model_id = f"silverwing:{self.checkpoint_path.name}:{role}"

    def metadata(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "expected_checkpoint_sha256": self.expected_checkpoint_sha256,
            "model_config_path": str(self.model_config_path),
            "model_config_digest": self.model_cfg.digest(),
            "tokenizer_dir": str(self.tokenizer_dir),
            "tokenizer_hash": self.tokenizer.digest(),
            "dataset_hash": self.checkpoint.get("dataset_hash"),
            "run_id": self.checkpoint.get("run_id"),
            "step": self.checkpoint.get("step"),
            "num_parameters": self.model.num_parameters(),
            "weight_provenance": "newly_initialized_not_recovered_historical_weights" if self.role == "new_swr02" else "unverified_checkpoint_provenance",
            "historical_weights_recovered": False if self.role == "new_swr02" else None,
        }

    def generate(self, prompt: str, max_new_tokens: int = 16) -> dict[str, Any]:
        prompt_ids = self.tokenizer.encode(prompt)
        started = time.perf_counter()
        result = self.generator.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0, top_k=0, top_p=1.0)
        token_ids = list(result.token_ids)
        # GenerationResult.text is the visible completion with special tokens
        # removed.  Keep a separate raw decode so evidence does not silently
        # erase markers or whitespace present in the token stream.
        raw_text = self.tokenizer.decode(token_ids)
        return {
            "raw_output": raw_text,
            "raw_text": raw_text,
            "generated_text": result.text,
            "text": result.text,
            "token_ids": token_ids,
            "generated_token_ids": token_ids,
            "prompt_text": prompt,
            "prompt_token_ids": prompt_ids,
            "elapsed_seconds": time.perf_counter() - started,
            "decoding": {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "max_new_tokens": max_new_tokens},
        }


class Swr02BenchmarkRunner:
    """Execute native and fixture-directed tool benchmarks with raw evidence."""

    def __init__(self, adapter: NativeCheckpointAdapter | None = None, tools: ToolRegistry | None = None) -> None:
        self.adapter = adapter
        self.tools = tools or ToolRegistry()

    def run(
        self,
        benchmark_path: str | Path,
        *,
        mode: str = "native",
        limit: int | None = None,
        max_new_tokens: int = 16,
        include_native_diagnostic: bool = True,
        benchmark_name: str | None = None,
        contamination_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if mode not in {"native", "tool_augmented"}:
            raise ValueError("mode must be native or tool_augmented")
        path = Path(benchmark_path)
        items = load_swr02_items(path)
        if limit is not None:
            items = items[:limit]
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        records: list[dict[str, Any]] = []
        for item in items:
            record: dict[str, Any] = {
                "item_id": item.item_id,
                "prompt": item.prompt,
                "reference": item.reference,
                "category": item.category,
                "task_type": item.task_type,
                "mode": mode,
                "native": None,
                "tool_execution": None,
                "response": None,
                "parsing": None,
                "correctness": None,
                "timing": {},
                "error": None,
            }
            item_started = time.perf_counter()
            try:
                if mode == "native":
                    if self.adapter is None:
                        raise ValueError("native mode requires a checkpoint adapter")
                    native = self.adapter.generate(item.prompt, max_new_tokens=max_new_tokens)
                    native_response = native.get("generated_text", native["raw_output"])
                    native["parsing"] = score_response(native_response, item.reference, item.task_type)
                    native["correctness"] = native["parsing"]["correct"]
                    record["native"] = native
                    record["response"] = native_response
                    record["parsing"] = native["parsing"]
                    record["correctness"] = native["correctness"]
                else:
                    if item.tool_call is None:
                        raise ValueError("tool-augmented item has no explicit tool_call fixture")
                    call = item.tool_call
                    execution = self.tools.execute(call["tool"], call["operation"], call.get("arguments", {}))
                    record["tool_call"] = call
                    record["tool_execution"] = execution.to_dict()
                    if not execution.ok:
                        raise RuntimeError(execution.error or "tool execution failed")
                    payload = json.loads(execution.raw_output)
                    output = payload["output"]
                    response_path = item.response_path or _default_response_path(call["tool"], output)
                    response = _extract_path(output, response_path)
                    record["response"] = response
                    record["parsing"] = score_response(response, item.reference, item.task_type)
                    record["correctness"] = record["parsing"]["correct"]
                    record["response_path"] = response_path
                    if include_native_diagnostic and self.adapter is not None:
                        # This is a diagnostic model attempt, not the planner for
                        # the fixture-directed tool call and not neural credit for
                        # the tool result.
                        native = self.adapter.generate(item.prompt, max_new_tokens=max_new_tokens)
                        native["role"] = "diagnostic_only_not_tool_planner"
                        native["parsing"] = score_response(native.get("generated_text", native["raw_output"]), item.reference, item.task_type)
                        record["native"] = native
                record["timing"] = {
                    "total_seconds": time.perf_counter() - item_started,
                    "native_seconds": record["native"]["elapsed_seconds"] if record["native"] else None,
                    "tool_seconds": record["tool_execution"]["elapsed_seconds"] if record["tool_execution"] else None,
                }
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["timing"] = {"total_seconds": time.perf_counter() - item_started}
                if record["parsing"] is None:
                    record["parsing"] = {"parsed": False, "correct": False, "error": record["error"]}
                record["correctness"] = False
            if self.adapter is not None:
                record["checkpoint_sha256"] = self.adapter.checkpoint_sha256
            records.append(record)
        configuration = {
            "benchmark_path": str(path),
            "benchmark_sha256": _json_hash(path),
            "benchmark_name": benchmark_name or path.stem,
            "mode": mode,
            "limit": limit,
            "max_new_tokens": max_new_tokens,
            "include_native_diagnostic": include_native_diagnostic,
            "checkpoint": self.adapter.metadata() if self.adapter else None,
            "tool_versions": {name: getattr(engine, "version", "") for name, engine in self.tools._engines.items()},
            "environment": environment(),
        }
        if contamination_report is not None:
            configuration["contamination"] = {
                "ok": contamination_report.get("ok"),
                "report_sha256": hashlib.sha256(json.dumps(contamination_report, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest(),
                "flagged_count": {name: audit.get("flagged_count") for name, audit in contamination_report.get("audits", {}).items()},
            }
        configuration_digest = hashlib.sha256(json.dumps(configuration, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
        result = {
            "schema_version": "swr02-benchmark-v1",
            "started_at": started_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - started,
            "configuration": configuration,
            "configuration_digest": configuration_digest,
            "metrics": self._metrics(records),
            "category_metrics": self._category_metrics(records),
            "items": records,
        }
        return result

    @staticmethod
    def _metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(records)
        parsed = sum(bool((record.get("parsing") or {}).get("parsed")) for record in records)
        correct = sum(bool((record.get("parsing") or {}).get("correct")) for record in records)
        native = [record["native"] for record in records if record.get("native")]
        native_correct = sum(bool((item.get("parsing") or {}).get("correct")) for item in native)
        return {
            "n": n,
            "parsed": parsed,
            "correct": correct,
            "accuracy": correct / n if n else 0.0,
            "parse_rate": parsed / n if n else 0.0,
            "unparsed": n - parsed,
            "native_diagnostic_n": len(native),
            "native_diagnostic_correct": native_correct,
            "native_diagnostic_accuracy": native_correct / len(native) if native else None,
            "mean_item_seconds": sum(record["timing"].get("total_seconds", 0) for record in records) / n if n else 0.0,
            "failed_items": sum(record.get("error") is not None for record in records),
        }

    @staticmethod
    def _category_metrics(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        categories: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            categories.setdefault(record["category"], []).append(record)
        return {category: Swr02BenchmarkRunner._metrics(rows) for category, rows in sorted(categories.items())}

    def save(self, result: dict[str, Any], path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return path


__all__ = [
    "NativeCheckpointAdapter",
    "Swr02BenchmarkRunner",
    "Swr02Item",
    "environment",
    "load_swr02_items",
    "score_response",
]
