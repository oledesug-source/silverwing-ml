"""A typed dispatcher for real SW-R02 computational engines."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .code_execution import CodeExecutionEngine
from .database import DatabaseEngine
from .files import FileEngine
from .hardware import HardwareEngine
from .internet import InternetEngine
from .math_engine import MathEngine
from .quantum import QuantumEngine
from .scientific import ScientificEngine
from .statistics import StatisticsEngine


@dataclass
class ToolExecution:
    tool: str
    operation: str
    ok: bool
    output: Any = None
    raw_output: str = ""
    elapsed_seconds: float = 0.0
    engine_version: str = ""
    error: str | None = None
    request: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "operation": self.operation,
            "ok": self.ok,
            "output": self.output,
            "raw_output": self.raw_output,
            "elapsed_seconds": self.elapsed_seconds,
            "engine_version": self.engine_version,
            "error": self.error,
            "request": self.request,
        }


class ToolRegistry:
    """Dispatch only explicitly registered tools; no dynamic imports or shell."""

    def __init__(self, file_root: str | Path | None = None, database_path: str | Path | None = None) -> None:
        self.math = MathEngine()
        self.scientific = ScientificEngine()
        self.quantum = QuantumEngine()
        self.statistics = StatisticsEngine()
        self.code = CodeExecutionEngine()
        self.database = DatabaseEngine(database_path)
        self.files = FileEngine(file_root)
        self.internet = InternetEngine()
        self.hardware = HardwareEngine()
        self._engines = {
            "math": self.math,
            "scientific": self.scientific,
            "quantum": self.quantum,
            "statistics": self.statistics,
            "code": self.code,
            "database": self.database,
            "file": self.files,
            "internet": self.internet,
            "hardware": self.hardware,
        }

    @property
    def names(self) -> list[str]:
        return sorted(self._engines)

    def _run_math(self, operation: str, arguments: dict[str, Any]):
        if operation == "solve":
            result = self.math.solve(arguments["question"], arguments.get("topic"))
            return result.to_dict()
        if operation == "evaluate":
            return self.math.evaluate(arguments["expression"]).to_dict()
        if operation == "validate":
            return self.math.validate_answer(arguments["question"], arguments["expected"], arguments.get("topic")).to_dict()
        raise ValueError(f"unsupported math operation: {operation}")

    def execute(self, tool: str, operation: str, arguments: dict[str, Any] | None = None) -> ToolExecution:
        arguments = dict(arguments or {})
        request = {"tool": tool, "operation": operation, "arguments": arguments}
        started = time.perf_counter()
        if tool not in self._engines:
            return ToolExecution(tool, operation, False, raw_output=json.dumps({"ok": False, "error": "unknown tool"}), error="unknown tool", request=request)
        engine = self._engines[tool]
        try:
            if tool == "math":
                output = self._run_math(operation, arguments)
            elif tool == "code":
                if operation != "execute":
                    raise ValueError(f"unsupported code operation: {operation}")
                output = engine.execute(**arguments)
            else:
                output = engine.execute(operation, **arguments)
            child_failed = tool == "code" and isinstance(output, dict) and output.get("ok") is False
            payload = {
                "ok": not child_failed,
                "tool": tool,
                "operation": operation,
                "output": output,
                **({"error": "isolated program exited unsuccessfully"} if child_failed else {}),
            }
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
            return ToolExecution(
                tool,
                operation,
                not child_failed,
                output,
                raw,
                time.perf_counter() - started,
                getattr(engine, "version", ""),
                "isolated program exited unsuccessfully" if child_failed else None,
                request,
            )
        except Exception as exc:  # Errors are evidence, not fake successful calls.
            message = f"{type(exc).__name__}: {exc}"
            payload = {"ok": False, "tool": tool, "operation": operation, "error": message}
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            return ToolExecution(tool, operation, False, None, raw, time.perf_counter() - started, getattr(engine, "version", ""), message, request)


__all__ = ["ToolExecution", "ToolRegistry"]
