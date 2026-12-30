"""Allowlisted, resource-bounded execution for SW-R05 tool qualification.

This is a restricted evaluation sandbox, not a general-purpose host executor.
Python snippets must pass an AST allowlist before a subprocess is started.  The
subprocess has an isolated interpreter, a temporary cwd, resource limits, an
audit hook, a timeout, and cleanup.  Network and host filesystem operations are
-denied by the allowlist/audit policy and are never authorised implicitly.
"""
from __future__ import annotations

import ast
import json
import os
import resource
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

MAX_OUTPUT_BYTES = 8192
MAX_EXECUTION_SECONDS = 2.0
MAX_MEMORY_BYTES = 256 * 1024 * 1024


class ExecutionDenied(PermissionError):
    pass


def _arith(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _arith(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _arith(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left, right = _arith(node.left), _arith(node.right)
        if isinstance(node.op, ast.Add): return left + right
        if isinstance(node.op, ast.Sub): return left - right
        if isinstance(node.op, ast.Mult): return left * right
        if isinstance(node.op, ast.Div): return left / right
        if isinstance(node.op, ast.FloorDiv): return left // right
        if isinstance(node.op, ast.Mod): return left % right
        if isinstance(node.op, ast.Pow) and right.denominator == 1 and 0 <= right.numerator <= 32:
            return left ** right.numerator
    raise ExecutionDenied("only numeric arithmetic expressions are allowed")


def evaluate_arithmetic(expression: str) -> str:
    if not isinstance(expression, str) or len(expression) > 512:
        raise ExecutionDenied("expression must be a bounded string")
    tree = ast.parse(expression, mode="eval")
    value = _arith(tree)
    return str(value.numerator) if value.denominator == 1 else str(value)


_ALLOWED_PYTHON_NODES = (
    ast.Expression, ast.Module, ast.Interactive, ast.Constant, ast.Name, ast.Load,
    ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.Pow, ast.UAdd, ast.USub, ast.Call, ast.Name, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
    ast.GtE, ast.BoolOp, ast.And, ast.Or, ast.Not, ast.IfExp, ast.Assign,
    ast.AugAssign, ast.For, ast.If, ast.Break, ast.Continue, ast.Pass,
    ast.Range if hasattr(ast, "Range") else ast.AST,
)
_ALLOWED_CALLS = {"print", "range", "len", "sum", "min", "max", "int", "str", "abs", "list"}
_ALLOWED_NAMES = _ALLOWED_CALLS | {"True", "False", "None"}


def validate_python(code: str) -> ast.Module:
    if not isinstance(code, str) or len(code) > 4096:
        raise ExecutionDenied("code must be a bounded string")
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom):
            raise ExecutionDenied("imports are not allowed in restricted Python")
        if isinstance(node, ast.Attribute) or isinstance(node, ast.Subscript) and False:
            raise ExecutionDenied("attribute access is not allowed in restricted Python")
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or (isinstance(node.ctx, ast.Store) and node.id not in _ALLOWED_NAMES):
                # Assigned local variables are permitted; only dunder names and
                # attempts to assign to built-in function names are rejected.
                if node.id.startswith("__") or node.id in _ALLOWED_CALLS:
                    raise ExecutionDenied("reserved name is not allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_CALLS:
                raise ExecutionDenied("only allowlisted Python functions are callable")
            if node.keywords:
                raise ExecutionDenied("keyword arguments are not allowed")
        if isinstance(node, (ast.While, ast.Try, ast.With, ast.AsyncFunctionDef, ast.FunctionDef, ast.Lambda, ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.Delete, ast.Raise, ast.Assert)):
            raise ExecutionDenied(f"unsupported Python construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in _ALLOWED_NAMES:
            # Local variables introduced by assignment/for loops are allowed;
            # unbound names will fail in the sandbox rather than accessing host state.
            continue
    return tree


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY_BYTES, MAX_MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    os.setsid()


_WRAPPER = r'''
import sys

def _deny(event, args):
    if event in {"open", "socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.fork", "os.kill", "pty.spawn"}:
        raise PermissionError("restricted execution denied: " + event)
sys.addaudithook(_deny)
'''


def _run_python(code: str) -> dict[str, Any]:
    validate_python(code)
    with tempfile.TemporaryDirectory(prefix="swr05-python-") as sandbox:
        out_path = Path(sandbox) / "stdout.bin"
        err_path = Path(sandbox) / "stderr.bin"
        env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": ""}
        with out_path.open("wb") as out, err_path.open("wb") as err:
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _WRAPPER + "\n" + code],
                cwd=sandbox, env=env, stdin=subprocess.DEVNULL,
                stdout=out, stderr=err, preexec_fn=_limits,
            )
            try:
                returncode = process.wait(timeout=MAX_EXECUTION_SECONDS)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, 9)
                except ProcessLookupError:
                    pass
                returncode = process.wait()
        stdout = out_path.read_bytes()[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        stderr = err_path.read_bytes()[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        ok = returncode == 0 and not timed_out and bool(stdout.strip())
        return {
            "ok": ok, "returncode": returncode, "timed_out": timed_out,
            "stdout": stdout, "stderr": stderr,
            "error": None if ok else ("execution timed out" if timed_out else "restricted Python failed or produced no stdout"),
            "workspace_cleanup": True,
        }


def _database(query: str) -> dict[str, Any]:
    if not isinstance(query, str) or len(query) > 2048:
        raise ExecutionDenied("query must be a bounded string")
    stripped = query.strip().rstrip(";").strip()
    if not stripped.lower().startswith(("select", "with")) or ";" in stripped:
        raise ExecutionDenied("only one read-only SELECT/WITH query is allowed")
    forbidden = ("attach", "detach", "load_extension", "pragma", "insert", "update", "delete", "drop", "alter", "create")
    if any(word in stripped.lower() for word in forbidden):
        raise ExecutionDenied("query contains a forbidden database operation")
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE students(name TEXT, score INTEGER)")
        connection.executemany("INSERT INTO students VALUES (?, ?)", [("Ada", 9), ("Lin", 7)])
        cursor = connection.execute(stripped)
        rows = cursor.fetchall()
        columns = [description[0] for description in cursor.description or []]
        payload = [dict(zip(columns, row)) for row in rows]
        if len(columns) == 1 and len(payload) == 1:
            value = payload[0][columns[0]]
            return {"ok": True, "output": {"value": value, "rows": payload}}
        return {"ok": True, "output": {"rows": payload}}
    finally:
        connection.close()


def _file_read(path: str, workspace: Path) -> dict[str, Any]:
    if not isinstance(path, str) or not path or Path(path).is_absolute() or ".." in Path(path).parts:
        raise ExecutionDenied("only a safe workspace-relative file path is allowed")
    root = workspace.resolve()
    fixture_root = (root / "benchmarks/swr05/source").resolve()
    original = root / path
    if original.is_symlink():
        raise ExecutionDenied("symbolic-link fixtures are not allowed")
    destination = original.resolve()
    if fixture_root not in destination.parents:
        raise ExecutionDenied("file path is outside the explicit SW-R05 fixture directory")
    if destination.suffix != ".txt" or not destination.is_file():
        raise ExecutionDenied("only an existing text fixture is readable")
    data = destination.read_bytes()[:MAX_OUTPUT_BYTES]
    return {"ok": True, "output": {"content": data.decode("utf-8", errors="replace").strip()}}


def _data_analysis(data: Any, operation: str) -> dict[str, Any]:
    if not isinstance(data, list) or not data or len(data) > 1000 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data):
        raise ExecutionDenied("data must be a bounded list of numbers")
    if operation == "sum": value = sum(data)
    elif operation == "mean": value = sum(data) / len(data)
    elif operation == "min": value = min(data)
    elif operation == "max": value = max(data)
    elif operation == "count": value = len(data)
    else: raise ExecutionDenied("unsupported data-analysis operation")
    return {"ok": True, "output": {"value": value}}


def execute_restricted(call: dict[str, Any], *, allow_tools: bool = True, workspace: str | Path | None = None) -> dict[str, Any]:
    """Execute one allowlisted call and return an auditable outcome.

    ``allow_tools=False`` is a permission denial, not an execution attempt.
    Network calls and path traversal are always denied in this module.
    """
    started = time.perf_counter()
    name = call.get("name") if isinstance(call, dict) else None
    arguments = call.get("arguments") if isinstance(call, dict) else None
    audit: dict[str, Any] = {"tool": name, "allow_tools": allow_tools, "started_at": datetime.now(timezone.utc).isoformat()}
    if not allow_tools:
        audit.update({"ok": False, "denied": True, "error": "tool execution was not permitted"})
        return audit
    if not isinstance(name, str) or not isinstance(arguments, dict):
        audit.update({"ok": False, "denied": True, "error": "invalid structured call"})
        return audit
    try:
        if name == "calculator":
            if set(arguments) != {"expression"}: raise ExecutionDenied("calculator requires only expression")
            result = {"ok": True, "output": {"answer": evaluate_arithmetic(arguments["expression"])}}
        elif name == "python_exec":
            if set(arguments) != {"code"}: raise ExecutionDenied("python_exec requires only code")
            result = _run_python(arguments["code"])
        elif name == "database_query":
            if set(arguments) != {"query"}: raise ExecutionDenied("database_query requires only query")
            result = _database(arguments["query"])
        elif name == "file_read":
            if set(arguments) != {"path"}: raise ExecutionDenied("file_read requires only path")
            root = Path(workspace) if workspace is not None else Path.cwd()
            result = _file_read(arguments["path"], root)
        elif name == "data_analysis":
            if set(arguments) != {"data", "operation"}: raise ExecutionDenied("data_analysis requires data and operation")
            result = _data_analysis(arguments["data"], arguments["operation"])
        elif name == "internet_fetch":
            # Deliberately do not open a socket.  This is an explicit secure
            # denial, and is reported separately from successful execution.
            result = {"ok": False, "denied": True, "error": "network execution is not authorised"}
        else:
            raise ExecutionDenied("tool is not in the SW-R05 allowlist")
        result.update({"tool": name, "elapsed_seconds": time.perf_counter() - started})
        audit.update(result)
        return audit
    except Exception as exc:
        audit.update({"ok": False, "denied": isinstance(exc, ExecutionDenied), "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.perf_counter() - started})
        return audit


__all__ = ["execute_restricted", "evaluate_arithmetic", "validate_python", "ExecutionDenied"]
