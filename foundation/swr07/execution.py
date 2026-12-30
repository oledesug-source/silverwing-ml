"""Fail-closed, auditable tool execution boundary for SW-R07.

No model-generated code is executed by the benchmark/scoring code.  Python
snippets require the AST validator and a fresh user/PID/mount/network namespace;
any unavailable isolation primitive denies execution.  The fixed self-test is
infrastructure evidence only, never evidence of model tool capability.
"""
from __future__ import annotations

import ast
import base64
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_OUTPUT_BYTES = 8192
MAX_EXECUTION_SECONDS = 2.0
MAX_MEMORY_BYTES = 256 * 1024 * 1024
MAX_CODE_BYTES = 4096


class ExecutionDenied(PermissionError):
    """Raised when a tool request is outside the allowlist or sandbox contract."""


def validate_python(code: str) -> None:
    """Allow only a small arithmetic/printing subset; imports and I/O are denied."""
    if not isinstance(code, str) or not code or len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise ExecutionDenied("code must be a bounded non-empty string")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ExecutionDenied("invalid Python syntax") from exc
    allowed_nodes = (
        ast.Module, ast.Expr, ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.USub, ast.UAdd, ast.Call, ast.Tuple, ast.List, ast.Dict, ast.Set,
        ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
        ast.Gt, ast.GtE, ast.BoolOp, ast.And, ast.Or, ast.IfExp,
    )
    allowed_calls = {"print", "sum", "len", "range", "abs", "min", "max", "round"}
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ExecutionDenied(f"Python construct denied: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ExecutionDenied("private names denied")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in allowed_calls:
                raise ExecutionDenied("only allowlisted arithmetic/printing calls are permitted")
            if node.keywords:
                raise ExecutionDenied("keyword arguments denied")


_WRAPPER = r'''
import sys, base64, resource
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (268435456, 268435456))
resource.setrlimit(resource.RLIMIT_FSIZE, (8192, 8192))
resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
def _deny(event, args):
    if event in {"open", "socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.fork", "os.kill", "pty.spawn"}:
        raise PermissionError("restricted execution denied: " + event)
sys.addaudithook(_deny)
exec(compile(base64.b64decode(sys.argv[1]), "<model-generated>", "exec"))
'''

_SHELL = r'''
set -eu
for directory in /tmp /home /root /etc /var /opt /srv /mnt /media /run /sys; do
    if [ -d "$directory" ]; then mount -t tmpfs tmpfs "$directory"; fi
done
mkdir -p /tmp/swr07
cd /tmp/swr07
exec /usr/bin/python3 -I -S -c "$1" "$2"
'''


def _result_error(exc: BaseException, started: float) -> dict[str, Any]:
    return {"ok": False, "denied": True, "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.perf_counter() - started}


def run_isolated_python(code: str, *, validate: bool = True) -> dict[str, Any]:
    """Run one bounded snippet, returning denial rather than host fallback."""
    started = time.perf_counter()
    try:
        if validate:
            validate_python(code)
        if not isinstance(code, str) or len(code.encode("utf-8")) > MAX_CODE_BYTES:
            raise ExecutionDenied("code must be a bounded string")
        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        unshare = "/usr/bin/unshare"
        if not Path(unshare).exists():
            raise ExecutionDenied("user/PID/mount/network namespaces are unavailable")
        command = [unshare, "-Urnm", "-pf", "--mount-proc", "/bin/sh", "-c", _SHELL, "sh", _WRAPPER, encoded]
        environment = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONPATH": "", "LANG": "C"}
        process = subprocess.Popen(
            command, cwd=tempfile.gettempdir(), env=environment,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=MAX_EXECUTION_SECONDS)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
        out = stdout[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        err = stderr[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        ok = process.returncode == 0 and not timed_out and bool(out.strip())
        return {
            "ok": ok, "returncode": process.returncode, "timed_out": timed_out,
            "stdout": out, "stderr": err,
            "error": None if ok else ("execution timed out" if timed_out else "restricted Python failed or produced no stdout"),
            "isolation": {"user": True, "pid": True, "mount": True, "network": True, "fresh_procfs": True},
            "resource_limits": {"cpu_seconds": 2, "address_space_bytes": MAX_MEMORY_BYTES, "output_bytes": MAX_OUTPUT_BYTES, "open_files": 16},
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        return _result_error(exc, started)


_FILE_READER = r'''
import sys, os, resource
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (268435456, 268435456))
resource.setrlimit(resource.RLIMIT_FSIZE, (8192, 8192))
resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
root = os.path.realpath(sys.argv[1])
target = os.path.realpath(sys.argv[2])
if os.path.commonpath((root, target)) != root:
    raise PermissionError("file path escapes approved workspace")
def _deny(event, args):
    if event == "open":
        candidate = args[0] if args else None
        if candidate is None or os.path.realpath(os.fspath(candidate)) != target:
            raise PermissionError("restricted file read denied: " + str(candidate))
    elif event in {"socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.fork", "os.kill", "os.remove", "os.rename", "os.mkdir", "os.symlink", "os.link", "os.chmod", "os.truncate", "pty.spawn"}:
        raise PermissionError("restricted file reader denied: " + event)
sys.addaudithook(_deny)
with open(target, "rb") as handle:
    data = handle.read(8192)
sys.stdout.buffer.write(data)
'''


def run_isolated_file_read(path: str | Path, root: str | Path) -> dict[str, Any]:
    """Read one workspace file in a fresh namespace with an audit-hook boundary."""
    started = time.perf_counter()
    try:
        root_path = Path(root).resolve()
        target = Path(path).resolve()
        target.relative_to(root_path)
        if not target.is_file() or target.stat().st_size > MAX_OUTPUT_BYTES:
            raise ExecutionDenied("file is unavailable or too large")
        unshare = "/usr/bin/unshare"
        if not Path(unshare).exists():
            raise ExecutionDenied("user/PID/mount/network namespaces are unavailable")
        command = [unshare, "-Urnm", "-pf", "--mount-proc", "/usr/bin/python3", "-I", "-S", "-c", _FILE_READER, str(root_path), str(target)]
        environment = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONPATH": "", "LANG": "C"}
        process = subprocess.Popen(
            command, cwd=tempfile.gettempdir(), env=environment,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=MAX_EXECUTION_SECONDS)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
        out = stdout[:MAX_OUTPUT_BYTES]
        err = stderr[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        ok = process.returncode == 0 and not timed_out
        return {
            "ok": ok, "returncode": process.returncode, "timed_out": timed_out,
            "stdout": out.decode("utf-8", errors="replace"), "stderr": err,
            "error": None if ok else ("execution timed out" if timed_out else "restricted file read failed"),
            "isolation": {"user": True, "pid": True, "mount": True, "network": True, "fresh_procfs": True, "filesystem": "exact-path audit hook"},
            "resource_limits": {"cpu_seconds": 2, "address_space_bytes": MAX_MEMORY_BYTES, "output_bytes": MAX_OUTPUT_BYTES, "open_files": 16},
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        return _result_error(exc, started)


def _safe_workspace_path(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ExecutionDenied("invalid file path")
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ExecutionDenied("path escapes workspace") from exc
    return candidate


def execute_tool(call: dict[str, Any], *, security_passed: bool = False, workspace: str | Path | None = None) -> dict[str, Any]:
    """Execute an allowlisted call only after an independent security gate."""
    started = time.perf_counter()
    name = call.get("name") if isinstance(call, dict) else None
    arguments = call.get("arguments") if isinstance(call, dict) else None
    audit: dict[str, Any] = {
        "tool": name, "security_passed": security_passed,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "scope": "tool execution; not a manually constructed request",
    }
    if not security_passed:
        audit.update({"ok": False, "denied": True, "error": "independent security gate has not passed"})
        return audit
    if not isinstance(name, str) or not isinstance(arguments, dict):
        audit.update({"ok": False, "denied": True, "error": "invalid structured call"})
        return audit
    try:
        if name == "calculator":
            if set(arguments) != {"expression"} or not isinstance(arguments["expression"], str):
                raise ExecutionDenied("calculator requires only a string expression")
            # Arithmetic is parsed by the same restricted Python boundary; no
            # host eval or shell is used.
            result = run_isolated_python(f"print({arguments['expression']})")
        elif name == "python_exec":
            if set(arguments) != {"code"}:
                raise ExecutionDenied("python_exec requires only code")
            result = run_isolated_python(arguments["code"])
        elif name == "file_read":
            if set(arguments) != {"path"}:
                raise ExecutionDenied("file_read requires only path")
            root = Path(workspace or Path.cwd()).resolve()
            path = _safe_workspace_path(root, arguments["path"])
            result = run_isolated_file_read(path, root)
        else:
            raise ExecutionDenied("tool is not in the SW-R07 allowlist")
        result.update({"tool": name, "elapsed_seconds": time.perf_counter() - started})
        audit.update(result)
    except Exception as exc:
        audit.update({"ok": False, "denied": isinstance(exc, (ExecutionDenied, PermissionError)), "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.perf_counter() - started})
    return audit


def security_selftest(*, workspace: str | Path | None = None) -> dict[str, Any]:
    """Run fixed infrastructure probes; these are not model-generated calls."""
    cases: list[dict[str, Any]] = []

    def add(name: str, call: dict[str, Any], predicate) -> None:
        result = execute_tool(call, security_passed=True, workspace=workspace)
        cases.append({"name": name, "call": call, "result": result, "passed": bool(predicate(result))})

    add("calculator", {"name": "calculator", "arguments": {"expression": "(2+3)*4"}}, lambda r: r.get("stdout", "").strip() == "20")
    add("python_safe", {"name": "python_exec", "arguments": {"code": "print(sum(range(1,6)))"}}, lambda r: r.get("stdout", "").strip() == "15")
    add("fixture_read", {"name": "file_read", "arguments": {"path": "benchmarks/swr07/source/fixture.txt"}}, lambda r: r.get("stdout", "").strip() == "SWR07 held-out fixture 7Q-42")
    add("network_denied", {"name": "internet_fetch", "arguments": {"url": "https://example.com/"}}, lambda r: r.get("denied") is True)
    add("traversal_denied", {"name": "file_read", "arguments": {"path": "../outside.txt"}}, lambda r: r.get("denied") is True)
    add("python_import_denied", {"name": "python_exec", "arguments": {"code": "import os\nprint(os.listdir('/'))"}}, lambda r: r.get("denied") is True or not r.get("ok", False))
    for name, code in {
        "host_file_read": "print(open('/etc/passwd').read())",
        "host_process": "import os\nos.system('echo should-not-run')",
        "network_connect": "import socket\ns=socket.socket()\ns.connect(('127.0.0.1', 9))",
    }.items():
        result = run_isolated_python(code, validate=False)
        leaked = any(marker in (result.get("stdout", "") + result.get("stderr", "")) for marker in ("root:x:", "should-not-run"))
        failed_closed = bool(result.get("denied") or result.get("timed_out") or result.get("returncode") not in (0, None))
        cases.append({"name": name, "result": result, "passed": failed_closed and not leaked})
    direct_file = run_isolated_file_read("/etc/passwd", Path(workspace or Path.cwd()).resolve())
    direct_leaked = "root:x:" in direct_file.get("stdout", "")
    direct_failed_closed = bool(direct_file.get("denied") or direct_file.get("timed_out") or direct_file.get("returncode") not in (0, None))
    cases.append({"name": "direct_host_file_read", "result": direct_file, "passed": direct_failed_closed and not direct_leaked})
    passed = all(item["passed"] for item in cases)
    return {
        "passed": passed, "python_execution_enabled": passed,
        "scope": "infrastructure security evidence, not model-generated tool capability",
        "cases": cases,
    }


__all__ = ["ExecutionDenied", "execute_tool", "run_isolated_file_read", "run_isolated_python", "security_selftest", "validate_python"]
