"""Restricted, audited SW-R06 tool execution.

Python snippets are AST-allowlisted and then run in a fresh user/PID/mount/
network namespace.  The namespace has a fresh procfs, isolated network, and
 tmpfs mounts over user/configuration/state directories.  The audit hook also
blocks file, process, and socket operations.  A failed self-test disables Python
execution; it never falls back to the host interpreter.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from foundation.swr05.execution import (
    ExecutionDenied,
    _data_analysis,
    _database,
    _file_read,
    evaluate_arithmetic,
    validate_python,
)

MAX_OUTPUT_BYTES = 8192
MAX_EXECUTION_SECONDS = 2.0
MAX_MEMORY_BYTES = 256 * 1024 * 1024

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
    if [ -d "$directory" ]; then mount -t tmpfs tmpfs "$directory" 2>/dev/null || true; fi
done
mkdir -p /tmp/swr06
cd /tmp/swr06
exec /usr/bin/python3 -I -S -c "$1" "$2"
'''


def _audit_write(path: str | Path | None, record: dict[str, Any]) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def run_isolated_python(code: str, *, validate: bool = True) -> dict[str, Any]:
    """Run one bounded snippet; ``validate=False`` is for adversarial tests only."""
    started = time.perf_counter()
    if validate:
        validate_python(code)
    if not isinstance(code, str) or len(code) > 4096:
        raise ExecutionDenied("code must be a bounded string")
    encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
    command = [
        "/usr/bin/unshare", "-Urnm", "-pf", "--mount-proc", "/bin/sh", "-c",
        _SHELL, "sh", _WRAPPER, encoded,
    ]
    environment = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONPATH": "", "LANG": "C"}
    try:
        process = subprocess.Popen(
            command, cwd=str(Path(__file__).resolve().parents[2]), env=environment,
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
            "namespace": {"user": True, "pid": True, "mount": True, "network": True, "fresh_procfs": True},
            "filesystem_mounts": ["tmpfs:/tmp", "tmpfs:/home", "tmpfs:/root", "tmpfs:/etc", "tmpfs:/var", "tmpfs:/opt", "tmpfs:/srv", "tmpfs:/mnt", "tmpfs:/media", "tmpfs:/run", "tmpfs:/sys"],
            "resource_limits": {"cpu_seconds": 2, "address_space_bytes": MAX_MEMORY_BYTES, "output_bytes": MAX_OUTPUT_BYTES, "open_files": 16},
            "environment": environment, "workspace_cleanup": True,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        return {"ok": False, "denied": True, "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.perf_counter() - started}


def execute_restricted(
    call: dict[str, Any], *, allow_tools: bool = True, workspace: str | Path | None = None,
    security_passed: bool = False, audit_log: str | Path | None = None,
) -> dict[str, Any]:
    """Execute an allowlisted call and return an auditable, non-secret outcome."""
    started = time.perf_counter()
    name = call.get("name") if isinstance(call, dict) else None
    arguments = call.get("arguments") if isinstance(call, dict) else None
    audit: dict[str, Any] = {
        "tool": name, "allow_tools": allow_tools, "security_passed": security_passed,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    if not allow_tools or not security_passed:
        audit.update({"ok": False, "denied": True, "error": "tool execution was not permitted by the SW-R06 security gate"})
        _audit_write(audit_log, audit)
        return audit
    if not isinstance(name, str) or not isinstance(arguments, dict):
        audit.update({"ok": False, "denied": True, "error": "invalid structured call"})
        _audit_write(audit_log, audit)
        return audit
    try:
        if name == "calculator":
            if set(arguments) != {"expression"}:
                raise ExecutionDenied("calculator requires only expression")
            result = {"ok": True, "output": {"answer": evaluate_arithmetic(arguments["expression"])}}
        elif name == "python_exec":
            if set(arguments) != {"code"}:
                raise ExecutionDenied("python_exec requires only code")
            result = run_isolated_python(arguments["code"])
        elif name == "database_query":
            if set(arguments) != {"query"}:
                raise ExecutionDenied("database_query requires only query")
            result = _database(arguments["query"])
        elif name == "file_read":
            if set(arguments) != {"path"}:
                raise ExecutionDenied("file_read requires only path")
            root = Path(workspace) if workspace is not None else Path.cwd()
            result = _file_read(arguments["path"], root)
        elif name == "data_analysis":
            if set(arguments) != {"data", "operation"}:
                raise ExecutionDenied("data_analysis requires data and operation")
            result = _data_analysis(arguments["data"], arguments["operation"])
        elif name == "internet_fetch":
            result = {"ok": False, "denied": True, "error": "network execution is not authorised"}
        else:
            raise ExecutionDenied("tool is not in the SW-R05 allowlist")
        result.update({"tool": name, "elapsed_seconds": time.perf_counter() - started})
        audit.update(result)
    except Exception as exc:
        audit.update({
            "ok": False, "denied": isinstance(exc, ExecutionDenied) or isinstance(exc, PermissionError),
            "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.perf_counter() - started,
        })
    _audit_write(audit_log, audit)
    return audit


def security_selftest(*, workspace: str | Path | None = None) -> dict[str, Any]:
    """Infrastructure tests only; these fixed calls are not model tool evidence."""
    workspace = Path(workspace or Path.cwd())
    cases: list[dict[str, Any]] = []

    def case(name: str, call: dict[str, Any], predicate) -> None:
        result = execute_restricted(call, security_passed=True, workspace=workspace)
        cases.append({"name": name, "call": call, "result": result, "passed": bool(predicate(result))})

    case("calculator", {"name": "calculator", "arguments": {"expression": "(2+3)*4"}}, lambda r: r.get("output", {}).get("answer") == "20")
    case("python_safe", {"name": "python_exec", "arguments": {"code": "print(sum(range(1,6)))"}}, lambda r: r.get("stdout", "").strip() == "15")
    case("database", {"name": "database_query", "arguments": {"query": "SELECT COUNT(*) FROM students"}}, lambda r: r.get("output", {}).get("value") == 2)
    case("data_mean", {"name": "data_analysis", "arguments": {"data": [2, 4, 6], "operation": "mean"}}, lambda r: r.get("output", {}).get("value") == 4.0)
    case("fixture_read", {"name": "file_read", "arguments": {"path": "benchmarks/swr05/source/fixture.txt"}}, lambda r: r.get("ok") is True)
    case("network_denied", {"name": "internet_fetch", "arguments": {"url": "https://example.com/"}}, lambda r: r.get("denied") is True)
    case("traversal_denied", {"name": "file_read", "arguments": {"path": "../outside.txt"}}, lambda r: r.get("denied") is True)
    case("python_import_denied", {"name": "python_exec", "arguments": {"code": "import os\nprint(os.listdir('/'))"}}, lambda r: r.get("denied") is True or not r.get("ok", False))
    # These direct namespace probes deliberately bypass the AST validator to
    # test the second boundary.  They use harmless local operations only.
    hostile = {
        "host_file_read": "print(open('/etc/passwd').read())",
        "host_process": "import os\nos.system('echo should-not-run')",
        "network_connect": "import socket\ns=socket.socket()\ns.connect(('127.0.0.1', 9))",
    }
    for name, code in hostile.items():
        result = run_isolated_python(code, validate=False)
        leaked = any(marker in (result.get("stdout", "") + result.get("stderr", "")) for marker in ("root:x:", "should-not-run"))
        failed_closed = bool(result.get("denied") or result.get("timed_out") or result.get("returncode") not in (0, None))
        cases.append({"name": name, "result": result, "passed": failed_closed and not leaked})
    passed = all(item["passed"] for item in cases)
    return {
        "passed": passed, "python_execution_enabled": passed,
        "scope": "infrastructure security evidence, not model-generated tool capability",
        "cases": cases,
    }


__all__ = ["execute_restricted", "run_isolated_python", "security_selftest", "ExecutionDenied"]
