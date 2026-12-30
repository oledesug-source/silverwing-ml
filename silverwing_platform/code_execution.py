"""Isolated Python subprocess execution with explicit resource controls.

The default launcher uses Linux user/network/mount/PID namespaces when
available.  It does not claim filesystem chroot isolation: callers must treat
the workspace as untrusted and must not place credentials in the environment.
"""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


class CodeExecutionEngine:
    name = "code"
    version = "python-namespace-v1"

    def __init__(self, python: str | None = None) -> None:
        self.python = python or sys.executable
        self.unshare = shutil.which("unshare")

    @staticmethod
    def _limits(memory_mb: int, timeout_seconds: float) -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (max(1, int(timeout_seconds) + 1), max(1, int(timeout_seconds) + 1)))
        memory_bytes = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

    def execute(self, code: str, timeout_seconds: float = 2.0, memory_mb: int = 256):
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be non-empty text")
        if len(code) > 100_000 or not 0.1 <= timeout_seconds <= 10 or not 64 <= memory_mb <= 1024:
            raise ValueError("code size or resource limit is outside the allowed range")
        if not self.unshare:
            raise RuntimeError("unshare is required for isolated code execution")
        with tempfile.TemporaryDirectory(prefix="silverwing-code-") as directory:
            root = Path(directory)
            script = root / "program.py"
            script.write_text(code, encoding="utf-8")
            command = [
                self.unshare,
                "--user",
                "--map-root-user",
                "--net",
                "--mount",
                "--pid",
                "--fork",
                "--mount-proc",
                self.python,
                "-I",
                "-S",
                str(script),
            ]
            environment = {"PATH": "/usr/bin:/bin", "HOME": directory, "PYTHONHASHSEED": "0", "LC_ALL": "C.UTF-8"}
            try:
                completed = subprocess.run(
                    command,
                    text=True,
                    capture_output=True,
                    timeout=timeout_seconds + 1,
                    cwd=directory,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    preexec_fn=lambda: self._limits(memory_mb, timeout_seconds),
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return {"ok": False, "error": "timeout", "exit_code": None, "stdout": exc.stdout or "", "stderr": exc.stderr or ""}
            return {
                "ok": completed.returncode == 0,
                "exit_code": completed.returncode,
                "stdout": completed.stdout[-16_000:],
                "stderr": completed.stderr[-16_000:],
                "namespace": "user+net+mount+pid",
                "resource_limits": {"timeout_seconds": timeout_seconds, "memory_mb": memory_mb},
                "filesystem_isolation": False,
            }
