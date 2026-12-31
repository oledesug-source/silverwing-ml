"""SW-R08N: scripts/generate.py error paths exit with defined codes (no tracebacks)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATE = ROOT / "scripts" / "generate.py"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(GENERATE), *args], capture_output=True, text=True, cwd=ROOT)


def test_missing_checkpoint_is_clean_error(tmp_path: Path) -> None:
    result = run("--checkpoint", str(tmp_path / "nope.pt"), "--prompt", "hi")
    assert result.returncode != 0
    assert "error: cannot load model" in result.stderr
    assert "Traceback" not in result.stderr


def test_help_exits_zero() -> None:
    result = run("--help")
    assert result.returncode == 0
    assert "--checkpoint" in result.stdout
