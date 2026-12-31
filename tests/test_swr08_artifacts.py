"""SW-R08M: artifact bootstrap check/smoke behaviour."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "bootstrap_artifacts.py"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT)


def test_check_fails_with_actionable_message_when_missing(tmp_path: Path) -> None:
    result = run("check", "--tokenizer-dir", str(tmp_path / "absent"))
    assert result.returncode == 1
    assert "MISSING ARTIFACTS" in result.stderr
    assert "bootstrap_artifacts.py smoke" in result.stderr


def test_smoke_artifacts_are_labelled_synthetic(tmp_path: Path) -> None:
    out = tmp_path / "smoke"
    result = run("smoke", "--out-dir", str(out))
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["production_asset"] is False
    assert manifest["kind"] == "synthetic-smoke"
    assert "SYNTHETIC" in manifest["label"]
    assert (out / "SYNTHETIC-SMOKE-ONLY.txt").exists()
    for name, meta in manifest["files"].items():
        assert (out / name).stat().st_size == meta["bytes"]


def test_check_passes_for_smoke_artifacts(tmp_path: Path) -> None:
    out = tmp_path / "smoke"
    assert run("smoke", "--out-dir", str(out)).returncode == 0
    result = run("check", "--tokenizer-dir", str(out / "tokenizer"), "--checkpoint", str(out / "checkpoints" / "SYNTHETIC-smoke.pt"))
    assert result.returncode == 0, result.stderr


def test_smoke_output_is_gitignored() -> None:
    result = subprocess.run(["git", "check-ignore", "-q", "experiments/smoke/x.pt"], cwd=ROOT)
    if (ROOT / ".git").exists():
        assert result.returncode == 0
