"""SW-R09E: requalification scorer strictness and fail-closed harness paths."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from sw09_requalify import extract_numeric_answer, score  # noqa: E402

NUMERIC = {"task_type": "numeric", "expected": "11"}
TEXT = {"task_type": "exact_text", "expected": "silver"}


@pytest.mark.parametrize("output", ["11", "11.", "Answer: 11", "= 11", "result: 11"])
def test_clean_numeric_answers_are_accepted(output):
    assert score(NUMERIC, output)["correct"] is True


@pytest.mark.parametrize("output", [
    "11x + 24.  4.",            # number inside an expression
    "x^( 6 x^(",                 # stray digit in noise
    "litlitlit11x + 24.",        # number inside garbage (the lenient v1 false positive)
    "8x + 28x + 28x",
    "",
    "the answer is 11 ish",      # not a clean statement
])
def test_noise_containing_numbers_is_rejected(output):
    assert score(NUMERIC, output)["correct"] is False


def test_fractions_are_evaluated():
    assert score({"task_type": "numeric", "expected": "1/3"}, "1/3")["correct"] is True
    assert score({"task_type": "numeric", "expected": "1/3"}, "0.333")["correct"] is False


def test_exact_text_normalisation():
    assert score(TEXT, "Silver.")["correct"] is True
    assert score(TEXT, "silver and gold")["correct"] is False


def test_extract_returns_none_for_unstated_answers():
    assert extract_numeric_answer("maybe about eleven") is None


def test_absent_checkpoint_is_blocked_not_fabricated(tmp_path: Path):
    out = tmp_path / "r.json"
    bench = ROOT / "tests"  # not used: the blocked path returns before loading items
    res = subprocess.run([sys.executable, str(ROOT / "scripts/sw09_requalify.py"), "--checkpoint",
                          str(tmp_path / "absent.pt"), "--benchmark-dir", str(bench), "--out", str(out)],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0
    rec = json.loads(out.read_text())
    assert rec["candidate"]["status"] == "blocked"
    assert rec["candidate"]["items_evaluated"] == 0
    assert rec["candidate"]["results"] is None


def test_hash_mismatch_stops_before_evaluation(tmp_path: Path):
    fake = tmp_path / "fake.pt"
    fake.write_bytes(b"not a checkpoint")
    out = tmp_path / "r.json"
    res = subprocess.run([sys.executable, str(ROOT / "scripts/sw09_requalify.py"), "--checkpoint", str(fake),
                          "--expected-sha256", "0" * 64, "--benchmark-dir", str(ROOT / "tests"), "--out", str(out)],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 2
    rec = json.loads(out.read_text())
    assert rec["candidate"]["status"] == "blocked"
    assert "sha256 mismatch" in rec["candidate"]["reason"]
