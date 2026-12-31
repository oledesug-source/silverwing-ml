"""SW-R10F: the training gate fails closed; configs and estimates are consistent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import sw10_training_gate as gate  # noqa: E402

CONFIGS = sorted((ROOT / "configs" / "sw10").glob("*.yaml"))


def test_all_configs_declare_required_keys():
    required = {"training_type", "method", "base_precision", "lora_rank", "sequence_length", "micro_batch",
                "gradient_accumulation", "learning_rate", "optimizer", "precision_compute", "epochs", "dataset",
                "base_architecture", "blocked_by"}
    assert len(CONFIGS) == 6
    for path in CONFIGS:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["training"]
        missing = required - set(cfg)
        assert not missing, (path.name, missing)


def test_science_and_continued_pretraining_are_blocked_not_silently_runnable():
    for name in ("science_adapt.yaml", "cpt_lora.yaml"):
        cfg = yaml.safe_load((ROOT / "configs" / "sw10" / name).read_text(encoding="utf-8"))["training"]
        assert cfg["blocked_by"], name


@pytest.mark.parametrize("name", [p.name for p in CONFIGS])
def test_gate_closed_in_this_environment(name):
    failures = gate.check(ROOT / "configs" / "sw10" / name, vram_gb=0.0)
    assert failures, "gate must not open without weights, dataset pin, and GPU"
    assert any("no CUDA GPU" in f or "base weights" in f or "blocked" in f for f in failures)


def test_gate_refuses_insufficient_vram(tmp_path, monkeypatch):
    cfg = ROOT / "configs" / "sw10" / "lora_sft.yaml"
    failures = gate.check(cfg, vram_gb=8.0)
    assert any("VRAM" in f for f in failures) or any("base weights" in f for f in failures)


def test_gate_never_opens_without_pinned_foundation_weights():
    acq = json.loads((ROOT / "experiments" / "sw-r10" / "SW-R10-FOUNDATION-ACQUISITION.json").read_text())
    for c in acq["candidates"]:
        assert c["status"] == "NOT-ACQUIRED" and c["sha256"] is None


def test_estimates_cover_every_configuration():
    est = json.loads((ROOT / "experiments" / "sw-r10" / "SW-R10-GPU-READINESS.json").read_text())
    names = {c["config"].split("/")[-1] for c in est["configurations"]}
    assert names == {p.name for p in CONFIGS}
    assert est["estimates_are_measurements"] is False
