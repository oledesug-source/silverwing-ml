"""SW-R10D: hash-gated artifact import; refusals are as important as acceptances."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import sw10_artifact_import as imp  # noqa: E402


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo should-never-run",))


def _catalogue(tmp: Path, entries: list[dict]) -> Path:
    path = tmp / "catalogue.json"
    path.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    return path


def _entry(cid: str, sha: str | None, stage: str = "SFT", status: str = "MISSING") -> dict:
    return {"catalogue_id": cid, "original_filename": "best.pt", "expected_sha256": sha,
            "associated_model": "m", "tokenizer": "t", "training_stage": stage, "dataset_hash": None,
            "recovery_status": status}


def _run(tmp: Path, entries, source: Path, expected: str, test_only: bool = False):
    cat = _catalogue(tmp, entries)
    return imp.do_import("sw10-x", source, expected, test_only, catalogue_path=cat,
                         import_root=tmp / "imports", test_root=tmp / "smoke", record_dir=tmp / "records")


def _tensor_ckpt(path: Path) -> str:
    torch.save({"model_state": {"w": torch.zeros(2)}}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_accepts_matching_hash(tmp_path: Path):
    src = tmp_path / "best.pt"
    sha = _tensor_ckpt(src)
    rec = _run(tmp_path, [_entry("sw10-x", sha)], src, sha)
    assert rec["status"] == "RECOVERED-HASH-VERIFIED"
    assert (tmp_path / "imports" / "sw10-x" / "best.pt").exists()
    assert json.loads((tmp_path / "records" / "sw10-x.json").read_text())["sha256"] == sha


def test_refuses_when_no_hash_recorded(tmp_path: Path):
    src = tmp_path / "best.pt"
    sha = _tensor_ckpt(src)
    with pytest.raises(imp.ImportRefused, match="no recorded SHA-256"):
        _run(tmp_path, [_entry("sw10-x", None)], src, sha)


def test_refuses_supplied_hash_not_matching_catalogue(tmp_path: Path):
    src = tmp_path / "best.pt"
    sha = _tensor_ckpt(src)
    with pytest.raises(imp.ImportRefused, match="does not match the catalogue"):
        _run(tmp_path, [_entry("sw10-x", "0" * 64)], src, sha)


def test_refuses_file_whose_bytes_differ(tmp_path: Path):
    src = tmp_path / "best.pt"
    sha = _tensor_ckpt(src)
    other = tmp_path / "other.pt"
    torch.save({"model_state": {"w": torch.ones(2)}}, other)
    with pytest.raises(imp.ImportRefused, match="SHA-256 mismatch"):
        _run(tmp_path, [_entry("sw10-x", sha)], other, sha)


def test_refuses_unrestricted_pickle_payload(tmp_path: Path):
    src = tmp_path / "evil.pt"
    src.write_bytes(pickle.dumps({"model_state": _Evil()}))
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    with pytest.raises(Exception):
        _run(tmp_path, [_entry("sw10-x", sha)], src, sha)
    assert not (tmp_path / "imports" / "sw10-x").exists()


def test_refuses_smoke_without_test_only_and_isolates_it(tmp_path: Path):
    src = tmp_path / "smoke.pt"
    sha = _tensor_ckpt(src)
    entry = _entry("sw10-x", sha, stage="smoke", status="SYNTHETIC-TEST-ONLY")
    with pytest.raises(imp.ImportRefused, match="synthetic"):
        _run(tmp_path, [entry], src, sha)
    rec = _run(tmp_path, [entry], src, sha, test_only=True)
    assert rec["status"] == "IMPORTED-TEST-ONLY"
    assert not (tmp_path / "imports").exists()
    assert (tmp_path / "smoke" / "sw10-x" / "smoke.pt").exists()


def test_refuses_gguf_without_magic(tmp_path: Path):
    src = tmp_path / "model.gguf"
    src.write_bytes(b"NOTG" + b"\0" * 64)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    with pytest.raises(imp.ImportRefused, match="GGUF"):
        _run(tmp_path, [_entry("sw10-x", sha)], src, sha)


def test_existing_immutable_import_cannot_be_overwritten(tmp_path: Path):
    src = tmp_path / "best.pt"
    sha = _tensor_ckpt(src)
    _run(tmp_path, [_entry("sw10-x", sha)], src, sha)
    dest = tmp_path / "imports" / "sw10-x" / "best.pt"
    os.chmod(dest, 0o600)
    dest.write_bytes(b"tampered")
    with pytest.raises(imp.ImportRefused, match="differs"):
        _run(tmp_path, [_entry("sw10-x", sha)], src, sha)


def test_recovery_catalogue_has_no_fabricated_recoveries():
    cat = json.loads((ROOT / "experiments" / "sw-r10" / "SW-R10-CHECKPOINT-RECOVERY.json").read_text())
    assert cat["reference_count"] == 30
    for e in cat["entries"]:
        if e["recovery_status"].startswith("RECOVERED"):
            assert e["located_files"], e["catalogue_id"]
        if e["expected_sha256"] is None:
            assert e["recovery_status"] != "RECOVERED-HASH-VERIFIED"
        if e["training_stage"] == "smoke":
            assert e["production_asset"] is False
