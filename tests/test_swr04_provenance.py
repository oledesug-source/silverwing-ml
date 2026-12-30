from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from foundation.swr04.provenance import (
    load_registry,
    resolve_candidate,
    verify_remote_code_manifest,
    verify_snapshot,
    write_snapshot_marker,
)
from foundation.swr04.pretrained import PretrainedAdapter


def candidate() -> dict:
    return {
        "candidate_key": "test",
        "base_model": "example/model",
        "revision": "a" * 40,
        "weight_files": [{"path": "weights.bin", "sha256": hashlib.sha256(b"weights").hexdigest(), "bytes": 7}],
        "tokenizer_files": [{"path": "tokenizer.json", "sha256": None}],
        "custom_code_files": [{"path": "custom.py", "sha256": None}],
    }


def make_snapshot(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "weights.bin").write_bytes(b"weights")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "custom.py").write_text("VALUE = 1\n", encoding="utf-8")
    write_snapshot_marker(root, candidate())


def test_snapshot_hashes_all_files_and_verifies_weights(tmp_path: Path) -> None:
    make_snapshot(tmp_path)
    result = verify_snapshot(candidate(), tmp_path)
    assert result["provenance_verified"] is True
    assert result["files_sha256"]["weights.bin"] == hashlib.sha256(b"weights").hexdigest()
    assert set(result["files_sha256"]) == {"weights.bin", "tokenizer.json", "custom.py", "swr04_snapshot_provenance.json"}


def test_snapshot_rejects_weight_mismatch(tmp_path: Path) -> None:
    make_snapshot(tmp_path)
    (tmp_path / "weights.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="mismatch"):
        verify_snapshot(candidate(), tmp_path)


def test_remote_code_review_must_match_actual_snapshot(tmp_path: Path) -> None:
    make_snapshot(tmp_path)
    verification = verify_snapshot(candidate(), tmp_path)
    manifest = tmp_path / "review.json"
    manifest.write_text(json.dumps({
        "reviewed": True,
        "custom_code_reviewed": True,
        "reviewed_by": "test-reviewer",
        "files_sha256": {"custom.py": hashlib.sha256(b"VALUE = 2\n").hexdigest()},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_remote_code_manifest(candidate(), verification, manifest)


def test_snapshot_requires_revision_binding(tmp_path: Path) -> None:
    root = tmp_path / "not-a-revision"
    root.mkdir()
    (root / "weights.bin").write_bytes(b"weights")
    with pytest.raises(ValueError, match="revision"):
        verify_snapshot(candidate(), root)


def test_adapter_refuses_unverified_provenance() -> None:
    with pytest.raises(ValueError, match="verified artifact provenance"):
        PretrainedAdapter("example/model", local_snapshot="snapshot")
    with pytest.raises(ValueError, match="endpoint artifact attestation"):
        PretrainedAdapter(
            "example/model", backend="http", endpoint="http://localhost:8080/v1",
            artifact_verification={"provenance_verified": True},
        )


def test_tool_template_mapping_preserves_vendor_contracts() -> None:
    adapter = PretrainedAdapter.__new__(PretrainedAdapter)
    tools = [{"name": "swr04_arithmetic"}]
    adapter.model_type = "olala"
    adapter.tool_format = "xml"
    assert adapter._chat_kwargs(tools)["tools"] == tools
    adapter.model_type = "smollm3"
    assert adapter._chat_kwargs(tools)["xml_tools"] == tools


def test_registry_is_valid_and_has_no_local_results() -> None:
    registry = load_registry("configs/pretrained_candidates.json")
    assert len(registry["candidates"]) == 8
    for entry in registry["candidates"]:
        assert resolve_candidate(registry, entry["candidate_key"]) is entry
        assert entry["local_result"] is None
        assert entry["benchmark_status"] == "not_run"
        assert entry["production_ready"] is False
        assert len(entry["revision"]) == 40
        for artifact in entry["weight_files"]:
            assert len(artifact["sha256"]) == 64
