"""Candidate registry and local artifact verification for SW-R04."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_registry(path: str | Path = "configs/pretrained_candidates.json") -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != "swr04-pretrained-candidates-v1":
        raise ValueError("unsupported pretrained candidate registry schema")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate registry must contain candidates")
    keys = [item.get("candidate_key") for item in candidates]
    if len(keys) != len(set(keys)) or any(not isinstance(key, str) or not key for key in keys):
        raise ValueError("candidate keys must be present and unique")
    return payload


def resolve_candidate(registry: dict[str, Any], key: str) -> dict[str, Any]:
    for candidate in registry["candidates"]:
        if candidate.get("candidate_key") == key:
            return candidate
    raise ValueError(f"unknown pretrained candidate key: {key}")


SNAPSHOT_MARKER = "swr04_snapshot_provenance.json"


def write_snapshot_marker(snapshot_dir: str | Path, candidate: dict[str, Any]) -> None:
    """Record the source binding for a local_dir snapshot download."""
    root = Path(snapshot_dir)
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "swr04-snapshot-provenance-v1",
        "base_model": candidate["base_model"],
        "revision": candidate["revision"],
    }
    (root / SNAPSHOT_MARKER).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _verify_snapshot_revision(root: Path, candidate: dict[str, Any]) -> str:
    marker = root / SNAPSHOT_MARKER
    if marker.exists():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid snapshot provenance marker: {exc}") from exc
        if payload.get("schema_version") != "swr04-snapshot-provenance-v1" or payload.get("base_model") != candidate["base_model"] or payload.get("revision") != candidate["revision"]:
            raise ValueError("snapshot provenance marker does not match the pinned candidate")
        return "marker"
    if root.name == candidate["revision"]:
        return "revision_path"
    raise ValueError("snapshot must be an exact revision cache path or contain a swr04 snapshot provenance marker")


def verify_snapshot(candidate: dict[str, Any], snapshot_dir: str | Path) -> dict[str, Any]:
    """Hash every regular file in an exact revision snapshot and check required weights."""
    root = Path(snapshot_dir)
    if not root.is_dir():
        raise ValueError(f"snapshot directory does not exist: {root}")
    revision_binding = _verify_snapshot_revision(root, candidate)
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() and not path.is_file():
            raise ValueError(f"snapshot contains a broken symlink: {path}")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            files[relative] = file_sha256(path)
    if not files:
        raise ValueError(f"snapshot is empty: {root}")
    required_weights = candidate.get("weight_files") or []
    if not required_weights:
        raise ValueError("candidate must declare weight files")
    missing = []
    mismatched = []
    for artifact in required_weights:
        name = artifact["path"]
        if name not in files:
            missing.append(name)
        else:
            expected = artifact.get("sha256")
            if not expected:
                raise ValueError(f"weight artifact lacks an upstream SHA-256: {name}")
            if files[name] != expected:
                mismatched.append(name)
            if artifact.get("bytes") is not None:
                actual_bytes = (root / name).stat().st_size
                if actual_bytes != artifact["bytes"]:
                    raise ValueError(f"weight artifact size mismatch: {name}")
    if missing or mismatched:
        raise ValueError(f"weight verification failed; missing={missing}, mismatched={mismatched}")
    tokenizer_files = candidate.get("tokenizer_files") or []
    missing_tokenizers = [item["path"] if isinstance(item, dict) else item for item in tokenizer_files]
    missing_tokenizers = [name for name in missing_tokenizers if name not in files]
    if missing_tokenizers:
        raise ValueError(f"tokenizer files missing from snapshot: {missing_tokenizers}")
    for item in tokenizer_files:
        if isinstance(item, dict) and item.get("sha256"):
            name = item["path"]
            if files[name] != item["sha256"]:
                raise ValueError(f"tokenizer SHA-256 mismatch: {name}")
    return {
        "snapshot_dir": str(root.resolve()),
        "revision": candidate["revision"],
        "revision_binding": revision_binding,
        "files_sha256": files,
        "required_weight_files_verified": True,
        "all_snapshot_files_hashed": True,
        "tokenizer_files_verified": True,
        "provenance_verified": True,
    }


def verify_remote_code_manifest(candidate: dict[str, Any], verification: dict[str, Any], path: str | Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("reviewed") is not True or manifest.get("custom_code_reviewed") is not True:
        raise ValueError("custom-code review manifest is incomplete")
    if not isinstance(manifest.get("files_sha256"), dict) or not manifest["files_sha256"]:
        raise ValueError("review manifest must list custom-code file hashes")
    expected_files = candidate.get("custom_code_files") or []
    expected_names = {item["path"] for item in expected_files}
    actual_names = set(manifest["files_sha256"])
    if expected_names and actual_names != expected_names:
        raise ValueError("review manifest must cover exactly the candidate custom-code files")
    for name, expected_hash in manifest["files_sha256"].items():
        if name not in verification["files_sha256"]:
            raise ValueError(f"reviewed custom-code file is absent from snapshot: {name}")
        if verification["files_sha256"][name] != expected_hash:
            raise ValueError(f"reviewed custom-code file hash mismatch: {name}")
    return manifest


__all__ = ["file_sha256", "load_registry", "resolve_candidate", "write_snapshot_marker", "verify_snapshot", "verify_remote_code_manifest", "SNAPSHOT_MARKER"]
