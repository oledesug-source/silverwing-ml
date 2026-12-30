"""Hash and manifest helpers for the SW-R07 execution package.

The helpers deliberately fail closed.  A file is never loaded as a model when
its size or SHA-256 differs from the official pinned metadata.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = ROOT / "configs/swr07_foundation_sources.json"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: str | Path) -> str:
    """Hash a file in Git's blob format, matching Hugging Face blobId values."""
    data = Path(path).read_bytes()
    digest = hashlib.sha1()
    digest.update(f"blob {len(data)}\0".encode("ascii"))
    digest.update(data)
    return digest.hexdigest()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    """Write JSON atomically within the destination directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def safe_relative_path(value: str) -> Path:
    """Reject absolute paths and parent traversal in repository artifacts."""
    pure = PurePosixPath(value)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise ValueError(f"unsafe artifact path: {value!r}")
    return Path(*pure.parts)


def source_model(name: str) -> dict[str, Any]:
    models = load_json(SOURCE_CONFIG)["models"]
    if name not in models:
        raise KeyError(name)
    return models[name]


def verify_file(path: str | Path, metadata: dict[str, Any], *, require: bool = True) -> dict[str, Any]:
    """Return evidence for one pinned file, or a blocked result when absent.

    ``require=False`` is for reporting an unacquired artifact.  A present file
    with a bad hash always raises, including when ``require=False``.
    """
    candidate = Path(path)
    result: dict[str, Any] = {
        "path": str(candidate),
        "expected_bytes": metadata.get("bytes"),
        "expected_sha256": metadata.get("sha256"),
        "expected_git_blob_sha1": metadata.get("git_blob_sha1"),
        "present": candidate.exists(),
    }
    if not candidate.exists():
        if require:
            raise FileNotFoundError(candidate)
        result.update({"verified": False, "status": "not_acquired"})
        return result
    if not candidate.is_file():
        raise ValueError(f"artifact is not a regular file: {candidate}")
    actual_bytes = candidate.stat().st_size
    result["actual_bytes"] = actual_bytes
    if "bytes" in metadata and actual_bytes != metadata["bytes"]:
        raise ValueError(f"size mismatch for {candidate}: {actual_bytes} != {metadata['bytes']}")
    if "sha256" in metadata:
        actual_hash = sha256(candidate)
        result["actual_sha256"] = actual_hash
        if actual_hash != metadata["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {candidate}: {actual_hash} != {metadata['sha256']}")
    if "git_blob_sha1" in metadata:
        actual_blob = git_blob_sha1(candidate)
        result["actual_git_blob_sha1"] = actual_blob
        if actual_blob != metadata["git_blob_sha1"]:
            raise ValueError(f"Git blob SHA-1 mismatch for {candidate}: {actual_blob} != {metadata['git_blob_sha1']}")
    result.update({"verified": True, "status": "verified"})
    return result


def verify_model_files(model_name: str, root: str | Path) -> dict[str, Any]:
    """Verify all official weight shards in a model directory.

    No tokenizer or configuration file is silently substituted.  The caller
    must separately pin and verify those files before constructing a runtime.
    """
    model = source_model(model_name)
    model_root = Path(root)
    files = model["files"]
    weight_files = [item for item in files if item["path"].endswith(".safetensors")]
    if not weight_files:
        raise ValueError(f"no official safetensors shards pinned for {model_name}")
    results = [verify_file(model_root / safe_relative_path(item["path"]), item) for item in weight_files]
    return {
        "model": model_name,
        "repository": model["repository"],
        "revision": model["revision"],
        "root": str(model_root),
        "files": results,
        "weight_shards_verified": len(results),
        "weight_shards_expected": len(weight_files),
        "all_verified": True,
    }


def verify_runtime_files(model_name: str, root: str | Path) -> dict[str, Any]:
    """Verify pinned configuration, tokenizer and chat-template files."""
    model = source_model(model_name)
    model_root = Path(root)
    results = [verify_file(model_root / safe_relative_path(item["path"]), item) for item in model.get("runtime_files", [])]
    if not results:
        raise ValueError(f"no runtime files pinned for {model_name}")
    return {"model": model_name, "files": results, "all_verified": True}


def directory_manifest(root: str | Path) -> list[dict[str, Any]]:
    """Hash every regular file in a checkpoint directory, sorted by relative path."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(base)
    result = []
    for path in sorted((p for p in base.rglob("*") if p.is_file()), key=lambda p: p.relative_to(base).as_posix()):
        result.append({
            "path": path.relative_to(base).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    return result


def assert_disjoint_training_and_qualification(train_rows: Iterable[dict[str, Any]], qualification_rows: Iterable[dict[str, Any]]) -> None:
    """Reject exact prompt/answer overlap as a minimum contamination guard.

    This is intentionally only an exact-text guard.  Short generic answer
    collisions are recorded separately by the contamination report.  Neither
    check establishes semantic independence; that report must record it separately.
    """
    train_prompts = {str(row.get("prompt", row.get("instruction", ""))).strip() for row in train_rows}
    train_answers = {str(row.get("answer", row.get("response", ""))).strip() for row in train_rows}
    for row in qualification_rows:
        prompt = str(row.get("prompt", row.get("instruction", ""))).strip()
        answer = str(row.get("answer", row.get("response", ""))).strip()
        if prompt and prompt in train_prompts:
            raise ValueError(f"qualification prompt occurs in training: {row.get('id', prompt)!r}")
        # Short answers such as yes/no or 3 are not sufficient evidence of
        # leakage.  Complete substantive responses are still rejected.
        if answer and len(answer) >= 16 and answer in train_answers:
            raise ValueError(f"qualification response occurs in training: {row.get('id', prompt)!r}")


__all__ = [
    "ROOT", "SOURCE_CONFIG", "assert_disjoint_training_and_qualification",
    "directory_manifest", "git_blob_sha1", "load_json", "safe_relative_path", "sha256", "source_model", "verify_file",
    "verify_model_files", "verify_runtime_files", "write_json",
]
