"""Dataset integrity verification against manifests and record contents."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .hashing import dataset_root_digest, split_digest
from .storage import SHARD_SIZE


@dataclass
class VerificationResult:
    manifest_path: Path
    ok: bool = False
    missing_shards: list[str] = field(default_factory=list)
    split_errors: list[str] = field(default_factory=list)
    recorded_dataset_hash: str = ""
    computed_dataset_hash: str = ""
    records_checked: int = 0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "manifest_path": str(self.manifest_path),
            "missing_shards": self.missing_shards,
            "split_errors": self.split_errors,
            "recorded_dataset_hash": self.recorded_dataset_hash,
            "computed_dataset_hash": self.computed_dataset_hash,
            "records_checked": self.records_checked,
        }


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def verify_dataset(output_dir, expected_dataset_hash: str | None = None) -> VerificationResult:
    """Verify shard membership, root digest, counts, and record provenance.

    This intentionally does not require a tokenizer: token counts are checked
    for internal consistency, while exact model-token verification belongs to
    training preflight.
    """
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    result = VerificationResult(manifest_path=manifest_path)
    if not manifest_path.exists():
        result.split_errors.append("manifest.json missing")
        return result
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result.split_errors.append(f"invalid manifest: {exc}")
        return result
    splits = manifest.get("splits", {})
    if not isinstance(splits, dict):
        result.split_errors.append("manifest splits must be an object")
        return result
    listed_paths: dict[str, list[Path]] = {}
    listed_names: set[str] = set()
    for split_name, info in splits.items():
        if not isinstance(info, dict):
            result.split_errors.append(f"{split_name}: invalid split metadata")
            continue
        paths: list[Path] = []
        for shard_name in info.get("shards", []):
            shard_path = output_dir / shard_name
            listed_names.add(shard_name)
            if not shard_path.exists():
                result.missing_shards.append(shard_name)
            else:
                paths.append(shard_path)
        listed_paths[split_name] = paths
    actual_names = {path.name for path in output_dir.glob("*.jsonl")}
    for name in sorted(actual_names - listed_names):
        result.split_errors.append(f"unlisted shard detected: {name}")
    if result.missing_shards:
        result.split_errors.append("missing shard files detected")
    seen_ids: set[str] = set()
    for split_name, paths in listed_paths.items():
        info = splits[split_name]
        expected_records = int(info.get("records", 0))
        expected_shards = expected_records // SHARD_SIZE + (1 if expected_records % SHARD_SIZE else 0)
        if len(paths) != expected_shards:
            result.split_errors.append(f"{split_name}: shard count mismatch with record count")
        count = 0
        token_total = 0
        for path in paths:
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                result.split_errors.append(f"{path.name}: unreadable: {exc}")
                continue
            for line_number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    result.split_errors.append(f"{path.name}:{line_number}: invalid JSON: {exc}")
                    continue
                if not isinstance(record, dict):
                    result.split_errors.append(f"{path.name}:{line_number}: record is not an object")
                    continue
                count += 1
                result.records_checked += 1
                document_id = record.get("document_id")
                if not isinstance(document_id, str) or not document_id:
                    result.split_errors.append(f"{path.name}:{line_number}: missing document_id")
                elif document_id in seen_ids:
                    result.split_errors.append(f"duplicate document_id: {document_id}")
                else:
                    seen_ids.add(document_id)
                text = record.get("text")
                if not isinstance(text, str):
                    result.split_errors.append(f"{path.name}:{line_number}: missing text")
                elif record.get("content_hash") != _content_hash(text):
                    result.split_errors.append(f"{path.name}:{line_number}: content_hash mismatch")
                if record.get("split") is not None and record.get("split") != split_name:
                    result.split_errors.append(f"{path.name}:{line_number}: split mismatch")
                token_count = record.get("token_count", 0)
                if not isinstance(token_count, int) or token_count < 0:
                    result.split_errors.append(f"{path.name}:{line_number}: invalid token_count")
                else:
                    token_total += token_count
        if count != expected_records:
            result.split_errors.append(f"{split_name}: record count mismatch: manifest={expected_records}, actual={count}")
        if "tokens" in info and token_total != int(info["tokens"]):
            result.split_errors.append(f"{split_name}: token total mismatch: manifest={info['tokens']}, actual={token_total}")
    split_digests = {name: split_digest(paths) for name, paths in listed_paths.items() if paths}
    result.computed_dataset_hash = dataset_root_digest(split_digests)
    result.recorded_dataset_hash = manifest.get("dataset_hash", "")
    if result.recorded_dataset_hash and result.computed_dataset_hash != result.recorded_dataset_hash:
        result.split_errors.append("dataset_hash mismatch: manifest != computed")
    if expected_dataset_hash is not None:
        if expected_dataset_hash != result.recorded_dataset_hash:
            result.split_errors.append("dataset_hash mismatch: pinned expected hash != manifest")
        if expected_dataset_hash != result.computed_dataset_hash:
            result.split_errors.append("dataset_hash mismatch: pinned expected hash != computed")
    result.ok = not result.missing_shards and not result.split_errors
    return result
