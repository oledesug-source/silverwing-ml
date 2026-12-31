"""SW-R10D: secure, hash-gated import of a supplied historical artifact.

Usage:
  python scripts/sw10_artifact_import.py --catalogue-id sw10-ckpt-01 --source /path/file.pt \
      --expected-sha256 <sha> [--test-only]

Fail-closed rules:
  * the catalogue entry must exist and record an expected SHA-256 (no hash -> refuse);
  * the supplied --expected-sha256 must equal the catalogue value;
  * the source file's SHA-256 must equal that value;
  * SYNTHETIC entries are refused unless --test-only, and then only into experiments/smoke-imports/;
  * .pt/.pth payloads must load with torch.load(weights_only=True) (no unrestricted pickle);
  * .gguf must start with the GGUF magic;
  * an existing import at the destination must have identical bytes (immutable);
  * on success: a read-only copy under models/imports/<catalogue_id>/ (git-ignored) and an
    import record under experiments/sw-r10/imports/<catalogue_id>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOGUE = ROOT / "experiments" / "sw-r10" / "SW-R10-CHECKPOINT-RECOVERY.json"
IMPORT_ROOT = ROOT / "models" / "imports"
TEST_ROOT = ROOT / "experiments" / "smoke-imports"
RECORD_DIR = ROOT / "experiments" / "sw-r10" / "imports"


class ImportRefused(Exception):
    pass


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_payload(path: Path) -> str:
    if path.suffix.lower() in {".pt", ".pth"}:
        import torch

        obj = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(obj, dict):
            raise ImportRefused("payload is not a dictionary")
        return "torch.load(weights_only=True) ok"
    if path.suffix.lower() == ".gguf":
        with path.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                raise ImportRefused("missing GGUF magic")
        return "GGUF magic ok"
    raise ImportRefused(f"unsupported artifact type {path.suffix}")


def do_import(catalogue_id: str, source: Path, expected: str, test_only: bool, catalogue_path: Path = CATALOGUE,
              import_root: Path = IMPORT_ROOT, test_root: Path = TEST_ROOT, record_dir: Path = RECORD_DIR) -> dict:
    cat = json.loads(catalogue_path.read_text(encoding="utf-8"))
    entry = next((e for e in cat["entries"] if e["catalogue_id"] == catalogue_id), None)
    if entry is None:
        raise ImportRefused(f"unknown catalogue id {catalogue_id}")
    recorded = entry.get("expected_sha256")
    if not recorded:
        raise ImportRefused("catalogue has no recorded SHA-256 for this artifact; import refused")
    if expected != recorded:
        raise ImportRefused("supplied expected SHA-256 does not match the catalogue")
    is_synthetic = entry["training_stage"] == "smoke" or entry["recovery_status"].startswith("SYNTHETIC")
    if is_synthetic and not test_only:
        raise ImportRefused("synthetic smoke artifact: refused without --test-only")
    if not source.is_file():
        raise ImportRefused("source file not found")
    actual = sha256(source)
    if actual != recorded:
        raise ImportRefused(f"SHA-256 mismatch: file {actual} != expected {recorded}")
    check = validate_payload(source)

    dest_root = (test_root if is_synthetic else import_root) / catalogue_id
    dest = dest_root / source.name
    if dest.exists():
        if sha256(dest) != recorded:
            raise ImportRefused("existing immutable import differs from the verified artifact")
    else:
        dest_root.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        os.chmod(dest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    record = {
        "catalogue_id": catalogue_id,
        "original_filename": entry["original_filename"],
        "sha256": recorded,
        "bytes": source.stat().st_size,
        "payload_check": check,
        "imported_to": _rel(dest),
        "synthetic_test_only": is_synthetic,
        "associated_model": entry["associated_model"],
        "tokenizer": entry["tokenizer"],
        "training_stage": entry["training_stage"],
        "dataset_hash": entry.get("dataset_hash"),
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "status": "IMPORTED-TEST-ONLY" if is_synthetic else "RECOVERED-HASH-VERIFIED",
    }
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / f"{catalogue_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogue-id", required=True)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--expected-sha256", required=True)
    ap.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    try:
        rec = do_import(args.catalogue_id, args.source, args.expected_sha256, args.test_only)
    except ImportRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
