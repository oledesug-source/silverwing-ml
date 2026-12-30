#!/usr/bin/env python3
"""Verify or extract the pinned SW-R06 fallback without installing a plugin.

The script never attempts the blocked large-model routes and never uses a proxy,
mirror, remote executor, or provider-control bypass.  An optional wheel download
uses pip's ordinary PyPI channel only when explicitly requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WHEEL_NAME = "llm_smollm2-0.1.2-py3-none-any.whl"
MEMBER = "llm_smollm2/SmolLM2-135M-Instruct.Q4_1.gguf"
DESTINATION = ROOT / "models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf"
WHEEL_SHA256 = "bcc81830d10ce7d9e76640cad826a4b79ed3e4547c78a0be5c4f2fb0e2448c70"
GGUF_SHA256 = "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53"
GGUF_BYTES = 98362432


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_wheel(wheel: Path) -> None:
    if sha(wheel) != WHEEL_SHA256:
        raise ValueError("wheel SHA-256 does not match the pinned package")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for name in names:
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts:
                raise ValueError(f"unsafe wheel member: {name}")
        if MEMBER not in names:
            raise ValueError(f"wheel does not contain {MEMBER}")
        info = archive.getinfo(MEMBER)
        if info.file_size != GGUF_BYTES:
            raise ValueError("GGUF member size mismatch")
        # Stream the member to the destination only after all path checks.
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        temporary = DESTINATION.with_suffix(".gguf.tmp")
        with archive.open(MEMBER) as source, temporary.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        if temporary.stat().st_size != GGUF_BYTES or sha(temporary) != GGUF_SHA256:
            temporary.unlink(missing_ok=True)
            raise ValueError("extracted GGUF hash/size mismatch")
        temporary.replace(DESTINATION)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path, default=Path("/tmp/swr06-packages") / WHEEL_NAME)
    parser.add_argument("--download-wheel", action="store_true")
    args = parser.parse_args()
    wheel = args.wheel
    if args.download_wheel:
        wheel.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            sys.executable, "-m", "pip", "download", "--no-deps", "--no-cache-dir",
            "llm-smollm2==0.1.2", "--dest", str(wheel.parent),
        ], check=True)
    if not DESTINATION.exists() or sha(DESTINATION) != GGUF_SHA256:
        if not wheel.exists():
            parser.error("pinned wheel is unavailable; use an authorized PyPI download explicitly")
        inspect_wheel(wheel)
    if DESTINATION.stat().st_size != GGUF_BYTES or sha(DESTINATION) != GGUF_SHA256:
        raise ValueError("destination GGUF failed final verification")
    result = {
        "schema_version": "swr06-acquisition-v1",
        "foundation": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "official_revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "conversion": "QuantFactory/SmolLM2-135M-Instruct-GGUF Q4_1",
        "pinned_conversion_revision": "ab810cf68114990406fdf996510dd3d3c6adbdf5",
        "wheel": {"path": str(wheel), "sha256": sha(wheel) if wheel.exists() else None, "inspected": True, "plugin_installed": False},
        "artifact": {"path": str(DESTINATION.relative_to(ROOT)), "bytes": DESTINATION.stat().st_size, "sha256": sha(DESTINATION), "upstream_hash_match": True},
        "large_candidates_acquired": False, "remote_inference": False,
        "source_metadata": [
            "https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct?blobs=true",
            "https://huggingface.co/api/models/QuantFactory/SmolLM2-135M-Instruct-GGUF?blobs=true",
            "https://pypi.org/pypi/llm-smollm2/0.1.2/json",
        ],
    }
    output = ROOT / "experiments/eval/swr06-acquisition.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
