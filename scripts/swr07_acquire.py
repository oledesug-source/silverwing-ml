#!/usr/bin/env python3
"""Verify or explicitly acquire pinned official SW-R07 foundation files.

Default mode never downloads.  ``--download`` uses only the official Hugging
Face Hub client and the exact repository revision in the source manifest;
there are no mirrors, remote executors, or trust_remote_code options.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from foundation.swr07.artifacts import (
    ROOT,
    load_json,
    safe_relative_path,
    source_model,
    verify_file,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen3.5-4b", "qwen3-4b"], default="qwen3.5-4b")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--download", action="store_true", help="Explicitly download official files on an authorized host")
    args = parser.parse_args()
    model = source_model(args.model)
    destination = args.model_path or ROOT / "models/swr07" / model["repository"].split("/")[-1]
    destination = destination.resolve()
    pinned = [item for item in model["files"] if item["path"].endswith((".safetensors", ".index.json"))]
    pinned += model.get("runtime_files", [])
    # Remove duplicate config entries while preserving order.
    unique: list[dict] = []
    seen: set[str] = set()
    for item in pinned:
        if item["path"] not in seen:
            unique.append(item)
            seen.add(item["path"])
    if args.download:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            parser.error(f"official Hub client is required for --download: {exc}")
        # Only pinned files are requested; no repository code is executed.
        snapshot_download(
            repo_id=model["repository"], revision=model["revision"],
            local_dir=str(destination), local_dir_use_symlinks=False,
            allow_patterns=[item["path"] for item in unique], max_workers=1,
        )
    results = []
    for item in unique:
        path = destination / safe_relative_path(item["path"])
        try:
            results.append(verify_file(path, item, require=False))
        except ValueError as exc:
            results.append({"path": str(path), "verified": False, "status": "hash_or_size_mismatch", "error": str(exc)})
    complete = all(item["verified"] for item in results)
    report = {
        "schema_version": "swr07-foundation-acquisition-v1",
        "model": args.model,
        "repository": model["repository"],
        "revision": model["revision"],
        "license": model["license"],
        "destination": str(destination),
        "download_requested": args.download,
        "source": model["source_urls"],
        "files": results,
        "files_verified": sum(bool(item["verified"]) for item in results),
        "files_expected": len(results),
        "status": "verified_official_files" if complete else "blocked_weights_or_runtime_files_not_acquired",
        "weights_acquired": complete and any(item["path"].endswith(".safetensors") for item in results),
        "safe_weight_loading_authorized": complete,
        "production_ready": False,
        "notes": "Metadata verification is not model inference, GPU qualification, training, or capability evaluation.",
    }
    output = ROOT / "experiments/eval/swr07-foundation-acquisition.json"
    write_json(output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
