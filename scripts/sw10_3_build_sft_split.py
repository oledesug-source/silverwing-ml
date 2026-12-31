"""SW-R10.3: deterministic train/validation split for the SFT-family pools (new dataset identity).

Input : datasets_local/pools/{sft_arithmetic_algebra,reasoning_traces,tool_use,coding}.jsonl
        (exported by scripts/sw10_usable_pool.py --export; git-ignored; source commit 890857c)
Output: datasets_local/sft_family/{train,validation}.jsonl  (rows: {"text": ..., "pool": ..., "key": ...})
        datasets_local/sft_family/MANIFEST.json              (counts, SHA-256 per file, split rule)

Split rule: sha256(normalised text) first 8 hex digits, mod 100 < 5 -> validation, else train.
This is a new dataset identity. It is NOT a historical artifact and does not replace any recorded hash.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sw10_usable_pool import text_of  # same text formatting as the pool filter

POOLS = ["sft_arithmetic_algebra", "reasoning_traces", "tool_use", "coding"]
SRC = ROOT / "datasets_local" / "pools"
OUT = ROOT / "datasets_local" / "sft_family"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    handles = {s: (OUT / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "validation")}
    counts: Counter = Counter()
    chars: Counter = Counter()
    seen_global: set = set()
    for pool in POOLS:
        for line in (SRC / f"{pool}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            text = text_of(json.loads(line))
            key = hashlib.sha256(" ".join(text.split()).lower().encode("utf-8")).hexdigest()
            if key in seen_global:  # cross-pool exact dedup (already enforced upstream; re-checked here)
                counts["dropped_cross_pool_duplicate"] += 1
                continue
            seen_global.add(key)
            split = "validation" if int(key[:8], 16) % 100 < 5 else "train"
            handles[split].write(json.dumps({"text": text, "pool": pool, "key": key}, ensure_ascii=False) + "\n")
            counts[f"{split}_records"] += 1
            chars[f"{split}_chars"] += len(text)
    for h in handles.values():
        h.close()
    files = {}
    for s in ("train", "validation"):
        p = OUT / f"{s}.jsonl"
        files[s] = {"records": counts[f"{s}_records"], "chars": chars[f"{s}_chars"],
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    manifest = {"schema": "sw10.3-sft-family-split-v1", "identity": "sw10-r10.3-sft-family-v1",
                "source_pools": POOLS, "source_commit": "890857c2890804c397dbad822af73eef728d7a91",
                "split_rule": "sha256(normalised text)[:8] mod 100 < 5 -> validation",
                "dropped": dict(counts), "files": files,
                "note": "git-ignored local export; not a historical artifact; not a pinned release"}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
