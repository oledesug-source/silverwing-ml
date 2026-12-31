"""SW-R10D: reconcile the 30 historical weight references and record recovery status.

Reads experiments/sw-r09/SW-R09-ASSET-INVENTORY.json (30 references).
Searches only authorised local locations (this repository, /tmp/sw09, /tmp/sw10, the home
directory) for any file whose SHA-256 equals an expected hash, and searches git history for
weight blobs. Writes experiments/sw-r10/SW-R10-CHECKPOINT-RECOVERY.json.

A reference is marked RECOVERED only when a file with its exact expected SHA-256 is present.
Nothing is fabricated: missing entries stay MISSING, and synthetic smoke entries stay
SYNTHETIC-TEST-ONLY.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INVENTORY = ROOT / "experiments" / "sw-r09" / "SW-R09-ASSET-INVENTORY.json"
OUT = ROOT / "experiments" / "sw-r10" / "SW-R10-CHECKPOINT-RECOVERY.json"
SEARCH_ROOTS = [ROOT, Path("/tmp/sw09"), Path("/tmp/sw10"), Path.home()]
WEIGHT_SUFFIXES = {".pt", ".pth", ".bin", ".gguf", ".safetensors", ".ckpt"}
HISTORICAL_TOKENIZER = "22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_by_hash(expected: set[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {e: [] for e in expected}
    seen: set[Path] = set()
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix.lower() not in WEIGHT_SUFFIXES or not p.is_file() or p in seen:
                continue
            if any(part in {".git", "node_modules", ".venv", "__pycache__"} for part in p.parts):
                continue
            seen.add(p)
            if p.stat().st_size < 1 << 20:
                continue
            digest = sha256(p)
            if digest in found:
                found[digest].append(str(p))
    return found


def git_weight_blobs() -> int:
    out = subprocess.run(["git", "rev-list", "--all", "--objects"], cwd=ROOT, capture_output=True, text=True).stdout
    return sum(1 for line in out.splitlines() if any(line.endswith(s) for s in WEIGHT_SUFFIXES))


def classify(path: str, label: str) -> dict:
    p = path.lower()
    if "smoke" in p or "synthetic" in label.lower():
        return {"associated_model": "synthetic smoke (test-only)", "tokenizer": "test fixture",
                "training_stage": "smoke", "production_asset": False, "dataset_hash": None}
    if "swr06" in p and "gguf" in p:
        return {"associated_model": "SmolLM2-135M-Instruct Q4_1 (external base, community quantisation)",
                "tokenizer": "external (SmolLM2 native)", "training_stage": "external base", "production_asset": False,
                "dataset_hash": None}
    if "swr06" in p:
        return {"associated_model": "SmolLM2-135M-Instruct + LoRA (SW-R06 run1)",
                "tokenizer": "external (SmolLM2 native)", "training_stage": "LoRA adaptation",
                "production_asset": True, "dataset_hash": None}
    if "swr02" in p:
        return {"associated_model": "SW-R02 compact native (2.39M)", "tokenizer": "not recorded",
                "training_stage": "initialisation" if "initial" in p else "native training", "production_asset": True,
                "dataset_hash": None}
    if "swr03" in p:
        return {"associated_model": "SW-R03 compact native", "tokenizer": "not recorded",
                "training_stage": "native training", "production_asset": True, "dataset_hash": None}
    stage = ("alignment" if "alignment" in p else "SFT" if "sft" in p else "continued pretraining" if "cont" in p
             else "quickstart" if "quickstart" in p else "pretraining")
    dataset = "4a52bb9d (SFT run, per sft_report)" if "sft" in p else "c0498780 (historical pin)"
    return {"associated_model": "102M silverwing-decoder-v2 (config model.yaml)", "tokenizer": f"tokenizer-v1 {HISTORICAL_TOKENIZER[:8]} legacy-boundary-v1",
            "training_stage": stage, "production_asset": True, "dataset_hash": dataset}


def main() -> int:
    inv = json.loads(INVENTORY.read_text(encoding="utf-8"))
    refs = inv["weights"]
    expected_hashes = {r["expected_sha256"] for r in refs if r.get("expected_sha256")}
    found = find_by_hash(expected_hashes)
    blobs = git_weight_blobs()

    entries = []
    first_seen: dict[str, str] = {}
    for i, r in enumerate(refs, start=1):
        path = r["path"]
        label = r.get("label", "")
        exp = r.get("expected_sha256")
        meta = classify(path, label)
        matches = found.get(exp, []) if exp else []
        if exp and matches:
            status = "RECOVERED-HASH-VERIFIED"
        elif meta["training_stage"] == "smoke":
            status = "SYNTHETIC-TEST-ONLY (not a production asset; never substitute)"
        else:
            status = "MISSING"
        dup_of = first_seen.get(path)
        first_seen.setdefault(path, f"sw10-ckpt-{i:02d}")
        entries.append({
            "catalogue_id": f"sw10-ckpt-{i:02d}",
            "duplicate_reference_of": dup_of,
            "original_filename": Path(path).name,
            "original_path": path,
            "expected_sha256": exp,
            "expected_sha256_source": r.get("recorded_in", []) if exp else "not recorded in repository or reports",
            **meta,
            "original_storage_reference": {
                "repository_path": path,
                "git_history_weight_blobs": "none found" if blobs == 0 else f"{blobs} blobs found",
                "recorded_in": r.get("recorded_in", []),
            },
            "recovery_status": status,
            "located_files": matches,
            "present_locally": bool(matches),
            "search_performed": ["repository tree", "git history (all refs)", "/tmp/sw09", "/tmp/sw10", "home directory"],
        })

    summary = {
        "recovered_verified": sum(1 for e in entries if e["recovery_status"].startswith("RECOVERED")),
        "missing": sum(1 for e in entries if e["recovery_status"] == "MISSING"),
        "synthetic_test_only": sum(1 for e in entries if e["recovery_status"].startswith("SYNTHETIC")),
        "missing_without_recorded_hash": sum(1 for e in entries if e["recovery_status"] == "MISSING" and not e["expected_sha256"]),
    }
    out = {
        "schema": "sw10-checkpoint-recovery-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_inventory": str(INVENTORY.relative_to(ROOT)),
        "reference_count": len(entries),
        "unique_file_count": len({e["original_path"] for e in entries}),
        "duplicate_references": [e["catalogue_id"] for e in entries if e["duplicate_reference_of"]],
        "summary": summary,
        "git_history_weight_blobs": blobs,
        "policy": "A reference is RECOVERED only when a file with its exact expected SHA-256 is present and verified. "
                  "Replacement with a same-identity fabricated checkpoint is prohibited.",
        "entries": entries,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
