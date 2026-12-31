"""SW-R09B: model-asset inventory with verification status.

Inspects (1) local artifacts, (2) historical artifacts recorded in reports on
the preserved git refs (origin/main and origin/arena/052e533b-silverwing-ml),
and (3) the corpus and tokenizer. For every recorded checkpoint it reports
whether the file is present locally, its expected SHA-256 and its source
report. Nothing is deleted or overwritten. Smoke artifacts are labelled.

Usage: python scripts/sw09_asset_inventory.py --main-ref origin/main --hist-ref origin/arena/052e533b-silverwing-ml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.corpus.verify import verify_dataset  # noqa: E402
from foundation.tokenizer import TokenizerV2  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def git_json(ref: str, path: str):
    try:
        return json.loads(git("show", f"{ref}:{path}"))
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return None


def walk_pairs(obj, out: dict, source: str) -> None:
    if isinstance(obj, dict):
        path = obj.get("checkpoint_path") or obj.get("checkpoint") or obj.get("path")
        digest = obj.get("checkpoint_sha256") or obj.get("base_gguf_sha256") or obj.get("expected_sha256") or obj.get("sha256")
        if isinstance(path, str) and isinstance(digest, str) and len(digest) == 64 and path.endswith((".pt", ".gguf")):
            out.setdefault(path, {"sha256": digest, "sources": set()})["sources"].add(source)
        for value in obj.values():
            walk_pairs(value, out, source)
    elif isinstance(obj, list):
        for value in obj:
            walk_pairs(value, out, source)


def historical_checkpoints(hist_ref: str) -> dict:
    tree = git("ls-tree", "-r", "--name-only", hist_ref, "experiments/eval").splitlines()
    found: dict = {}
    for path in tree:
        if path.endswith(".json"):
            data = git_json(hist_ref, path)
            if data is not None:
                walk_pairs(data, found, path)
    return found


def corpus_content_check(corpus_dir: Path) -> dict:
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    results = {}
    for split, info in manifest["splits"].items():
        total = bad = 0
        for shard in info["shards"]:
            for line in (corpus_dir / shard).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                total += 1
                if hashlib.sha256(rec["text"].encode("utf-8")).hexdigest() != rec["content_hash"]:
                    bad += 1
        results[split] = {"records": total, "content_hash_mismatches": bad, "manifest_records": info["records"]}
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-ref", default="origin/main")
    ap.add_argument("--hist-ref", default="origin/arena/052e533b-silverwing-ml")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/sw-r09/SW-R09-ASSET-INVENTORY.json")
    args = ap.parse_args(argv)

    inv: dict = {"schema_version": "sw-r09-asset-inventory-v1", "generated_at": datetime.now(timezone.utc).isoformat(),
                 "refs": {"main": args.main_ref, "historical": args.hist_ref,
                          "main_commit": git("rev-parse", args.main_ref).strip(),
                          "historical_commit": git("rev-parse", args.hist_ref).strip()}}

    # Tokenizer: recovered from origin/main and verified against recorded hash.
    tok_dir = ROOT / "experiments/tokenizer"
    tok_files = {}
    if (tok_dir / "config.json").exists():
        for name in ["config.json", "merges.json", "vocab.json", "tokenizer_hash", "tokenizer_training_report.json"]:
            tok_files[f"experiments/tokenizer/{name}"] = {"sha256": sha256_file(tok_dir / name), "bytes": (tok_dir / name).stat().st_size}
        tok = TokenizerV2.load(tok_dir)
        recorded = (tok_dir / "tokenizer_hash").read_text().strip()
        inv["tokenizer"] = {
            "present": True, "recovered_from": f"{args.main_ref}:experiments/tokenizer (git-ignored locally)",
            "files": tok_files, "tokenizer_hash_recorded": recorded, "tokenizer_hash_computed": tok.digest(),
            "hash_verified": tok.digest() == recorded, "artifact_version": tok.version, "encoding": tok.encoding,
            "vocab_size": tok.vocab_size, "used_by": "102M-architecture historical runs (12 reports)",
        }
    else:
        inv["tokenizer"] = {"present": False}

    # Corpus: recovered; dataset root hash check.
    corpus_dir = ROOT / "experiments/corpus"
    if corpus_dir.exists():
        vr = verify_dataset(corpus_dir)
        inv["corpus"] = {
            "present": True, "recovered_from": f"{args.main_ref}:experiments/corpus (git-ignored locally)",
            "files": {f"experiments/corpus/{p.name}": {"sha256": sha256_file(p), "bytes": p.stat().st_size}
                      for p in sorted(corpus_dir.glob("*.jsonl")) + [corpus_dir / "manifest.json"]},
            "manifest_dataset_hash": vr.recorded_dataset_hash, "computed_dataset_hash": vr.computed_dataset_hash,
            "root_hash_verified": vr.ok, "split_errors": vr.split_errors,
            "per_record_content_hash": corpus_content_check(corpus_dir),
            "used_by": "102M-architecture historical runs (dataset_hash c0498780...)",
        }
    else:
        inv["corpus"] = {"present": False}

    # Historical weights: presence and expected hash from recorded reports.
    recorded = {}
    for name in ["experiments/checkpoints/training_report.json", "experiments/checkpoints/cont/training_report.json",
                 "experiments/checkpoints/quickstart/training_report.json", "experiments/checkpoints/sft/sft_report.json",
                 "experiments/checkpoints/sft-combined/sft_report.json", "experiments/checkpoints/sft-reasoning/sft_report.json",
                 "experiments/checkpoints/comprehensive-sft/sft_report.json", "experiments/checkpoints/alignment/alignment_report.json"]:
        data = git_json(args.main_ref, name)
        if data:
            recorded[name] = {k: data.get(k) for k in ["run_id", "model_name", "git_commit", "tokenizer_hash", "dataset_hash",
                                                       "num_parameters", "steps_done", "final_eval_loss", "final_perplexity",
                                                       "best_checkpoint", "final_checkpoint", "init_from", "dataset_path"]}
    inv["main_branch_training_reports"] = recorded

    hist = historical_checkpoints(args.hist_ref)
    weights = []
    for path, meta in sorted(hist.items()):
        rel = path.replace("/home/user/silverwing-ml/", "")
        local = ROOT / rel
        is_smoke = "smoke" in rel.lower()
        weights.append({
            "path": rel, "expected_sha256": meta["sha256"], "present_locally": local.exists(),
            "sha256_verified": (sha256_file(local) == meta["sha256"]) if local.exists() else None,
            "production_asset": not is_smoke, "label": "SYNTHETIC SMOKE (not a model asset)" if is_smoke else "production-lineage",
            "recorded_in": sorted(meta["sources"])[:3],
        })
    # 102M-family weights are referenced by name in the main-branch reports but no hash was recorded.
    for name in ["experiments/checkpoints/best.pt", "experiments/checkpoints/final.pt", "experiments/checkpoints/cont/best.pt",
                 "experiments/checkpoints/cont/final.pt", "experiments/checkpoints/quickstart/best.pt", "experiments/checkpoints/quickstart/final.pt",
                 "experiments/checkpoints/sft/best.pt", "experiments/checkpoints/sft/final.pt", "experiments/checkpoints/sft-combined/best.pt",
                 "experiments/checkpoints/sft-combined/final.pt", "experiments/checkpoints/sft-reasoning/best.pt", "experiments/checkpoints/sft-reasoning/final.pt",
                 "experiments/checkpoints/comprehensive-sft/best.pt", "experiments/checkpoints/comprehensive-sft/final.pt",
                 "experiments/checkpoints/alignment/best.pt", "experiments/checkpoints/alignment/final.pt"]:
        weights.append({"path": name, "expected_sha256": None, "present_locally": (ROOT / name).exists(), "sha256_verified": None,
                        "production_asset": True, "label": "production-lineage (hash not recorded in reports)",
                        "recorded_in": ["origin/main reports"]})
    inv["weights"] = weights
    inv["weights_present_locally"] = sum(1 for w in weights if w["present_locally"])
    inv["historical_model_files_on_disk"] = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*.pt") if ".venv" not in p.parts and "pytest" not in str(p)]
    inv["external_base_models"] = [w for w in weights if w["path"].endswith(".gguf")]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"tokenizer hash verified: {inv['tokenizer'].get('hash_verified')}")
    print(f"corpus root hash verified: {inv['corpus'].get('root_hash_verified')}")
    print(f"recorded weight files: {len(weights)}; present locally: {inv['weights_present_locally']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
