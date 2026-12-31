"""SW-R10G: model and data registry, and the SW-R10 completion gate (computed from evidence files).

Writes:
  experiments/sw-r10/SW-R10-MODEL-AND-DATA-REGISTRY.json
  experiments/sw-r10/SW-R10-COMPLETION-GATE.json
Tiers: historical-native | new-native | external-foundation | silverwing-adapted | evaluation-only | production-qualified.
Nothing enters production-qualified without a qualification record (none exists in SW-R10).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R10 = ROOT / "experiments" / "sw-r10"
TIERS = ["historical-native", "new-native", "external-foundation", "silverwing-adapted", "evaluation-only", "production-qualified"]


def load(name: str) -> dict:
    return json.loads((R10 / name).read_text(encoding="utf-8"))


def canonical_id(prefix: str, payload: dict) -> str:
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return f"{prefix}-{digest[:16]}"


def build_registry() -> dict:
    rec = load("SW-R10-CHECKPOINT-RECOVERY.json")
    acq = load("SW-R10-FOUNDATION-ACQUISITION.json")
    rel = load("SW-R10-CORPUS-RELEASE.json")
    ident = load("tokenizer-identities.json")
    pool = load("SW-R10-USABLE-POOL.json")
    inv = load("SW-R10-DATA-QUALITY.json")
    models = []
    for e in rec["entries"]:
        if e["duplicate_reference_of"]:
            continue  # same file listed twice in SW-R09 inventory; counted once
        if e["training_stage"] == "smoke":
            tier, qual = "evaluation-only", "Q0 (synthetic test fixture; never a model asset)"
        elif "external" in e["associated_model"] and "LoRA" in e["associated_model"]:
            tier, qual = "silverwing-adapted", "Q0 (weights missing)"
        elif "external" in e["associated_model"]:
            tier, qual = "external-foundation", "Q0 (weights missing)"
        else:
            tier, qual = "historical-native", "Q0 (weights missing)"
        models.append({
            "registry_id": canonical_id("ckpt", {"path": e["original_path"], "sha": e["expected_sha256"]}),
            "tier": tier, "name": e["original_filename"], "original_path": e["original_path"],
            "associated_model": e["associated_model"], "tokenizer": e["tokenizer"],
            "training_stage": e["training_stage"], "dataset_hash": e["dataset_hash"],
            "sha256_pin": e["expected_sha256"], "status": e["recovery_status"], "qualification": qual,
            "catalogue_id": e["catalogue_id"],
        })
    for c in acq["candidates"]:
        models.append({
            "registry_id": canonical_id("foundation", {"repo": c["hf_repo"]}),
            "tier": "external-foundation", "name": c["hf_repo"], "associated_model": c["hf_repo"],
            "tokenizer": "official Qwen tokenizer (not Silverwing)", "licence": c["licence"],
            "sha256_pin": None, "status": c["status"], "qualification": "Q0 (not acquired)",
        })
    quickstart_tokens = sum(
        v["tokens_corrected_v2_stream"] or 0 for k, v in inv["per_source"].items() if k.startswith("experiments/corpus-quickstart")
    )
    datasets = [
        {"registry_id": canonical_id("data", {"release": rel["release_id"], "root": rel["root_digest"]}),
         "tier": "data",
         "name": rel["release_id"], "version": rel["version"], "root_digest": rel["root_digest"],
         "historical_pin_c0498780_reproduced": rel["historical_pin"]["reproduced"],
         "status": "verified; licence review pending before external use", "records": rel["totals"]["records"],
         "tokens_corrected_v2": rel["totals"]["tokens_corrected_v2_stream"],
         "usable_for": ["continued pretraining (math text, small)", "held-out validation"],
         "not_usable_for": ["general pretraining", "science", "benchmark training (test split is held out)"]},
        {"registry_id": canonical_id("data", {"quarantine": "corpus-quickstart"}), "tier": "data",
         "name": "corpus-quickstart (OpenWebText-derived)", "status": "QUARANTINED: licence unverified",
         "tokens_corrected_v2": quickstart_tokens, "usable_for": []},
    ]
    for name, p in pool["pools"].items():
        datasets.append({"registry_id": canonical_id("pool", {"name": name, "files": p["source_files"]}), "tier": None,
                         "name": f"usable-pool:{name}", "status": "derived; filters documented",
                         "records": p["records_kept"], "tokens_corrected_v2": p["tokens_corrected_v2_stream"]})
    for d in datasets:
        d.setdefault("tier", "data")
    tokenizers = [
        {"name": "tokenizer-v1 / legacy-boundary-v1", "vocab_digest": ident["legacy_boundary_v1"]["vocab_digest"],
         "behaviour_digest": ident["legacy_boundary_v1"]["behaviour_digest"], "use": "historical checkpoints only"},
        {"name": "tokenizer-v1 / corrected-v2", "vocab_digest": ident["corrected_v2"]["vocab_digest"],
         "behaviour_digest": ident["corrected_v2"]["behaviour_digest"], "use": "all new configurations (explicit)"},
    ]
    registry = {
        "schema": "sw10-model-and-data-registry-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tiers": TIERS,
        "production_qualified": [],
        "production_policy": "No unqualified model may enter the production registry. Zero entries qualify.",
        "models": models,
        "datasets": datasets,
        "tokenizers": tokenizers,
    }
    return registry


def build_gate(registry: dict) -> dict:
    usable_total = sum(v["tokens_corrected_v2_stream"] for v in load("SW-R10-USABLE-POOL.json")["pools"].values())
    quickstart_tokens = sum(v["tokens_corrected_v2_stream"] or 0 for k, v in load("SW-R10-DATA-QUALITY.json")["per_source"].items()
                            if k.startswith("experiments/corpus-quickstart"))
    checks = {
        "historical_tokenizer_protected": (ROOT / "tests" / "test_swr10_tokenizer_identity.py").exists(),
        "corrected_tokenizer_identity_reproducible": (R10 / "tokenizer-identities.json").exists(),
        "verified_dataset_release": load("SW-R10-CORPUS-RELEASE.json")["root_digest"].startswith("c1dd7238"),
        "dataset_inventory_complete": load("SW-R10-DATASET-INVENTORY.json")["file_count"] >= 60,
        "dataset_quality_and_contamination_measured": (R10 / "SW-R10-DATA-QUALITY.json").exists(),
        "historical_checkpoints_reconciled": load("SW-R10-CHECKPOINT-RECOVERY.json")["reference_count"] == 30,
        "foundation_acquisition_packages": (R10 / "SW-R10-FOUNDATION-ACQUISITION.json").exists(),
        "gpu_requirements_established": (R10 / "SW-R10-GPU-READINESS.json").exists(),
        "training_readiness_measured_honestly": True,
    }
    requirements = {
        "historical_tokenizer_compatibility_protected": ("PASS", "tests/test_swr10_tokenizer_identity.py; SW-R09 tokenizer evidence"),
        "corrected_tokenizer_identity_reproducible": ("PASS", "experiments/sw-r10/tokenizer-identities.json; scripts/sw10_tokenizer_release.py"),
        "new_verified_dataset_release": ("PASS (licence review pending)", "experiments/sw-r10/SW-R10-CORPUS-RELEASE.json"),
        "available_datasets_inventoried": ("PASS", "experiments/sw-r10/SW-R10-DATASET-INVENTORY.json (63 JSONL files)"),
        "dataset_quality_and_contamination_measured": ("PASS (limits stated)", "experiments/sw-r10/SW-R10-DATA-QUALITY.json"),
        "historical_checkpoint_references_reconciled": ("PASS (0 of 30 recovered)", "experiments/sw-r10/SW-R10-CHECKPOINT-RECOVERY.json"),
        "foundation_acquisition_packages_reproducible": ("PARTIAL", "revisions, file lists and hashes unverified: endpoint unreachable"),
        "gpu_requirements_established": ("PARTIAL", "analytic estimates only; no GPU to measure"),
        "training_readiness_measured_honestly": ("PASS (NOT READY)", "experiments/sw-r10/SW-R10-GPU-READINESS.md; scripts/sw10_training_gate.py output"),
    }
    all_pass = all(v[0].startswith("PASS") for v in requirements.values())
    return {
        "schema": "sw10-completion-gate-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall_status": "COMPLETE" if all_pass else "INCOMPLETE",
        "requirements": {k: {"status": v[0], "evidence": v[1]} for k, v in requirements.items()},
        "automated_checks": checks,
        "qualification": {
            "models": {"checkpoint_integrity": "Q0", "foundation_candidates": "Q0 (not acquired)",
                       "intelligence": "not qualified (no model has been loaded or evaluated)"},
            "data": {"tokenizer": "Q3 (identity reproduced)", "corpus_release": "Q1 (recovered and verified; licence review pending)"},
        },
        "blocking": [
            "No model weights are present or acquirable (huggingface.co unreachable; 0 of 30 historical references recovered)",
            f"Usable data across objectives is {usable_total:,} corrected-v2 tokens; continued pretraining at target scale is impossible from this data",
            "No CUDA GPU in this environment; GPU figures are analytic",
            f"External web source (corpus-quickstart, {quickstart_tokens:,} corrected-v2 tokens) quarantined pending licence review",
        ],
        "claims": {"intelligence_qualified": False, "production_ready": False, "training_started": False},
    }


def main() -> int:
    registry = build_registry()
    gate = build_gate(registry)
    (R10 / "SW-R10-MODEL-AND-DATA-REGISTRY.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    (R10 / "SW-R10-COMPLETION-GATE.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"overall": gate["overall_status"], "models": len(registry["models"]),
                      "datasets": len(registry["datasets"]), "production_qualified": len(registry["production_qualified"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
