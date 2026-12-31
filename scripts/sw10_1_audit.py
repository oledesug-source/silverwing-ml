"""SW-R10.1 Task 1: audit the SW-R10 deliverables for existence, hashes and cross-file consistency."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R10 = ROOT / "experiments" / "sw-r10"
DELIVERABLES = {
    "tokenizer_version_report": ["SW-R10-TOKENIZER-VERSION-REPORT.md"],
    "corpus_release": ["SW-R10-CORPUS-RELEASE.json"],
    "dataset_inventory": ["SW-R10-DATASET-INVENTORY.json"],
    "data_quality_report": ["SW-R10-DATA-QUALITY.json"],
    "checkpoint_recovery_report": ["SW-R10-CHECKPOINT-RECOVERY.json"],
    "foundation_acquisition_plan": ["SW-R10-FOUNDATION-ACQUISITION.md", "SW-R10-FOUNDATION-ACQUISITION.json"],
    "gpu_readiness_report": ["SW-R10-GPU-READINESS.md", "SW-R10-GPU-READINESS.json"],
    "model_data_registry": ["SW-R10-MODEL-AND-DATA-REGISTRY.json"],
    "completion_gate": ["SW-R10-COMPLETION-GATE.json"],
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    findings, rows = [], {}
    for name, files in DELIVERABLES.items():
        present = {f: (R10 / f).exists() for f in files}
        rows[name] = {"files": {f: {"present": v, "sha256": sha(R10 / f) if v else None} for f, v in present.items()}}
        if not all(present.values()):
            findings.append(f"MISSING deliverable: {name}")
    # cross-file: corpus root in release vs verification
    rel = json.loads((R10 / "SW-R10-CORPUS-RELEASE.json").read_text())
    ver = json.loads((R10 / "SW-R10.1-CORPUS-VERIFICATION.json").read_text()) if (R10 / "SW-R10.1-CORPUS-VERIFICATION.json").exists() else None
    if ver and ver["historical_crlf"]["root_digest"] != rel["renderings"]["historical_crlf"]["root_digest"]:
        findings.append("corpus root mismatch between release record and verification")
    # checkpoint catalogue summary recount
    cat = json.loads((R10 / "SW-R10-CHECKPOINT-RECOVERY.json").read_text())
    recounted = {"missing": sum(e["recovery_status"] == "MISSING" for e in cat["entries"]),
                 "synthetic_test_only": sum(e["recovery_status"].startswith("SYNTHETIC") for e in cat["entries"])}
    for k, v in recounted.items():
        if cat["summary"].get(k) != v:
            findings.append(f"checkpoint summary {k}={cat['summary'].get(k)} but recount={v}")
    # completion gate: every evidence path must exist; no hand-typed nonexistent references
    gate_text = (R10 / "SW-R10-COMPLETION-GATE.json").read_text()
    bad_refs = []
    for ref in set(re.findall(r"(experiments/[A-Za-z0-9_./-]+|SW-R10-[A-Z0-9-]+)", gate_text)):
        if ref.startswith("experiments/") and not (ROOT / ref).exists():
            bad_refs.append(ref)
        elif ref.startswith("SW-R10-") and not any((R10 / f).exists() for f in [ref, ref + ".json", ref + ".md"]):
            bad_refs.append(ref)
    if bad_refs:
        findings.append(f"completion gate cites nonexistent evidence: {sorted(bad_refs)}")
    # registry: no production claim
    reg = json.loads((R10 / "SW-R10-MODEL-AND-DATA-REGISTRY.json").read_text())
    if reg.get("production_qualified") != []:
        findings.append("registry claims production-qualified entries")
    # stale readiness reference anywhere in the repo
    stale = []
    for p in ROOT.rglob("*"):
        if p.is_file() and ".git" not in p.parts and "experiments/releases" not in str(p) and p.suffix in {".py", ".json", ".md"}:
            if p.name.startswith("SW10_1") or "sw10_1_audit" in p.name or "SW-R10.1-DELIVERABLE-AUDIT" in p.name:
                continue  # the audit's own literal and output
            try:
                if ("SW-R10-TRAINING-" + "READINESS") in p.read_text(errors="ignore"):
                    stale.append(str(p.relative_to(ROOT)))
            except OSError:
                pass
    if stale:
        findings.append(f"stale reference to a nonexistent readiness file in: {stale}")
    doc = {
        "schema": "sw10.1-deliverable-audit-v1",
        "deliverables": rows,
        "checks": {
            "checkpoint_summary_recount": recounted,
            "registry_production_qualified": reg.get("production_qualified"),
            "registry_models": len(reg.get("models", [])),
            "registry_datasets": len(reg.get("datasets", [])),
        },
        "findings": findings,
        "verdict": "PASS" if not findings else "FINDINGS",
    }
    (R10 / "SW-R10.1-DELIVERABLE-AUDIT.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({"verdict": doc["verdict"], "findings": findings}, indent=1))


if __name__ == "__main__":
    main()
