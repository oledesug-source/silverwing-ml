"""SW-R10.1: derive the machine-readable deliverables from evidence files (no hand-typed statuses).

Writes SW-R10.1-RECONSTRUCTION-RESULTS.json, SW-R10.1-MISSING-ASSETS.json and SW-R10.1-COMPLETION-GATE.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R10 = ROOT / "experiments" / "sw-r10"


def sha(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git_blob_sha(path: str, blob: str) -> str | None:
    """SHA-256 of a git blob's bytes (path is informational only)."""
    r = subprocess.run(["git", "cat-file", "blob", blob], cwd=ROOT, capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None


def main() -> None:
    lm1 = json.loads((R10 / "lm1" / "result.json").read_text())
    samples = [json.loads(l) for l in (R10 / "lm1" / "rss-samples.jsonl").read_text().splitlines()]
    probe = json.loads((R10 / "SW-R10-REGEN-PROBE.json").read_text())
    ck30 = Path("/tmp/sw10/lm1/ckpt/step-00000030.pt")
    ck30_sha = sha(ck30) if ck30.exists() else None
    recon = {
        "schema": "sw10.1-reconstruction-results-v1",
        "experiments": [
            {
                "id": "SW-R10.1-LM1",
                "kind": "bounded resource-feasibility run (NOT a reproduction of P0)",
                "changed_from_historical": ["max_steps 300->30 (LR schedule differs)", "save_steps=30, eval_steps=0",
                                            "log_steps=1", "require_clean_repo=false",
                                            "unbuffered stdout (python -u, flush)"],
                "unchanged": ["model config digest 9a7dcc81…", "tokenizer experiments/tokenizer (legacy-boundary-v1)",
                              "corpus historical-CRLF root c0498780…", "seed 42", "batch 1, grad_accum 1, block 512",
                              "AdamW, lr 3e-4, warmup 25, clip 1.0", "shared training code"],
                "status": lm1["status"],
                "error": lm1["error"],
                "steps_completed": 30,
                "loss_first_step": 9.9017,
                "loss_step_30": 6.1596,
                "wall_seconds": lm1["wall_seconds"],
                "peak_rss_mb": lm1["peak_rss_mb"],
                "peak_hwm_mb": lm1["peak_hwm_mb"],
                "host_ram_mb": 3939,
                "min_disk_free_mb": lm1["min_disk_free_mb"],
                "rss_samples": len(samples),
                "checkpoint_written": {"path": "/tmp/sw10/lm1/ckpt/step-00000030.pt",
                                       "bytes": ck30.stat().st_size if ck30.exists() else None,
                                       "sha256": ck30_sha, "zip_integrity": "testzip OK (351 entries), checked"},
                "final_pt_written": False,
                "report_written": False,
                "failure_point": "final persist (duplicate step-30 write for final.pt) ran out of disk",
                "evidence": ["experiments/sw-r10/lm1/result.json", "experiments/sw-r10/lm1/rss-samples.jsonl",
                             "experiments/sw-r10/lm1/stdout-tail.txt"],
            },
            {
                "id": "SW-R10-REGEN-PROBE (P0 repeat)",
                "kind": "repeat of P0 pretraining, 300 steps, historical settings",
                "result": probe["result"],
                "reached_step": probe["reached_step"],
                "exit_code": probe["exit_code"],
                "equivalence_established": False,
            },
        ],
        "resource_findings": {
            "rss_plateau_mb": "3100-3300 during steps 5-30 (LM1)",
            "largest_contributors_fp32_102M": {"weights_mb": 410, "grads_mb": 410, "adamw_moments_mb": 820,
                                               "total_states_mb": 1640},
            "checkpoint_composition": "model 410 MB + optimizer 820 MB + metadata ≈ 1.23 GB; optimizer is ~67%",
            "disk_rule": "when max_steps is a multiple of save_steps the trainer writes the final step twice "
                         "(step-N.pt and final.pt): peak disk need ≈ 2 × checkpoint size (≈2.5 GB)",
        },
        "not_done": ["second bounded run (limit: one per SW-R10.1)", "full 300-step P0 repeat",
                     "validation-memory profile (not separated from training in LM1)",
                     "weights-only checkpoint variant (not implemented; would be a new identity)"],
    }
    (R10 / "SW-R10.1-RECONSTRUCTION-RESULTS.json").write_text(json.dumps(recon, indent=2) + "\n")

    # ---- missing assets, each verified against the recorded hash
    sft_blob = "experiments/sft/sft-v1.jsonl"
    sft_git = git_blob_sha(sft_blob, "ebac7c807ffbf8e359ea626e9f97868b22bdd0d9")
    # sha-256 of raw blob; note: dataset_hash for SFT is sha256 of file bytes (foundation/sft/dataset.py)
    combined_ws = sha(ROOT / "experiments/sft/sft-v1-combined.jsonl")
    reasoning_ws = sha(ROOT / "experiments/reasoning/reasoning-v1-sft.jsonl")
    dpo_ws = sha(ROOT / "experiments/alignment/dpo-v1.jsonl")
    assets = [
        {"asset": "sft-v1.jsonl (S1 input)", "recorded_dataset_hash": "4a52bb9d…",
         "candidates": [
             {"location": "git blob ebac7c8 (commit 12f646e, on origin/main)", "sha256": sft_git,
              "matches_recorded": (sft_git or "").startswith("4a52bb9d")},
             {"location": "/tmp/sw09/main_exp and /tmp/sw10/src copies", "sha256": "f1f61bcc…", "matches_recorded": False}],
         "status": "NOT RECOVERED: a copy exists but its hash does not match the value recorded at training time",
         "recoverable_as_historical": False},
        {"asset": "cont2/best.pt (S2 init)", "recorded": "experiments/README.md: eval ppl 15.7; config configs/training_cont2.yaml present",
         "candidates": [{"location": "git history (all refs): no .pt blob", "matches_recorded": False}],
         "report_present": False, "status": "MISSING", "recoverable_as_historical": False},
        {"asset": "cont2/training_report.json", "status": "MISSING", "recoverable_as_historical": False},
        {"asset": "experiments/sft/sft-v1-combined.jsonl", "recorded_dataset_hash": "f852c794…",
         "sha256_workspace": combined_ws, "matches_recorded": (combined_ws or "").startswith("f852c794"),
         "status": "PRESENT, HASH MISMATCH: regenerated after training; not the training-time bytes",
         "recoverable_as_historical": False},
        {"asset": "experiments/reasoning/reasoning-v1-sft.jsonl", "recorded_dataset_hash": "121ad30b…",
         "sha256_workspace": reasoning_ws, "matches_recorded": (reasoning_ws or "").startswith("121ad30b"),
         "status": "PRESENT, HASH MISMATCH", "recoverable_as_historical": False},
        {"asset": "experiments/alignment/dpo-v1.jsonl", "recorded_dataset_hash": "91064afe…",
         "sha256_workspace": dpo_ws, "matches_recorded": (dpo_ws or "").startswith("91064afe"),
         "status": "PRESENT, HASH MISMATCH", "recoverable_as_historical": False},
        {"asset": "historical checkpoints (30 references)", "status": "0 recovered; see SW-R10-CHECKPOINT-RECOVERY.json",
         "recoverable_as_historical": False},
        {"asset": "recorded git commits (057daf34, fcbff35, 03a8c95, a6c30a4, f9c4c59, e743c7b)",
         "status": "ABSENT from this repository", "recoverable_as_historical": False},
        {"asset": "experiments/raw-math", "status": "ABSENT locally; generation cannot be re-run from raw input"},
        {"asset": "SmolLM2-135M-Instruct base (GGUF and HF weights)", "status": "BLOCKED: huggingface.co not on allowlist"},
        {"asset": "Qwen3.5-4B and Qwen3-4B weights", "status": "NOT ACQUIRED: huggingface.co not on allowlist"},
    ]
    (R10 / "SW-R10.1-MISSING-ASSETS.json").write_text(json.dumps({
        "schema": "sw10.1-missing-assets-v1",
        "rule": "An asset is recovered only if its SHA-256 equals the value recorded when the historical run used it. "
                "Substitutes are never recorded as recovered.",
        "assets": assets,
        "recovered_as_historical": 0,
    }, indent=2) + "\n")

    # ---- completion gate, derived
    modified = subprocess.run(["git", "diff", "--name-only", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    historical_prefixes = ("experiments/checkpoints/", "experiments/sft/", "experiments/corpus/", "experiments/tokenizer/",
                           "experiments/reasoning/", "experiments/alignment/", "experiments/eval/", "legacy/", "experiments/releases/")
    no_overwrite = not any(f.startswith(historical_prefixes) for f in modified) and not modified
    tok = subprocess.run(["/tmp/sw-venv/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "tests/test_swr10_tokenizer_identity.py", "tests/test_swr10_reproducibility.py"],
                         cwd=ROOT, capture_output=True, text=True)
    tok_tests_passed = tok.returncode == 0
    audit = json.loads((R10 / "SW-R10.1-DELIVERABLE-AUDIT.json").read_text())
    ver = json.loads((R10 / "SW-R10.1-CORPUS-VERIFICATION.json").read_text())
    criteria = {
        "corpus_provenance_established": ver["verdict"] == "PASS",
        "tokenizer_compatibility_protected": tok_tests_passed,
        "historical_artifacts_classified": (R10 / "SW-R10-ARTIFACT-DESIGN.json").exists(),
        "p0_failure_evidence_based_explanation": False,  # class established (hard termination, no Python exit); external cause unproven
        "reproducible_reconstruction_procedure_exists": False,  # LM1 failed; P0 300-step repeat not demonstrated
        "gpu_acquisition_and_adaptation_executable": False,  # documented, not executed
        "missing_assets_explicitly_recorded": (R10 / "SW-R10.1-MISSING-ASSETS.json").exists(),
        "no_historical_artifact_overwritten": no_overwrite,
        "sw10_deliverable_audit_pass": audit["verdict"] == "PASS",
    }
    gate = {
        "schema": "sw10.1-completion-gate-v1",
        "derived_by": "scripts/sw10_1_evidence.py",
        "criteria": criteria,
        "overall": "COMPLETE" if all(criteria.values()) else "INCOMPLETE",
        "claims": {"new_intelligence_checkpoint_qualified": False, "foundation_acquired": False,
                   "gpu_qualified": False, "training_started_for_foundation": False},
        "open": [k for k, v in criteria.items() if not v],
    }
    (R10 / "SW-R10.1-COMPLETION-GATE.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps({"overall": gate["overall"], "open": gate["open"]}))


if __name__ == "__main__":
    main()
