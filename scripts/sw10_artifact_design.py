"""SW-R10: design the missing historical artifacts from their recorded lineage.

Reads the recovery catalogue and the historical training reports, and writes
experiments/sw-r10/SW-R10-ARTIFACT-DESIGN.json (+ .md). It fabricates nothing: each
artifact gets a status, its recorded inputs, a regeneration recipe where one exists,
and explicit acceptance criteria. A regenerated file never takes the historical name
or hash.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R10 = ROOT / "experiments" / "sw-r10"
CAT = json.loads((R10 / "SW-R10-CHECKPOINT-RECOVERY.json").read_text(encoding="utf-8"))
CORPUS_ROOT_CRLF = "c049878033198f7197376e8de93ef94e41a3563e0a53ba4afe8db88efc936445"
TOKENIZER_VOCAB = "22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e"
MODEL_CFG_DIGEST = "9a7dcc81dcba04cce6079ebd088b649b9e7ff9298bf5a857b01843e938dddd56"

# Lineage nodes: keyed by catalogue path. Values come from the recorded reports.
LINEAGE = {
    "experiments/checkpoints/best.pt": dict(node="P0 pretrain", report="experiments/checkpoints/training_report.json",
        init=None, dataset="corpus historical-CRLF", recipe="scripts/train.py + configs/training.yaml (seed 42, max_steps 300, CPU)",
        feasibility="CPU-feasible (≈36 min recorded)"),
    "experiments/checkpoints/final.pt": dict(node="P0 pretrain", report="experiments/checkpoints/training_report.json",
        init=None, dataset="corpus historical-CRLF", recipe="as P0 pretrain", feasibility="CPU-feasible (≈36 min recorded)"),
    "experiments/checkpoints/trained-300/best.pt": dict(node="P0' pretrain (300 steps, older alias)", report=None,
        init=None, dataset="unknown (no report)", recipe="unknown: no report names this directory",
        feasibility="BLOCKED: no report; identity to P0 unresolved"),
    "experiments/checkpoints/trained-300/final.pt": dict(node="P0' pretrain (300 steps, older alias)", report=None,
        init=None, dataset="unknown (no report)", recipe="unknown", feasibility="BLOCKED: no report"),
    "experiments/checkpoints/cont/best.pt": dict(node="C1 continued pretraining", report="experiments/checkpoints/cont/training_report.json",
        init="P0 best.pt", dataset="corpus historical-CRLF", recipe="scripts/train.py --init-from P0 best.pt, max_steps 1000",
        feasibility="CPU, ≈2.5 h recorded; needs P0 first"),
    "experiments/checkpoints/cont/final.pt": dict(node="C1 continued pretraining", report="experiments/checkpoints/cont/training_report.json",
        init="P0 best.pt", dataset="corpus historical-CRLF", recipe="as C1", feasibility="CPU, ≈2.5 h; needs P0"),
    "experiments/checkpoints/sft/best.pt": dict(node="S1 SFT (sft-v1)", report="experiments/checkpoints/sft/sft_report.json",
        init="C1 best.pt", dataset="experiments/sft/sft-v1.jsonl", recipe="scripts/train_sft.py, max_steps 200, lr 1e-4",
        feasibility="BLOCKED: input dataset sft-v1.jsonl absent from workspace"),
    "experiments/checkpoints/sft/final.pt": dict(node="S1 SFT (sft-v1)", report="experiments/checkpoints/sft/sft_report.json",
        init="C1 best.pt", dataset="experiments/sft/sft-v1.jsonl", recipe="as S1", feasibility="BLOCKED: sft-v1.jsonl absent"),
    "experiments/checkpoints/sft-combined/best.pt": dict(node="S2 SFT combined", report="experiments/checkpoints/sft-combined/sft_report.json",
        init="cont2/best.pt (NO report, NO catalogue entry)", dataset="experiments/sft/sft-v1-combined.jsonl (present)",
        recipe="scripts/train_sft.py, max_steps 300", feasibility="BLOCKED: init checkpoint cont2 has no lineage record"),
    "experiments/checkpoints/sft-combined/final.pt": dict(node="S2 SFT combined", report="experiments/checkpoints/sft-combined/sft_report.json",
        init="cont2/best.pt (missing)", dataset="sft-v1-combined.jsonl", recipe="as S2", feasibility="BLOCKED: cont2 missing"),
    "experiments/checkpoints/sft-reasoning/best.pt": dict(node="R1 reasoning SFT", report="experiments/checkpoints/sft-reasoning/sft_report.json",
        init="C1 best.pt", dataset="experiments/reasoning/reasoning-v1-sft.jsonl (present)",
        recipe="scripts/train_sft.py, max_steps 200, lr 1e-4", feasibility="CPU, ≈23 min recorded; needs C1"),
    "experiments/checkpoints/sft-reasoning/final.pt": dict(node="R1 reasoning SFT", report="experiments/checkpoints/sft-reasoning/sft_report.json",
        init="C1 best.pt", dataset="reasoning-v1-sft.jsonl (present)", recipe="as R1", feasibility="CPU, ≈23 min; needs C1"),
    "experiments/checkpoints/alignment/best.pt": dict(node="A1 DPO alignment", report="experiments/checkpoints/alignment/alignment_report.json",
        init="P0 best.pt", dataset="experiments/alignment/dpo-v1.jsonl (present)", recipe="scripts/train_alignment.py, max_steps 10",
        feasibility="CPU, ≈4.5 min recorded; needs P0"),
    "experiments/checkpoints/alignment/final.pt": dict(node="A1 DPO alignment", report="experiments/checkpoints/alignment/alignment_report.json",
        init="P0 best.pt", dataset="dpo-v1.jsonl (present)", recipe="as A1", feasibility="CPU, ≈4.5 min; needs P0"),
    "models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf": dict(node="external base (SmolLM2-135M-Instruct)", report=None,
        init=None, dataset="n/a", recipe="download from upstream, verify hash", feasibility="BLOCKED: huggingface.co not in sandbox allowlist"),
    "experiments/checkpoints/swr06-smollm2-lora-run1/adapter.pt": dict(node="SW-R06 LoRA on SmolLM2", report="experiments/eval/swr06-adapted-training-report.json",
        init="SmolLM2-135M-Instruct (external)", dataset="see SW-R06 report", recipe="SW-R06 LoRA script (see report)",
        feasibility="BLOCKED: external base missing"),
    "experiments/checkpoints/swr02-initial/initial.pt": dict(node="SW-R02 initialisation", report=None, init=None,
        dataset="unknown", recipe="unknown: no report or config", feasibility="BLOCKED: no definition in repo"),
    "experiments/checkpoints/quickstart/best.pt": dict(node="quickstart (corpus-quickstart)", report=None, init=None,
        dataset="corpus-quickstart (QUARANTINED)", recipe="none", feasibility="NOT REGENERABLE: licence-quarantined data"),
    "experiments/checkpoints/swr02-native/best.pt": dict(node="SW-R02 native", report=None, init=None, dataset="unknown",
        recipe="unknown", feasibility="BLOCKED: no report or config in repo"),
    "experiments/checkpoints/comprehensive-sft/best.pt": dict(node="comprehensive SFT", report=None, init=None,
        dataset="unknown", recipe="unknown: no config in repo", feasibility="BLOCKED: no definition in repo"),
}
# Entries whose path is not in LINEAGE get a generic designation below.


def _sha(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _report(path: str | None) -> dict:
    if not path:
        return {}
    p = ROOT / path
    if not p.exists():
        return {"report_present": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    keys = ["git_commit", "run_id", "dataset_hash", "tokenizer_hash", "model_config_digest", "max_steps", "steps_done",
            "final_eval_loss", "elapsed_seconds", "init_from", "device", "torch", "python"]
    out = {k: d[k] for k in keys if k in d}
    out["report_present"] = True
    cfg_key = next((k for k in ("train_config", "sft_config", "alignment_config") if k in d), None)
    if cfg_key:
        out["config_version"] = d[cfg_key].get("version")
    return out


def _designation(e: dict) -> dict:
    lin = LINEAGE.get(e["original_path"])
    if lin is None:  # a sibling in the same run directory shares its lineage (best.pt <-> final.pt)
        d = str(Path(e["original_path"]).parent)
        sibling = next((v for k, v in LINEAGE.items() if str(Path(k).parent) == d), None)
        if sibling is not None:
            return sibling
    if lin is None:
        lin = dict(node="no definition in repo", report=None, init=None, dataset="unknown", recipe="none",
                   feasibility="BLOCKED: no report or config in repo")
    return lin


def build() -> dict:
    artifacts = []
    seen = set()
    for e in CAT["entries"]:
        path = e["original_path"]
        if e.get("duplicate_reference_of"):
            artifacts.append({"catalogue_id": e["catalogue_id"], "path": path, "status": "DUPLICATE",
                              "same_file_as": e["duplicate_reference_of"]})
            continue
        if path in seen:
            continue
        seen.add(path)
        lin = _designation(e)
        is_smoke = str(e.get("recovery_status", "")).startswith("SYNTHETIC")
        rep = _report(lin["report"])
        if is_smoke:
            status = "EXCLUDED: synthetic test-only; never substitute"
        elif lin["feasibility"].startswith("NOT REGENERABLE"):
            status = "NOT REGENERABLE"
        elif lin["feasibility"].startswith("BLOCKED"):
            status = "BLOCKED"
        else:
            status = "REGENERABLE (CPU) — not yet regenerated"
        artifacts.append({
            "catalogue_id": e["catalogue_id"],
            "path": path,
            "node": lin["node"],
            "init_from": lin["init"],
            "input_dataset": lin["dataset"],
            "recorded_report": lin["report"],
            "recorded": rep,
            "historical_sha256_pinned": e.get("expected_sha256") is not None,
            "expected_sha256": e.get("expected_sha256"),
            "recipe": lin["recipe"],
            "feasibility": lin["feasibility"],
            "status": status,
            "acceptance": [
                "input corpus root == " + CORPUS_ROOT_CRLF[:12] + "… (historical-CRLF rendering)",
                "tokenizer vocab digest == " + TOKENIZER_VOCAB[:12] + "… and encoding legacy-boundary-v1",
                "model config digest == " + MODEL_CFG_DIGEST[:12] + "…",
                "final_eval_loss equals the recorded value within 1e-4 (CPU, same seed)",
                "output saved under a NEW name with its own sha256; never the historical name or hash",
            ],
            "present_locally": _sha(ROOT / path) is not None,
        })
    return {
        "schema": "sw10-artifact-design-v1",
        "purpose": "Design of the missing historical artifacts from recorded lineage. Nothing here is a weight.",
        "source_catalogue": "experiments/sw-r10/SW-R10-CHECKPOINT-RECOVERY.json",
        "lineage": ["P0 pretrain", "C1 cont (from P0)", "S1 sft-v1 (from C1; input missing)",
                    "S2 sft-combined (from cont2: MISSING)", "R1 reasoning (from C1)", "A1 DPO (from P0)"],
        "blockers": [
            "cont2/best.pt has no report and no catalogue entry (blocks S2)",
            "experiments/sft/sft-v1.jsonl absent (blocks S1)",
            "huggingface.co unreachable: SmolLM2 base and Qwen foundation weights cannot be fetched",
            "recorded git commits (057daf34, fcbff35, 03a8c95, a6c30a4, f9c4c59, e743c7b) are absent from this repository, so historical code cannot be checked out",
            "no CUDA GPU; CPU reproduction is the only available route",
        ],
        "summary": {
            "entries": len(artifacts),
            "regenerable_cpu": sum(a.get("status", "").startswith("REGENERABLE") for a in artifacts),
            "blocked": sum(a.get("status") == "BLOCKED" for a in artifacts),
            "not_regenerable": sum(a.get("status") == "NOT REGENERABLE" for a in artifacts),
            "excluded_synthetic": sum(a.get("status", "").startswith("EXCLUDED") for a in artifacts),
            "duplicates": sum(a.get("status") == "DUPLICATE" for a in artifacts),
        },
        "artifacts": artifacts,
    }


def main() -> None:
    doc = build()
    (R10 / "SW-R10-ARTIFACT-DESIGN.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(doc["summary"]))


if __name__ == "__main__":
    main()
