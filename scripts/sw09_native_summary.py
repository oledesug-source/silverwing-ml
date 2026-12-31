"""SW-R09E: compose the native requalification summary from harness outputs.

Reads experiments/sw-r09/native/*.json (one per candidate, written by
scripts/sw09_requalify.py), the random-init control report, and the inventory;
writes experiments/sw-r09/SW-R09-NATIVE-REQUALIFICATION.json. Historical numbers
are copied with their source refs and are NOT reproduced results.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments/sw-r09"

HISTORICAL = [
    {"candidate": "102M trained-300 (best.pt)", "source": "experiments/eval/swr04-trained300-best-native_only-final.json (origin/arena/052e533b)",
     "held_out_n": 17, "held_out_correct": 0, "scorer": "swr04-exact-held-out-scorer-v2", "reproduced": False},
    {"candidate": "102M trained-300 (final.pt)", "source": "experiments/eval/swr04-trained300-final-native_only-final.json",
     "held_out_n": 17, "held_out_correct": 0, "scorer": "swr04-exact-held-out-scorer-v2", "reproduced": False},
    {"candidate": "SW-R02 2.39M compact (final.pt)", "source": "experiments/eval/swr04-swr02-final-native_only-final.json",
     "held_out_n": 17, "held_out_correct": 0, "scorer": "swr04-exact-held-out-scorer-v2", "reproduced": False,
     "note": "SW-R02 initial weights were newly initialised, not recovered historical weights (initial.json)."},
    {"candidate": "SW-R03 native (final.pt)", "source": "experiments/eval/swr04-swr03-final-native_only-final.json",
     "held_out_n": 17, "held_out_correct": 0, "scorer": "swr04-exact-held-out-scorer-v2", "reproduced": False},
    {"candidate": "SmolLM2-135M base GGUF (external)", "source": "experiments/eval/swr06-gguf-base-general.json",
     "general_n": 125, "general_correct": 13, "math_n": 550, "math_correct": 0, "scorer": "swr05-protocol-v1", "reproduced": False},
    {"candidate": "SmolLM2-135M base + LoRA adapter (SW-R06)", "source": "experiments/eval/swr06-adapted-general.json; swr06-adapted-math.json",
     "general_n": 125, "general_correct": 23, "math_n": 550, "math_correct": 0, "scorer": "swr05-protocol-v1", "reproduced": False,
     "note": "SW-R06 integrity report: capability_qualified = false."},
    {"candidate": "Qwen3.5-4B (SW-R07)", "source": "experiments/eval/swr07-foundation-acquisition.json; swr07-verification-result.json",
     "status": "not acquired (download_requested=false); capability_verified=false", "reproduced": False},
]


def main() -> int:
    candidates = []
    for path in sorted((OUT / "native").glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        cand = rec.get("candidate", {})
        candidates.append({"candidate": rec.get("label"), "record": str(path.relative_to(ROOT)), "status": cand.get("status"),
                           "reason": cand.get("reason"), "expected_sha256": cand.get("expected_sha256"),
                           "items_evaluated": cand.get("items_evaluated", 0)})
    control = json.loads((OUT / "SW-R09-CONTROL-RANDOM-INIT-REQUALIFICATION.json").read_text(encoding="utf-8"))
    summary = {
        "schema_version": "sw-r09-native-requalification-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_release": "sw09-native-v1",
        "scorer": "sw09-scorer-v1 (strict; new release; not comparable with historical scorers)",
        "benchmark_items": {"source": "preserved SW-R05 items (origin/arena/052e533b benchmarks/swr05)",
                            "general": 125, "math": 550, "regression": 49, "tool_excluded_native_only": 18},
        "status": "BLOCKED: no recoverable native or external checkpoint weights in this environment",
        "candidates_evaluated": 0,
        "candidates_blocked": len(candidates),
        "candidates": candidates,
        "harness_validation_control": {
            "label": control["candidate"]["label"] if "label" in control["candidate"] else control.get("label"),
            "weights": "seeded random initialisation of configs/model.yaml (102,255,360 parameters)",
            "items": control["candidate"]["items_evaluated"],
            "overall_accuracy": control["candidate"]["overall_accuracy"],
            "interpretation": "Scorer floor: a random model scores 0. Demonstrates the harness runs end to end; says nothing about any Silverwing capability.",
            "record": "experiments/sw-r09/SW-R09-CONTROL-RANDOM-INIT-REQUALIFICATION.json",
        },
        "historical_reference_not_reproduced": HISTORICAL,
        "qualification_levels": {"checkpoint_weights": "Q0 (missing)", "language": "Q0", "mathematics": "Q0",
                                 "scientific_reasoning": "Q0", "programming": "Q0", "general_reasoning": "Q0", "tool_use": "Q0"},
    }
    (OUT / "SW-R09-NATIVE-REQUALIFICATION.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("candidates blocked:", len(candidates), "| control overall accuracy:", control["candidate"]["overall_accuracy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
