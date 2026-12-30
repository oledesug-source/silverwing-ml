#!/usr/bin/env python3
"""Execute and record SW-R02 CPU/accelerator hardware qualification."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from silverwing_platform.hardware import HardwareEngine


def main() -> int:
    engine = HardwareEngine()
    inventory = engine.execute("inventory")
    cpu = engine.execute("cpu_probe", size=128)
    try:
        accelerator = engine.execute("accelerator_probe")
        accelerator_status = "executed"
        accelerator_error = None
    except Exception as exc:
        accelerator = None
        accelerator_status = "externally_constrained"
        accelerator_error = f"{type(exc).__name__}: {exc}"
    report = {
        "schema_version": "swr02-hardware-evidence-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inventory": inventory,
        "cpu_probe": cpu,
        "accelerator_probe": accelerator,
        "accelerator_status": accelerator_status,
        "accelerator_error": accelerator_error,
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
        "rocm_smi_available": shutil.which("rocm-smi") is not None,
        "qualification": {
            "cpu": "qualified_bounded" if cpu.get("finite") else "failed",
            "accelerator": "externally_constrained" if accelerator is None else "executed_not_production_qualified",
            "overall": "partially_qualified_cpu_only" if accelerator is None else "partially_qualified_accelerator_not_production_qualified",
        },
        "telemetry_policy": "Only values returned by the local inventory/probes are recorded; no GPU or accelerator telemetry is inferred.",
    }
    path = ROOT / "experiments/eval/swr02-hardware.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
