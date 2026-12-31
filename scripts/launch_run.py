"""Autonomous launcher: gate check, then run (only if the gate is OPEN), always recording the outcome.

Usage:
  python scripts/launch_run.py --config configs/sw10/qlora_sft.yaml --purpose "..." [--command "python ... "]

If the gate is CLOSED the run is recorded as refused and nothing is executed (exit code 2).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ledger import Run  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def gate(config: str) -> tuple[bool, list[str]]:
    r = subprocess.run([sys.executable, str(ROOT / "scripts/sw10_training_gate.py"), "--config", config],
                       capture_output=True, text=True, cwd=ROOT)
    if r.returncode not in (0, 2):  # 2 = closed by design; anything else is a gate error, still fail-closed
        return False, [f"GATE ERROR (exit {r.returncode}): " + (r.stderr or r.stdout).strip()[-300:]]
    reasons = [l.strip()[2:] for l in r.stdout.splitlines() if l.strip().startswith("- ")]
    if r.returncode == 0:
        return True, []
    if not reasons:
        reasons = [(r.stdout + r.stderr).strip()[:300] or f"gate exit {r.returncode}"]
    return False, reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--command", help="training command to run once the gate is OPEN")
    args = ap.parse_args()

    run = Run(args.config, args.purpose)
    is_open, reasons = gate(args.config)
    run.set_gate(is_open, reasons)
    if not is_open:
        print(f"REFUSED: gate closed for {args.config} ({run.run_id}): {'; '.join(reasons)}")
        return 2
    if not args.command:
        run.finish("gate_open_no_command")
        print("gate open; no --command given; nothing executed")
        return 0
    run.record["status"] = "running"
    run._save("started")
    log = run.dir / "stdout.log"
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.run(args.command, shell=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    run.finish("completed" if p.returncode == 0 else "failed", {"exit_code": p.returncode})
    print(f"{run.run_id}: {run.record['status']}")
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
