"""SW-R10.1 Task 4: bounded resource-feasibility run (experiment SW-R10.1-LM1).

This is NOT a reproduction of P0. It changes max_steps (LR schedule), save/eval frequency and
repo-clean checking, so it has a new identity. The model, data, tokenizer, seed, batch size, block
size and optimizer are the historical values. The shared training code is unchanged.

Measures, while training runs: process VmRSS / VmHWM and free disk, sampled every second.
Writes experiments/sw-r10/SW-R10.1-RECONSTRUCTION-RESULTS.json (via the caller) from the samples.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("PYTHONUNBUFFERED", "1")

from foundation.training.config import TrainConfig  # noqa: E402
from foundation.training.trainer import train  # noqa: E402

OUT = Path("/tmp/sw10/lm1")
SAMPLES = OUT / "rss-samples.jsonl"
MAX_STEPS = int(os.environ.get("LM1_STEPS", "30"))


def _status_kb(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    return -1


def sampler(stop: threading.Event, t0: float) -> None:
    with SAMPLES.open("a") as fh:
        while not stop.is_set():
            st = os.statvfs("/tmp")
            fh.write(json.dumps({"t": round(time.time() - t0, 1), "rss_mb": _status_kb("VmRSS") // 1024,
                                 "hwm_mb": _status_kb("VmHWM") // 1024,
                                 "disk_free_mb": st.f_bavail * st.f_frsize // (1024 * 1024)}) + "\n")
            fh.flush()
            stop.wait(1.0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SAMPLES.unlink(missing_ok=True)
    base = TrainConfig.from_yaml("configs/training.yaml")
    cfg = dataclasses.replace(
        base,
        corpus_dir="/tmp/sw10/corpus-historical-crlf",
        tokenizer_dir="experiments/tokenizer",
        checkpoint_dir=str(OUT / "ckpt"),
        max_steps=MAX_STEPS,
        save_steps=MAX_STEPS,
        eval_steps=0,
        log_steps=1,
        require_clean_repo=False,
        device="cpu",
    )
    t0 = time.time()
    stop = threading.Event()
    th = threading.Thread(target=sampler, args=(stop, t0), daemon=True)
    th.start()
    status, error = "completed", None
    try:
        def log(msg: str) -> None:
            print(msg, flush=True)
        report = train(cfg, log=log)
        meta = {"final_eval_loss": report.get("final_eval_loss"), "steps_done": report.get("steps_done")}
    except Exception as exc:  # record, do not hide
        status, error = "exception", f"{type(exc).__name__}: {exc}"
        meta = {}
    finally:
        stop.set()
        th.join(timeout=5)
    samples = [json.loads(l) for l in SAMPLES.read_text().splitlines() if l.strip()]
    result = {
        "experiment": "SW-R10.1-LM1",
        "identity_note": "bounded feasibility run; NOT a reproduction of P0 (max_steps, save/eval cadence and repo check differ)",
        "config": {"max_steps": MAX_STEPS, "save_steps": MAX_STEPS, "eval_steps": 0, "log_steps": 1,
                   "batch_size": cfg.batch_size, "grad_accum_steps": cfg.grad_accum_steps,
                   "block_size": cfg.block_size, "seed": cfg.seed, "lr": cfg.lr, "device": cfg.device,
                   "corpus": "historical-CRLF (staged, dataset_hash c0498780…)"},
        "status": status,
        "error": error,
        "wall_seconds": round(time.time() - t0, 1),
        "peak_rss_mb": max((s["rss_mb"] for s in samples), default=None),
        "peak_hwm_mb": max((s["hwm_mb"] for s in samples), default=None),
        "min_disk_free_mb": min((s["disk_free_mb"] for s in samples), default=None),
        "samples": len(samples),
        "meta": meta,
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "error", "wall_seconds", "peak_rss_mb",
                                             "peak_hwm_mb", "min_disk_free_mb")}), flush=True)


if __name__ == "__main__":
    main()
