"""Honest hardware inventory and local compute probes."""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path

import numpy as np
import torch


class HardwareEngine:
    name = "hardware"
    version = "hardware-inventory-v1"

    def execute(self, operation: str, **kwargs):
        if operation == "inventory":
            memory_kib = None
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemTotal:"):
                        memory_kib = int(line.split()[1])
                        break
            except OSError:
                pass
            devices = {name: str(Path(name).exists()) for name in ("/dev/nvidia0", "/dev/kfd", "/dev/dri")}
            return {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
                "memory_kib": memory_kib,
                "device_nodes": devices,
                "torch_version": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
                "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
                "accelerator": "cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu_only",
            }
        if operation == "cpu_probe":
            size = int(kwargs.get("size", 128))
            if size < 1 or size > 1024:
                raise ValueError("probe size must be between 1 and 1024")
            rng = np.random.default_rng(42)
            left = rng.random((size, size), dtype=np.float64)
            right = rng.random((size, size), dtype=np.float64)
            started = time.perf_counter()
            result = left @ right
            elapsed = time.perf_counter() - started
            if not np.isfinite(result).all():
                raise RuntimeError("CPU probe produced non-finite values")
            return {"device": "cpu", "shape": list(result.shape), "elapsed_seconds": elapsed, "checksum": float(result.sum()), "finite": True}
        if operation == "accelerator_probe":
            if not torch.cuda.is_available() and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
                raise RuntimeError("no accelerator is exposed; accelerator execution was not performed")
            device = "cuda" if torch.cuda.is_available() else "mps"
            tensor = torch.ones((8, 8), device=device)
            started = time.perf_counter()
            result = tensor @ tensor
            elapsed = time.perf_counter() - started
            return {"device": device, "shape": list(result.shape), "elapsed_seconds": elapsed, "finite": bool(torch.isfinite(result).all().item())}
        raise ValueError(f"unsupported hardware operation: {operation}")
