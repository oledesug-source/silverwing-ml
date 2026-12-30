"""Small, explicit LoRA adapter for the SW-R06 external foundation.

The base model is always reconstructed from the hashed GGUF artifact.  Only
low-rank matrices are saved in an adapter checkpoint; no base weights are
overwritten and no adapter is represented as native Silverwing pretraining.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn
from torch.nn import functional as F

ADAPTER_FORMAT = "swr06-lora-v1"
DEFAULT_TARGETS = tuple(
    f"model.layers.{layer}.self_attn.{projection}"
    for layer in range(30)
    for projection in ("q_proj", "v_proj")
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _modules(model: nn.Module, targets: Iterable[str]) -> dict[str, nn.Module]:
    modules = dict(model.named_modules())
    missing = sorted(set(targets) - set(modules))
    if missing:
        raise ValueError(f"LoRA target modules are missing: {missing}")
    return {name: modules[name] for name in targets}


def apply_lora(
    model: nn.Module,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    targets: Iterable[str] = DEFAULT_TARGETS,
    seed: int = 20261230,
    initialize: bool = True,
) -> dict[str, Any]:
    """Attach trainable low-rank matrices without changing base parameters."""
    if rank < 1 or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    targets = tuple(targets)
    modules = _modules(model, targets)
    # Freeze the complete foundation first; only the explicitly attached
    # low-rank parameters are re-enabled below.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    for name, module in modules.items():
        if getattr(module, "_swr06_lora", False):
            continue
        if not isinstance(module, nn.Linear) or module.bias is not None:
            raise ValueError(f"LoRA target must be a bias-free Linear: {name}")
        base_params = list(module.parameters())
        for parameter in base_params:
            parameter.requires_grad_(False)
        a = torch.empty((rank, module.in_features), dtype=module.weight.dtype)
        if initialize:
            bound = 1.0 / math.sqrt(module.in_features)
            a.uniform_(-bound, bound, generator=generator)
        else:
            a.zero_()
        b = torch.zeros((module.out_features, rank), dtype=module.weight.dtype)
        module.lora_A = nn.Parameter(a)
        module.lora_B = nn.Parameter(b)
        module.lora_alpha = float(alpha)
        module.lora_rank = int(rank)
        module._swr06_lora = True
        base_forward = module.forward

        def forward(x: torch.Tensor, *, _base=base_forward, _module=module) -> torch.Tensor:
            update = F.linear(F.linear(x, _module.lora_A), _module.lora_B)
            return _base(x) + update * (_module.lora_alpha / _module.lora_rank)

        module.forward = forward
    for parameter in lora_parameters(model):
        parameter.requires_grad_(True)
    return {"rank": rank, "alpha": alpha, "targets": list(targets), "seed": seed}


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    values: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if getattr(module, "_swr06_lora", False):
            values[name + ".lora_A"] = module.lora_A.detach().cpu()
            values[name + ".lora_B"] = module.lora_B.detach().cpu()
    if not values:
        raise ValueError("model has no SW-R06 LoRA adapters")
    return values


def lora_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    for name, parameter in model.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            yield parameter


def save_adapter(
    path: str | Path,
    model: nn.Module,
    *,
    base_gguf_sha256: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": ADAPTER_FORMAT,
        "base_gguf_sha256": base_gguf_sha256,
        "config": config,
        "tensors": lora_state_dict(model),
    }
    torch.save(payload, path)
    return {"path": str(path), "sha256": file_sha256(path), "bytes": path.stat().st_size}


def load_adapter(
    model: nn.Module,
    path: str | Path,
    *,
    expected_base_sha256: str,
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != ADAPTER_FORMAT:
        raise ValueError("unsupported SW-R06 adapter format")
    if payload.get("base_gguf_sha256") != expected_base_sha256:
        raise ValueError("adapter base GGUF hash does not match the loaded foundation")
    config = payload["config"]
    apply_lora(
        model,
        rank=int(config["rank"]),
        alpha=float(config["alpha"]),
        targets=config["targets"],
        seed=int(config.get("seed", 20261230)),
        initialize=False,
    )
    state = lora_state_dict(model)
    modules = dict(model.named_modules())
    for name, value in payload["tensors"].items():
        if name not in state or state[name].shape != value.shape:
            raise ValueError(f"adapter tensor mismatch: {name}")
        module_name, parameter_name = name.rsplit(".", 1)
        parameter = getattr(modules[module_name], parameter_name)
        with torch.no_grad():
            parameter.copy_(value)
    return config


__all__ = [
    "ADAPTER_FORMAT", "DEFAULT_TARGETS", "apply_lora", "lora_state_dict",
    "lora_parameters", "save_adapter", "load_adapter", "file_sha256",
]
