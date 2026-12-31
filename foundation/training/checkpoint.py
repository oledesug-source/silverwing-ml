"""Checkpoint save/load with a metadata manifest for reproducible runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Any

import torch


def capture_rng_state() -> dict[str, Any]:
    """Capture framework RNG state needed for an exact resumed run."""
    state: dict[str, Any] = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore state produced by :func:`capture_rng_state`."""
    if "torch" not in state:
        raise ValueError("checkpoint is missing torch RNG state")
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    checkpoint_dir: str | Path,
    *,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    run_id: str,
    config_digest: str,
    tokenizer_hash: str,
    dataset_hash: str | None,
    git_commit: str,
    model_config_digest: str | None = None,
    resume_config_digest: str | None = None,
    data_state: dict | None = None,
    rng_state: dict[str, Any] | None = None,
    best_eval_loss: float | None = None,
    eval_loss: float | None = None,
    filename: str | None = None,
    tokenizer_identity: dict | None = None,
) -> Path:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if filename is None:
        filename = f"step-{step:08d}.pt"
    path = checkpoint_dir / filename
    payload = {
        "run_id": run_id,
        "step": step,
        "config_digest": config_digest,
        "tokenizer_hash": tokenizer_hash,
        "tokenizer_identity": tokenizer_identity,
        "dataset_hash": dataset_hash,
        "git_commit": git_commit,
        "model_config_digest": model_config_digest,
        "resume_config_digest": resume_config_digest,
        "data_state": data_state,
        "rng_state": rng_state,
        "best_eval_loss": best_eval_loss,
        "eval_loss": eval_loss,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    # A checkpoint is either fully visible or not visible at all; this avoids
    # a power interruption leaving a valid-looking, truncated checkpoint.
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".tmp", prefix=f".{path.name}.", dir=checkpoint_dir, delete=False
        ) as temporary:
            temp_name = temporary.name
        torch.save(payload, temp_name)
        Path(temp_name).replace(path)
    finally:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
    return path


class CheckpointError(ValueError):
    """A checkpoint was rejected: unsafe payload, corrupt, or incompatible."""


def sha256_file(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_checkpoint_payload(ckpt: Any, model: torch.nn.Module) -> None:
    """Reject payloads that do not match the target architecture.

    Checks: dict schema, exact parameter-name set, tensor shapes, finite
    floating-point values, and the recorded model-config digest when present.
    """
    if not isinstance(ckpt, dict):
        raise CheckpointError("checkpoint payload must be a dictionary")
    state = ckpt.get("model_state")
    if not isinstance(state, dict) or not state:
        raise CheckpointError("checkpoint has no model_state")
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing:
        raise CheckpointError(f"checkpoint is missing tensors: {missing[:5]}")
    if unexpected:
        raise CheckpointError(f"checkpoint has unexpected tensors: {unexpected[:5]}")
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            raise CheckpointError(f"{name} is not a tensor")
        if tuple(tensor.shape) != tuple(expected[name].shape):
            raise CheckpointError(
                f"shape mismatch for {name}: checkpoint {tuple(tensor.shape)} "
                f"vs model {tuple(expected[name].shape)}"
            )
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise CheckpointError(f"non-finite values in {name}")
    recorded = ckpt.get("model_config_digest")
    cfg = getattr(model, "cfg", None)
    if recorded is not None and cfg is not None and recorded != cfg.digest():
        raise CheckpointError("architecture mismatch: model_config_digest differs")


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load a checkpoint with restricted deserialisation and validation.

    Uses ``torch.load(weights_only=True)``; there is no fallback to unrestricted
    pickle. When ``expected_sha256`` is given the file hash is checked before
    any deserialisation.
    """
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256.lower():
            raise CheckpointError(f"sha256 mismatch for {path.name}: {actual}")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:  # unpickling errors, truncation, disallowed globals
        raise CheckpointError(
            f"checkpoint rejected by restricted loader: {type(exc).__name__}: {exc}"
        ) from exc
    validate_checkpoint_payload(ckpt, model)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


def load_trusted_legacy_checkpoint(path: str | Path, *, trusted_artifact: bool) -> dict[str, Any]:
    """Unrestricted load for historical checkpoints from a trusted source only.

    Never used for externally supplied files. The caller must pass
    ``trusted_artifact=True`` explicitly; this is the only path that executes
    pickle-embedded code, and it exists for one-time conversion of artifacts
    produced by this repository.
    """
    if trusted_artifact is not True:
        raise CheckpointError("unrestricted loading requires trusted_artifact=True")
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def check_checkpoint_tokenizer(ckpt: Any, tokenizer: Any) -> None:
    """SW-R10A: refuse a checkpoint whose tokenizer identity differs from ``tokenizer``.

    Uses the full identity when recorded; otherwise the historical vocabulary
    hash, which implies legacy-boundary-v1.
    """
    from foundation.tokenizer.identity import TokenizerIdentityError, check_compatible

    if not isinstance(ckpt, dict):
        raise CheckpointError("checkpoint payload must be a dictionary")
    try:
        check_compatible(ckpt.get("tokenizer_identity"), ckpt.get("tokenizer_hash"), tokenizer)
    except TokenizerIdentityError as exc:
        raise CheckpointError(f"tokenizer incompatible: {exc}") from exc
