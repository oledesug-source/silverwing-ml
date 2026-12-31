"""SW-R08F: secure checkpoint loading.

Malicious payloads write a marker file through ``os.system`` if they are ever
executed; the tests assert that the marker never appears.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

import foundation.training.checkpoint as ckpt_mod
from foundation.model import ModelConfig, build_model
from foundation.training.checkpoint import (
    CheckpointError,
    load_checkpoint,
    load_trusted_legacy_checkpoint,
    save_checkpoint,
    sha256_file,
)


def tiny_cfg(**over) -> ModelConfig:
    base = {
        "vocab_size": 260,
        "block_size": 32,
        "n_layer": 2,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 64,
        "mlp_hidden_size": 128,
    }
    base.update(over)
    return ModelConfig.from_dict(base)


@pytest.fixture()
def valid_ckpt(tmp_path: Path) -> Path:
    cfg = tiny_cfg()
    torch.manual_seed(0)
    model = build_model(cfg)
    return save_checkpoint(
        tmp_path,
        step=1,
        model=model,
        optimizer=None,
        run_id="t",
        config_digest="c",
        tokenizer_hash="h",
        dataset_hash=None,
        git_commit="g",
        model_config_digest=cfg.digest(),
        filename="valid.pt",
    )


def _raw_payload(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _write(payload, path: Path) -> Path:
    torch.save(payload, path)
    return path


def test_valid_checkpoint_loads_and_hash_pin_verifies(valid_ckpt: Path) -> None:
    model = build_model(tiny_cfg())
    digest = sha256_file(valid_ckpt)
    load_checkpoint(valid_ckpt, model, expected_sha256=digest)


def test_hash_pin_mismatch_is_rejected_before_deserialisation(valid_ckpt: Path, monkeypatch) -> None:
    calls = {"n": 0}
    real = torch.load

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(ckpt_mod.torch, "load", spy)
    with pytest.raises(CheckpointError, match="sha256 mismatch"):
        load_checkpoint(valid_ckpt, build_model(tiny_cfg()), expected_sha256="0" * 64)
    assert calls["n"] == 0


def test_loader_always_requests_weights_only(valid_ckpt: Path, monkeypatch) -> None:
    seen = []
    real = torch.load

    def spy(*a, **k):
        seen.append(k.get("weights_only"))
        return real(*a, **k)

    monkeypatch.setattr(ckpt_mod.torch, "load", spy)
    load_checkpoint(valid_ckpt, build_model(tiny_cfg()))
    assert seen == [True]


def test_corrupted_file_is_rejected(valid_ckpt: Path, tmp_path: Path) -> None:
    data = valid_ckpt.read_bytes()
    bad = tmp_path / "truncated.pt"
    bad.write_bytes(data[: len(data) // 3])
    with pytest.raises(CheckpointError):
        load_checkpoint(bad, build_model(tiny_cfg()))


def test_random_bytes_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "garbage.pt"
    bad.write_bytes(os.urandom(256))
    with pytest.raises(CheckpointError):
        load_checkpoint(bad, build_model(tiny_cfg()))


def test_missing_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "absent.pt", build_model(tiny_cfg()))


def test_missing_tensor_rejected(valid_ckpt: Path, tmp_path: Path) -> None:
    payload = _raw_payload(valid_ckpt)
    key = sorted(payload["model_state"])[0]
    del payload["model_state"][key]
    with pytest.raises(CheckpointError, match="missing tensors"):
        load_checkpoint(_write(payload, tmp_path / "m.pt"), build_model(tiny_cfg()))


def test_unexpected_tensor_rejected(valid_ckpt: Path, tmp_path: Path) -> None:
    payload = _raw_payload(valid_ckpt)
    payload["model_state"]["injected.weight"] = torch.zeros(2)
    with pytest.raises(CheckpointError, match="unexpected tensors"):
        load_checkpoint(_write(payload, tmp_path / "u.pt"), build_model(tiny_cfg()))


def test_invalid_shape_rejected(valid_ckpt: Path, tmp_path: Path) -> None:
    payload = _raw_payload(valid_ckpt)
    key = next(k for k in payload["model_state"] if k.endswith("o_proj.weight"))
    payload["model_state"][key] = payload["model_state"][key][:, :-1].contiguous()
    with pytest.raises(CheckpointError, match="shape mismatch"):
        load_checkpoint(_write(payload, tmp_path / "s.pt"), build_model(tiny_cfg()))


def test_wrong_architecture_rejected(valid_ckpt: Path) -> None:
    other = build_model(tiny_cfg(n_layer=3))
    with pytest.raises(CheckpointError):
        load_checkpoint(valid_ckpt, other)


def test_recorded_architecture_digest_mismatch_rejected(valid_ckpt: Path, tmp_path: Path) -> None:
    payload = _raw_payload(valid_ckpt)
    payload["model_config_digest"] = "f" * 64
    with pytest.raises(CheckpointError, match="architecture mismatch"):
        load_checkpoint(_write(payload, tmp_path / "d.pt"), build_model(tiny_cfg()))


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_parameters_rejected(valid_ckpt: Path, tmp_path: Path, bad_value: float) -> None:
    payload = _raw_payload(valid_ckpt)
    key = next(k for k in payload["model_state"] if "w1" in k)
    payload["model_state"][key] = payload["model_state"][key].clone()
    payload["model_state"][key].view(-1)[0] = bad_value
    with pytest.raises(CheckpointError, match="non-finite"):
        load_checkpoint(_write(payload, tmp_path / "n.pt"), build_model(tiny_cfg()))


def test_non_dict_payload_rejected(tmp_path: Path) -> None:
    path = _write(torch.zeros(3), tmp_path / "tensor_only.pt")
    with pytest.raises(CheckpointError, match="dictionary"):
        load_checkpoint(path, build_model(tiny_cfg()))


def test_payload_without_model_state_rejected(tmp_path: Path) -> None:
    path = _write({"step": 1}, tmp_path / "no_state.pt")
    with pytest.raises(CheckpointError, match="model_state"):
        load_checkpoint(path, build_model(tiny_cfg()))


def test_malicious_pickle_is_rejected_without_execution(tmp_path: Path) -> None:
    marker = tmp_path / "PWNED"

    class Exploit:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    path = tmp_path / "evil.pt"
    torch.save({"model_state": {"x": Exploit()}}, path)
    with pytest.raises(CheckpointError, match="rejected by restricted loader"):
        load_checkpoint(path, build_model(tiny_cfg()))
    assert not marker.exists(), "malicious payload was executed"


def test_malicious_pickle_with_open_call_is_rejected(tmp_path: Path) -> None:
    marker = tmp_path / "PWNED2"

    class Exploit2:
        def __reduce__(self):
            return (Path(marker).touch, ())

    path = tmp_path / "evil2.pt"
    torch.save(Exploit2(), path)
    with pytest.raises(CheckpointError):
        load_checkpoint(path, build_model(tiny_cfg()))
    assert not marker.exists()


def test_trusted_legacy_loader_requires_explicit_flag(valid_ckpt: Path) -> None:
    with pytest.raises(CheckpointError):
        load_trusted_legacy_checkpoint(valid_ckpt, trusted_artifact=False)
    with pytest.raises(CheckpointError):
        load_trusted_legacy_checkpoint(valid_ckpt, trusted_artifact=1)  # type: ignore[arg-type]
    loaded = load_trusted_legacy_checkpoint(valid_ckpt, trusted_artifact=True)
    assert "model_state" in loaded


def test_external_load_stays_restricted(tmp_path: Path) -> None:
    """Restricted loading remains the default for load_checkpoint."""
    class Exploit:
        def __reduce__(self):
            return (os.system, ("true",))

    path = tmp_path / "ext.pt"
    torch.save({"model_state": Exploit()}, path)
    with pytest.raises(CheckpointError):
        load_checkpoint(path, build_model(tiny_cfg()))
