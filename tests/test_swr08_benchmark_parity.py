"""SW-R08O: benchmark adapter parity between cached and reference decoding."""

from __future__ import annotations

from pathlib import Path

import torch

from benchmarks.models import SilverwingModel
from foundation.model import ModelConfig, build_model
from foundation.tokenizer import TokenizerV2
from foundation.training.checkpoint import save_checkpoint

MODEL_YAML = """\
model:
  model_name: silverwing-decoder-v2
  vocab_size: 260
  block_size: 32
  n_layer: 2
  n_head: 4
  n_kv_head: 2
  n_embd: 64
  mlp_hidden_size: 128
"""


def build_artifacts(tmp_path: Path) -> tuple[str, str, str]:
    torch.manual_seed(11)
    cfg_path = tmp_path / "model.yaml"
    cfg_path.write_text(MODEL_YAML, encoding="utf-8")
    cfg = ModelConfig.from_yaml(cfg_path)
    model = build_model(cfg)
    ckpt = save_checkpoint(
        tmp_path / "ckpt", step=1, model=model, optimizer=None, run_id="t", config_digest="c",
        tokenizer_hash="h", dataset_hash=None, git_commit="g", model_config_digest=cfg.digest(),
        filename="best.pt",
    )
    tok_dir = tmp_path / "tok"
    TokenizerV2(merges=[]).save(tok_dir)
    return str(ckpt), str(tok_dir), str(cfg_path)


def reference_complete(adapter: SilverwingModel, prompt: str, max_new: int) -> str:
    """The historical algorithm: full window re-encode and argmax at every step."""
    ids = adapter._tokenizer.encode(adapter._render(prompt))
    generated: list[int] = []
    with torch.no_grad():
        for _ in range(max_new):
            window = ids[-adapter._cfg.block_size:]
            logits = adapter._model(torch.tensor([window]))
            next_id = int(logits[0, -1].argmax())
            generated.append(next_id)
            ids = ids + [next_id]
            if next_id == adapter._eos_id:
                break
    n_special = len(adapter._tokenizer.special_ids)
    return adapter._tokenizer.decode([t for t in generated if t >= n_special]).strip()


def make_adapter(tmp_path: Path) -> SilverwingModel:
    ckpt, tok, cfg = build_artifacts(tmp_path)
    return SilverwingModel(ckpt, tokenizer_dir=tok, model_config=cfg, device="cpu")


def test_cached_completion_matches_reference(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    for prompt in ["hi", "hello world", "ab", "x"]:
        for max_new in [1, 4, 8]:
            if len(adapter._tokenizer.encode(prompt)) + max_new > adapter._cfg.block_size:
                continue
            assert adapter.complete(prompt, max_new_tokens=max_new) == reference_complete(
                adapter, prompt, max_new
            ), (prompt, max_new)


def test_overflowing_request_uses_legacy_window(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    prompt = "z" * 40  # longer than block_size=32
    assert adapter.complete(prompt, max_new_tokens=5) == reference_complete(adapter, prompt, 5)


def test_zero_new_tokens_returns_empty(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    assert adapter.complete("hello", max_new_tokens=0) == ""
