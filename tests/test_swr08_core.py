"""SW-R08C / SW-R08D / SW-R08E: core inference correctness regression tests.

* KV-cache causality: cached execution with arbitrary chunk boundaries must
  match full-sequence logits. Tolerance: float32 forward pass on CPU; the
  two computation orders differ only by rounding, so ``atol=1e-5`` is used
  (observed drift is ~1e-7; the pre-fix defect was ~1e-1).
* Batched generation: greedy token IDs must be identical across single,
  equal-length batch, mixed-length batch, padding-token prompts and batch
  sizes.
* Context protection: exact boundary, one-over boundary, zero and negative
  generation lengths, single and batch paths.
"""

from __future__ import annotations

import random

import pytest
import torch
from torch import nn

from foundation.inference.generator import (
    ContextLengthError,
    Generator,
    validate_generation_request,
)
from foundation.model import ModelConfig, build_model
from foundation.tokenizer import TokenizerV2

LOGIT_ATOL = 1e-5
BLOCK = 32


def tiny_config(**overrides) -> ModelConfig:
    base = {
        "vocab_size": 260,
        "block_size": BLOCK,
        "n_layer": 2,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 64,
        "mlp_hidden_size": 128,
    }
    base.update(overrides)
    return ModelConfig.from_dict(base)


def tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    model = build_model(tiny_config())
    model.eval()
    return model


def tokenizer() -> TokenizerV2:
    return TokenizerV2(merges=[])


# --------------------------------------------------------------------------- #
# SW-R08D — KV-cache causality
# --------------------------------------------------------------------------- #


def _cached_logits(model, ids: torch.Tensor, chunks: list[int]) -> torch.Tensor:
    outs = []
    past = None
    pos = 0
    for size in chunks:
        chunk = ids[:, pos : pos + size]
        logits, past = model(chunk, use_cache=True, past_key_values=past)
        outs.append(logits)
        pos += size
    assert pos == ids.size(1)
    return torch.cat(outs, dim=1)


@pytest.mark.parametrize(
    "chunks",
    [
        [1] * 8,            # one-token decoding
        [2, 2, 2, 2],       # two-token chunks
        [4, 4],             # four-token chunks
        [1, 3, 2, 2],       # irregular boundaries
        [5, 1, 1, 1],       # large prefill then single steps
        [8],                # whole sequence in one call with cache path
    ],
)
def test_cached_chunks_match_full_forward(chunks: list[int]) -> None:
    model = tiny_model(seed=1)
    ids = torch.randint(4, 260, (1, sum(chunks)), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        full = model(ids)
        cached = _cached_logits(model, ids, chunks)
    assert torch.allclose(full, cached, atol=LOGIT_ATOL), (chunks, (full - cached).abs().max().item())


@pytest.mark.parametrize("length", [3, 8, 20, BLOCK])
def test_cached_matches_full_across_lengths(length: int) -> None:
    model = tiny_model(seed=2)
    g = torch.Generator().manual_seed(length)
    ids = torch.randint(4, 260, (2, length), generator=g)
    chunks = []
    remaining = length
    rng = random.Random(length)
    while remaining:
        step = min(remaining, rng.randint(1, 4))
        chunks.append(step)
        remaining -= step
    with torch.no_grad():
        full = model(ids)
        cached = _cached_logits(model, ids, chunks)
    assert torch.allclose(full, cached, atol=LOGIT_ATOL)


def test_multi_token_chunk_is_causal_within_chunk() -> None:
    """Regression for SW-R08D: a 2-token chunk must not see its own future token."""
    model = tiny_model(seed=4)
    ids = torch.tensor([[5, 10, 15, 8, 3, 7]])
    with torch.no_grad():
        prefix_logits, past = model(ids[:, :4], use_cache=True)
        chunk_logits, _ = model(ids[:, 4:6], use_cache=True, past_key_values=past)
        full = model(ids)
        # Changing the last token of the chunk must not change earlier chunk logits.
        perturbed = ids.clone()
        perturbed[0, 5] = 200
        _, past2 = model(perturbed[:, :4], use_cache=True)
        chunk2, _ = model(perturbed[:, 4:6], use_cache=True, past_key_values=past2)
    assert torch.allclose(chunk_logits[:, 0], full[:, 4], atol=LOGIT_ATOL)
    assert torch.allclose(chunk_logits[:, 0], chunk2[:, 0], atol=LOGIT_ATOL)
    assert torch.allclose(prefix_logits, full[:, :4], atol=LOGIT_ATOL)


def test_hidden_states_with_cache_is_rejected() -> None:
    model = tiny_model()
    with pytest.raises(ValueError):
        model(torch.tensor([[1, 2]]), hidden_states=True, use_cache=True)


# --------------------------------------------------------------------------- #
# SW-R08C — batched generation parity
# --------------------------------------------------------------------------- #


class _EosOnHiddenSign(nn.Module):
    """Wrap lm_head so EOS is strongly favoured for some hidden states.

    Makes generation lengths differ between rows and exercises early EOS
    deterministically, without relying on the random model producing EOS.
    """

    def __init__(self, linear: nn.Linear, eos: int) -> None:
        super().__init__()
        self.linear = linear
        self.eos = eos

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.linear(x)
        boost = (x[..., 0] > 0).to(logits.dtype) * 50.0
        logits = logits.clone()
        logits[..., self.eos] = logits[..., self.eos] + boost
        return logits


def make_gen(model=None, **kwargs) -> Generator:
    model = model if model is not None else tiny_model(seed=0)
    kwargs.setdefault("max_new_tokens", 6)
    kwargs.setdefault("temperature", 0.0)
    return Generator(model, tokenizer(), **kwargs)


def ids_of(results) -> list[list[int]]:
    return [r.token_ids for r in results]


def test_single_vs_equal_length_batch() -> None:
    gen = make_gen()
    prompts = ["hi", "go", "ok"]  # equal byte length
    singles = [gen.generate(p).token_ids for p in prompts]
    batched = ids_of(gen.generate(prompts))
    assert batched == singles


@pytest.mark.parametrize("batch_size", [1, 2, 3, 5, 8])
def test_different_batch_sizes_agree(batch_size: int) -> None:
    gen = make_gen()
    base = ["ab", "cd", "ef", "gh", "ij", "kl", "mn", "op"]
    prompts = base[:batch_size]
    singles = [gen.generate(p).token_ids for p in prompts]
    assert ids_of(gen.generate(prompts)) == singles


def test_single_vs_mixed_length_batch() -> None:
    gen = make_gen()
    prompts = ["hi", "hello world", "a", "longer prompt text here"]
    singles = [gen.generate(p).token_ids for p in prompts]
    batched = ids_of(gen.generate(prompts))
    assert batched == singles


def test_prompts_containing_pad_token_text() -> None:
    """A prompt literally containing the pad special token must not be altered."""
    gen = make_gen()
    prompts = ["x<|pad|>y", "hi", "<|pad|><|pad|>"]
    singles = [gen.generate(p).token_ids for p in prompts]
    assert ids_of(gen.generate(prompts)) == singles


def test_early_eos_and_unequal_generation_lengths() -> None:
    model = tiny_model(seed=7)
    model.lm_head = _EosOnHiddenSign(model.lm_head, eos=0)
    gen = make_gen(model=model, max_new_tokens=10)
    prompts = ["ab", "cd", "ef", "gh", "ij"]
    singles = [gen.generate(p) for p in prompts]
    batched = gen.generate(prompts)
    assert ids_of(batched) == [s.token_ids for s in singles]
    lengths = {len(s.token_ids) for s in singles}
    assert len(lengths) > 1, "test must exercise unequal generation lengths"
    assert any(len(s.token_ids) < 10 for s in singles), "test must exercise early EOS"


def test_batch_results_preserve_order_and_count() -> None:
    gen = make_gen()
    prompts = ["one", "two", "three"]
    out = gen.generate(prompts)
    assert isinstance(out, list) and len(out) == 3
    assert gen.generate([]) == []


# --------------------------------------------------------------------------- #
# SW-R08E — context-length protection
# --------------------------------------------------------------------------- #


def test_validate_exact_boundary_accepted() -> None:
    assert validate_generation_request(BLOCK - 4, 4, BLOCK) == BLOCK


def test_validate_one_above_boundary_rejected() -> None:
    with pytest.raises(ContextLengthError):
        validate_generation_request(BLOCK - 4, 5, BLOCK)


def test_validate_zero_generation_allowed() -> None:
    assert validate_generation_request(10, 0, BLOCK) == 10


@pytest.mark.parametrize("bad", [-1, -100])
def test_validate_negative_generation_rejected(bad: int) -> None:
    with pytest.raises(ValueError):
        validate_generation_request(4, bad, BLOCK)


@pytest.mark.parametrize("bad", [1.5, "3", None, True])
def test_validate_non_integer_generation_rejected(bad: object) -> None:
    with pytest.raises(ValueError):
        validate_generation_request(4, bad, BLOCK)


def test_validate_empty_prompt_rejected() -> None:
    with pytest.raises(ValueError):
        validate_generation_request(0, 3, BLOCK)


def test_single_exact_boundary_generates() -> None:
    gen = make_gen(max_new_tokens=1)
    prompt = "a" * (BLOCK - 3)  # 29 byte-tokens, +3 new = 32
    result = gen.generate(prompt, max_new_tokens=3)
    assert len(result.token_ids) <= 3


def test_single_one_over_boundary_raises() -> None:
    gen = make_gen()
    prompt = "a" * (BLOCK - 3)
    with pytest.raises(ContextLengthError):
        gen.generate(prompt, max_new_tokens=4)


def test_oversized_prompt_raises_single() -> None:
    gen = make_gen()
    with pytest.raises(ContextLengthError):
        gen.generate("b" * (BLOCK + 5), max_new_tokens=0)


def test_zero_generation_returns_empty_single_and_batch() -> None:
    gen = make_gen()
    assert gen.generate("hello", max_new_tokens=0).token_ids == []
    assert [r.token_ids for r in gen.generate(["hi", "yo"], max_new_tokens=0)] == [[], []]


def test_negative_generation_rejected_single_and_batch() -> None:
    gen = make_gen()
    with pytest.raises(ValueError):
        gen.generate("hi", max_new_tokens=-1)
    with pytest.raises(ValueError):
        gen.generate(["hi", "yo"], max_new_tokens=-1)


def test_batch_rejects_if_any_prompt_overflows() -> None:
    gen = make_gen()
    with pytest.raises(ContextLengthError):
        gen.generate(["ok", "b" * BLOCK], max_new_tokens=1)


def test_no_inference_runs_when_request_invalid() -> None:
    gen = make_gen()
    calls = {"n": 0}
    original = gen._model.forward

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    gen._model.forward = counting  # type: ignore[method-assign]
    with pytest.raises(ContextLengthError):
        gen.generate(["ok", "b" * BLOCK], max_new_tokens=1)
    assert calls["n"] == 0
