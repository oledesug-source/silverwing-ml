"""SW-R09D: generation-pipeline properties on a small seeded model (engine correctness)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from foundation.inference.generator import ContextLengthError, Generator, validate_generation_request
from foundation.model import ModelConfig, build_model
from foundation.tokenizer import TokenizerV2
from foundation.training.checkpoint import load_checkpoint, save_checkpoint

ATOL = 1e-4


class ForcedEOS(torch.nn.Module):
    """Wraps a model so the EOS logit always dominates (tests EOS stopping)."""

    def __init__(self, inner, eos_id: int) -> None:
        super().__init__()
        self.inner = inner
        self.eos_id = eos_id
        self.cfg = inner.cfg

    def forward(self, input_ids, use_cache=False, past_key_values=None):
        logits, past = self.inner(input_ids, use_cache=use_cache, past_key_values=past_key_values)
        logits = logits.clone()
        logits[..., self.eos_id] = 1e4
        return logits, past


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(7)
    tok = TokenizerV2(merges=[("a", "b"), ("ab", "c"), ("t", "h"), ("th", "e")])
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, block_size=48, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, mlp_hidden_size=128,
    )
    model = build_model(cfg).eval()
    gen = Generator(model, tok, max_new_tokens=6, temperature=0.0)
    return cfg, model, tok, gen


def test_stream_concatenation_equals_generate(setup):
    _, _, _, gen = setup
    text = gen.generate("the cat").text
    assert "".join(gen.stream("the cat")).strip() == text


def test_greedy_is_reproducible_across_generators(setup):
    _, model, tok, gen = setup
    first = gen.generate("abc").token_ids
    assert gen.generate("abc").token_ids == first
    assert Generator(model, tok, max_new_tokens=6, temperature=0.0).generate("abc").token_ids == first


def test_cached_decoding_matches_full_forward(setup):
    _, model, tok, _ = setup
    prompt = tok.encode("the quick brown fox")
    with torch.no_grad():
        full = model(torch.tensor([prompt]))
        split = len(prompt) // 2
        a, past = model(torch.tensor([prompt[:split]]), use_cache=True)
        b, past = model(torch.tensor([prompt[split:]]), use_cache=True, past_key_values=past)
        assert torch.allclose(torch.cat([a, b], dim=1), full, atol=ATOL, rtol=1e-5)
        nxt = int(full[0, -1].argmax())
        step, _ = model(torch.tensor([[nxt]]), use_cache=True, past_key_values=past)
        full2 = model(torch.tensor([prompt + [nxt]]))
        assert torch.allclose(step[0, -1], full2[0, -1], atol=ATOL, rtol=1e-5)


def test_equal_and_mixed_length_batches_match_individual(setup):
    _, _, _, gen = setup
    equal = ["abc", "xyz", "pqr"]
    assert [r.token_ids for r in gen.generate(equal)] == [gen.generate(p).token_ids for p in equal]
    mixed = ["a", "hello there", "the"]
    assert [r.token_ids for r in gen.generate(mixed)] == [gen.generate(p).token_ids for p in mixed]


def test_context_boundary_accepts_exact_fit_and_rejects_overflow(setup):
    cfg, _, _, _ = setup
    assert validate_generation_request(cfg.block_size - 1, 1, cfg.block_size) == cfg.block_size
    with pytest.raises(ContextLengthError):
        validate_generation_request(cfg.block_size, 1, cfg.block_size)


def test_eos_stops_generation(setup):
    _, model, tok, _ = setup
    eos = tok.special_ids["<|endoftext|>"]
    stopping = Generator(ForcedEOS(model, eos), tok, max_new_tokens=5, temperature=0.0, stop_on_eos=True)
    assert stopping.generate("abc").token_ids == []
    running = Generator(ForcedEOS(model, eos), tok, max_new_tokens=5, temperature=0.0, stop_on_eos=False)
    assert len(running.generate("abc").token_ids) == 5


def test_save_reload_is_bitwise_identical(setup):
    cfg, model, tok, gen = setup
    prompt = tok.encode("the cat")
    with tempfile.TemporaryDirectory() as td:
        ck = save_checkpoint(td, step=0, model=model, optimizer=None, run_id="t", config_digest=cfg.digest(),
                             tokenizer_hash=tok.digest(), dataset_hash=None, git_commit="t",
                             model_config_digest=cfg.digest(), filename="t.pt")
        reloaded = build_model(cfg).eval()
        load_checkpoint(ck, reloaded, None, "cpu")
        with torch.no_grad():
            assert torch.equal(model(torch.tensor([prompt])), reloaded(torch.tensor([prompt])))
        assert Generator(reloaded, tok, max_new_tokens=6, temperature=0.0).generate("the cat").token_ids == \
            gen.generate("the cat").token_ids
