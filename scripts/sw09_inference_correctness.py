"""SW-R09D: model-level verification of the repaired inference pipeline.

Weights are SEEDED RANDOM INITIALISATION of the production architecture
(configs/model.yaml). No historical weights exist in this environment, so the
results below establish engine correctness only (cache, batching, streaming,
context and EOS handling, save/reload determinism). They say nothing about the
capability of any Silverwing checkpoint.

Usage: python scripts/sw09_inference_correctness.py --out experiments/sw-r09/SW-R09-INFERENCE-CORRECTNESS.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.inference.generator import ContextLengthError, Generator  # noqa: E402
from foundation.model import ModelConfig, build_model  # noqa: E402
from foundation.tokenizer import TokenizerV2  # noqa: E402
from foundation.training.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402

ATOL = 1e-4
RTOL = 1e-5
HISTORICAL_PARAMS = 102255360  # experiments/checkpoints/training_report.json num_parameters


class ForcedEOS(torch.nn.Module):
    """Wraps a model so the EOS logit always dominates (tests EOS stopping)."""

    def __init__(self, inner, eos_id: int) -> None:
        super().__init__()
        self.inner = inner
        self.eos_id = eos_id
        self.cfg = inner.cfg

    def forward(self, input_ids, use_cache=False, past_key_values=None, **kw):
        out = self.inner(input_ids, use_cache=use_cache, past_key_values=past_key_values, **kw)
        logits, past = out
        logits = logits.clone()
        logits[..., self.eos_id] = 1e4
        return logits, past


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def run(seed: int, device: str = "cpu") -> dict:
    torch.manual_seed(seed)
    results: dict = {}
    model_cfg = ModelConfig.from_yaml(ROOT / "configs" / "model.yaml")
    model = build_model(model_cfg).to(device).eval()
    tok = TokenizerV2.load(ROOT / "experiments" / "tokenizer")
    gen = Generator(model, tok, device=device, max_new_tokens=8, temperature=0.0)
    block = model_cfg.block_size
    eos = tok.special_ids["<|endoftext|>"]

    results["model"] = {
        "config": "configs/model.yaml",
        "weights": f"seeded random initialisation (seed={seed}); NOT a historical checkpoint",
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "historical_num_parameters": HISTORICAL_PARAMS,
        "block_size": block,
        "vocab_size": model_cfg.vocab_size,
    }
    results["tokenizer"] = {
        "tokenizer_hash": tok.digest(),
        "encoding": tok.encoding,
        "vocab_size": tok.vocab_size,
        "vocab_matches_model": tok.vocab_size == model_cfg.vocab_size,
    }
    results["numerics"] = {"atol": ATOL, "rtol": RTOL}

    # 1. Cached single-token decoding vs full forward (logits at every step).
    prompt = tok.encode("Compute 123 + 456 = ?")
    with torch.no_grad():
        cache_steps = []
        worst = 0.0
        seq_cur = list(prompt)
        step_logits, past = model(torch.tensor([prompt]), use_cache=True)
        for _step in range(8):
            nxt = int(step_logits[0, -1].argmax())
            seq_cur.append(nxt)
            full = model(torch.tensor([seq_cur]))
            step_logits, past = model(torch.tensor([[nxt]]), use_cache=True, past_key_values=past)
            d = max_diff(step_logits[0, -1], full[0, -1])
            worst = max(worst, d)
            cache_steps.append({"step": _step, "max_abs_diff": d, "argmax_equal": int(full[0, -1].argmax()) == int(step_logits[0, -1].argmax())})
        results["cache_single_token_decode"] = {"steps": 8, "worst_max_abs_diff": worst, "passed": worst <= ATOL, "per_step": cache_steps}

    # 2. Cached multi-token chunk (prompt split into two chunks) vs full forward.
    with torch.no_grad():
        full = model(torch.tensor([prompt]))
        split = len(prompt) // 2
        a, past = model(torch.tensor([prompt[:split]]), use_cache=True)
        b, past = model(torch.tensor([prompt[split:]]), use_cache=True, past_key_values=past)
        d = max_diff(torch.cat([a, b], dim=1), full)
    results["cache_multi_token_chunk"] = {"chunks": [split, len(prompt) - split], "prompt_tokens": len(prompt), "max_abs_diff": d, "passed": d <= ATOL}

    # 3. Single-prompt greedy reproducibility (same Generator, repeated and fresh Generator).
    r1 = gen.generate("Compute 123 + 456 = ?")
    r2 = gen.generate("Compute 123 + 456 = ?")
    gen_fresh = Generator(model, tok, device=device, max_new_tokens=8, temperature=0.0)
    r3 = gen_fresh.generate("Compute 123 + 456 = ?")
    results["single_prompt_greedy"] = {
        "token_ids": r1.token_ids, "text_raw": r1.text,
        "repeat_identical": r1.token_ids == r2.token_ids, "fresh_generator_identical": r1.token_ids == r3.token_ids,
        "passed": r1.token_ids == r2.token_ids == r3.token_ids,
    }

    # 4. Equal-length batch vs individual generation.
    prompts_eq = ["abc def", "xyz uvw", "pqr stu"]
    lens = {len(tok.encode(p)) for p in prompts_eq}
    singles = [gen.generate(p).token_ids for p in prompts_eq]
    batch = [r.token_ids for r in gen.generate(prompts_eq)]
    results["equal_length_batch"] = {"prompt_token_lengths": sorted(lens), "batch_equals_individual": batch == singles, "passed": batch == singles}

    # 5. Mixed-length batch vs individual generation.
    prompts_mix = ["hi", "hello world", "Compute 123 + 456 = ?", "a"]
    singles = [gen.generate(p).token_ids for p in prompts_mix]
    batch = [r.token_ids for r in gen.generate(prompts_mix)]
    results["mixed_length_batch"] = {"prompt_token_lengths": [len(tok.encode(p)) for p in prompts_mix], "batch_equals_individual": batch == singles, "passed": batch == singles}

    # 6. Streaming: concatenated pieces equal the non-streamed text.
    pieces = list(gen.stream("Compute 123 + 456 = ?"))
    joined = "".join(pieces).strip()
    results["streaming"] = {"pieces": len(pieces), "joined_stripped": joined, "generate_text": r1.text, "passed": joined == r1.text}

    # 7. Context boundaries.
    edge_ok = gen.generate("a", max_new_tokens=1)
    fit_prompt = [tok.special_ids["<|pad|>"]] * (block - 1)  # direct id prompt via internal path
    fit = gen._generate_single(fit_prompt, 1, 0.0, 0, 1.0)
    boundary = {"prompt_len_block_minus_1_max_new_1": {"accepted": True, "generated": len(fit.token_ids)}}
    over = [tok.special_ids["<|pad|>"]] * block
    try:
        gen.generate(tok.decode(over), max_new_tokens=1)  # decoded text may re-encode shorter; check via validator directly
        boundary["overflow_via_text"] = {"raised": False}
    except ContextLengthError as exc:
        boundary["overflow_via_text"] = {"raised": True, "message": str(exc)[:120]}
    from foundation.inference.generator import validate_generation_request
    try:
        validate_generation_request(block, 1, block)
        boundary["prompt_len_block_plus_max_new_1"] = {"raised": False}
    except ContextLengthError as exc:
        boundary["prompt_len_block_plus_max_new_1"] = {"raised": True}
    results["context_boundaries"] = {**boundary, "edge_sanity_tokens": len(edge_ok.token_ids),
                                     "passed": boundary["prompt_len_block_minus_1_max_new_1"]["accepted"] and boundary["prompt_len_block_plus_max_new_1"]["raised"]}

    # 8. EOS handling (EOS forced to dominate).
    forced = Generator(ForcedEOS(model, eos), tok, device=device, max_new_tokens=8, temperature=0.0, stop_on_eos=True)
    r_stop = forced.generate("abc")
    forced_no = Generator(ForcedEOS(model, eos), tok, device=device, max_new_tokens=8, temperature=0.0, stop_on_eos=False)
    r_nostop = forced_no.generate("abc")
    results["eos"] = {"stop_on_eos_tokens": len(r_stop.token_ids), "no_stop_tokens": len(r_nostop.token_ids),
                      "eos_never_emitted_as_text": eos not in r_stop.token_ids,
                      "passed": len(r_stop.token_ids) == 0 and len(r_nostop.token_ids) == 8}

    # 9. Repeated conversation: interleaved calls give identical outputs (no state leakage).
    seqs = []
    for _ in range(3):
        seqs.append([gen.generate(p).token_ids for p in ["turn one", "turn two"]])
    results["repeated_conversation"] = {"rounds": 3, "identical_across_rounds": all(s == seqs[0] for s in seqs), "passed": all(s == seqs[0] for s in seqs)}

    # 10. Save and reload: bitwise logits and identical greedy tokens.
    with tempfile.TemporaryDirectory() as td:
        ck = save_checkpoint(td, step=0, model=model, optimizer=None, run_id="sw09-random-init",
                             config_digest=model_cfg.digest(), tokenizer_hash=tok.digest(), dataset_hash=None,
                             git_commit="sw09", model_config_digest=model_cfg.digest(), filename="random-init-seed.pt")
        sha = hashlib.sha256(Path(ck).read_bytes()).hexdigest()
        reloaded = build_model(model_cfg).to(device).eval()
        load_checkpoint(ck, reloaded, None, device)
        with torch.no_grad():
            la = model(torch.tensor([prompt]))
            lb = reloaded(torch.tensor([prompt]))
        diff = max_diff(la, lb)
        gen_reloaded = Generator(reloaded, tok, device=device, max_new_tokens=8, temperature=0.0)
        same_tokens = gen_reloaded.generate("Compute 123 + 456 = ?").token_ids == r1.token_ids
    results["save_reload"] = {"checkpoint_sha256": sha, "logits_max_abs_diff": diff, "greedy_tokens_identical": same_tokens,
                              "passed": diff == 0.0 and same_tokens}

    results["all_passed"] = all(v.get("passed", True) for k, v in results.items() if isinstance(v, dict) and "passed" in v)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/sw-r09/SW-R09-INFERENCE-CORRECTNESS.json")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    res = run(args.seed)
    out = {
        "schema_version": "sw-r09-inference-correctness-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "caveat": "Seeded random weights of the production architecture. Engine correctness only; not a capability result.",
        **res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v.get("passed") for k, v in res.items() if isinstance(v, dict) and "passed" in v}, indent=1))
    print("all_passed:", res["all_passed"])
    print("wrote", args.out)
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
