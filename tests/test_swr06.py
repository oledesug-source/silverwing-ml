"""Focused SW-R06 integration and regression tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from foundation.swr05.benchmark import parse_structured_calls, score_response
from foundation.swr06.adapter import GGUFAdapter, _canonical_generation, read_gguf_metadata, render_template, visible_text
from foundation.swr06.execution import security_selftest
from foundation.swr06.lora import apply_lora, load_adapter, lora_state_dict, save_adapter

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf"
FROZEN = ROOT / "benchmarks/swr05"


def test_gguf_metadata_and_actual_template() -> None:
    if not MODEL.exists():
        pytest.skip("SW-R06 weights are intentionally outside Git")
    fields = read_gguf_metadata(MODEL)
    assert fields["general.architecture"] == "llama"
    assert isinstance(fields["llama.vocab_size"], int)
    assert isinstance(fields["tokenizer.chat_template"], str)
    rendered = render_template(fields["tokenizer.chat_template"], [{"role": "user", "content": "hello"}])
    assert "<|im_start|>system" in rendered
    assert "<|im_start|>user\nhello<|im_end|>" in rendered
    assert rendered.endswith("<|im_start|>assistant\n")
    assert visible_text("a<|im_end|>b") == "ab"


@pytest.mark.skipif(not MODEL.exists(), reason="SW-R06 weights are intentionally outside Git")
def test_real_gguf_load_and_generation() -> None:
    adapter = GGUFAdapter(MODEL, n_ctx=2048, n_threads=2)
    try:
        response = adapter.generate([{"role": "user", "content": "What is the capital of Kenya?"}], max_new_tokens=16)
        assert response["prompt_token_count"] > 0
        assert response["generated_token_count"] > 0
        assert response["raw_output"]
        assert response["finish_reason"] in {"stop", "length"}
    finally:
        adapter.close()


def test_hf_generation_boundary_matches_gguf_semantics() -> None:
    kept, stopped = _canonical_generation([504, 3575, 282, 30, 2], {2, 30})
    assert kept == [504, 3575, 282]
    assert stopped is True
    kept, stopped = _canonical_generation([504, 3575, 282], {2, 30})
    assert kept == [504, 3575, 282]
    assert stopped is False


def test_lora_roundtrip_tiny_model(tmp_path: Path) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    def make_model() -> LlamaForCausalLM:
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
            bos_token_id=1, eos_token_id=2, pad_token_id=2,
        ))

    target = ["model.layers.0.self_attn.q_proj"]
    config = {"rank": 2, "alpha": 4.0, "targets": target, "seed": 7}
    model = make_model()
    apply_lora(model, rank=2, alpha=4.0, targets=target, seed=7)
    path = tmp_path / "adapter.pt"
    saved = save_adapter(path, model, base_gguf_sha256="base-hash", config=config)
    restored = make_model()
    load_adapter(restored, path, expected_base_sha256="base-hash")
    assert lora_state_dict(restored).keys() == lora_state_dict(model).keys()
    for name, value in lora_state_dict(model).items():
        assert torch.equal(value, lora_state_dict(restored)[name])
    assert saved["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(not (FROZEN / "manifest.json").exists() or not (FROZEN / "training.jsonl").exists(), reason="preserved SW-R05 frozen assets are not present")
def test_frozen_protocol_thresholds_and_data_hash() -> None:
    protocol = json.loads((ROOT / "configs/swr06_protocol.json").read_text())
    manifest = json.loads((ROOT / "benchmarks/swr05/manifest.json").read_text())
    assert protocol["thresholds"]["math"] == manifest["math_thresholds"]
    assert protocol["thresholds"]["general"] == manifest["general_thresholds"]
    assert protocol["thresholds"]["tool"] == manifest["tool_thresholds"]
    digest = hashlib.sha256((ROOT / "benchmarks/swr05/training.jsonl").read_bytes()).hexdigest()
    assert digest == protocol["adaptation"]["training_data_sha256"]


def test_structured_call_parser_does_not_execute() -> None:
    calls = parse_structured_calls('{"name":"calculator","arguments":{"expression":"7*6"}}')
    assert calls == [{"name": "calculator", "arguments": {"expression": "7*6"}, "format": "json"}]
    item = {"task_type": "numeric", "expected": "42", "accept": []}
    assert score_response("42", item)["correct"] is True


@pytest.mark.skipif(not (FROZEN / "source/fixture.txt").exists(), reason="preserved SW-R05 executor fixture is not present")
def test_restricted_executor_adversarial_gate() -> None:
    if not Path("/usr/bin/unshare").exists():
        pytest.skip("user namespaces are unavailable")
    result = security_selftest(workspace=ROOT)
    assert result["passed"], [case for case in result["cases"] if not case["passed"]]
    assert result["python_execution_enabled"] is True
