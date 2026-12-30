"""SW-R03 native adapter, benchmark, registry, service, and training tests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from foundation.model import ModelConfig, build_model
from foundation.sft.dataset import IGNORE_INDEX
from foundation.swr03 import (
    InferenceService,
    ModelRegistry,
    NativeAdapter,
    NativeBenchmarkRunner,
    ServiceError,
    Swr03Dataset,
    Swr03TrainingConfig,
    load_records,
    score_native_response,
    train_swr03,
)
from foundation.tokenizer import TokenizerV2
from foundation.training import checkpoint_sha256, load_checkpoint, save_checkpoint


def _tokenizer(tmp_path: Path) -> TokenizerV2:
    tokenizer = TokenizerV2(merges=[])
    tokenizer.save(tmp_path / "tokenizer")
    return tokenizer


def _model_config(tmp_path: Path, tokenizer: TokenizerV2, name: str = "tiny-swr03") -> tuple[ModelConfig, Path]:
    cfg = ModelConfig.from_dict({
        "model_name": name,
        "vocab_size": tokenizer.vocab_size,
        "block_size": 64,
        "n_layer": 1,
        "n_head": 2,
        "n_kv_head": 2,
        "n_embd": 16,
        "mlp_hidden_size": 32,
        "tie_embeddings": True,
        "bias": False,
    })
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump({"model": cfg.to_dict()}), encoding="utf-8")
    return cfg, path


def _checkpoint(tmp_path: Path, cfg: ModelConfig, tokenizer: TokenizerV2, name: str = "initial") -> Path:
    model = build_model(cfg)
    return save_checkpoint(
        tmp_path,
        step=1,
        model=model,
        optimizer=None,
        run_id="tiny-test",
        config_digest="tiny-test",
        tokenizer_hash=tokenizer.digest(),
        dataset_hash="init-data",
        git_commit="test-commit",
        model_config_digest=cfg.digest(),
        filename=f"{name}.pt",
    )


def _records() -> list[dict]:
    return [
        {"id": "train-1", "split": "train", "track": "arithmetic", "instruction": "Add 1.", "response": "2"},
        {"id": "train-2", "split": "train", "track": "arithmetic", "instruction": "Add 2.", "response": "3"},
        {"id": "val-1", "split": "validation", "track": "arithmetic", "instruction": "Add 3.", "response": "4"},
    ]


def _write_records(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return path


def test_exact_native_scorer_has_no_float_or_fuzzy_tolerance():
    assert score_native_response("The answer is 1/2", "0.5", "numeric")["correct"]
    assert score_native_response("25%", "0.25", "numeric")["correct"]
    assert not score_native_response("0.5000000000000001", "0.5", "numeric")["correct"]
    assert not score_native_response("not a number", "42", "numeric")["parsed"]
    assert score_native_response("  Alpha\n", "Alpha", "exact_match")["correct"]
    assert not score_native_response("alpha", "Alpha", "exact_match")["correct"]
    assert score_native_response('{"a": 1}', {"a": 1}, "json")["correct"]
    assert not score_native_response('{"a": 2}', {"a": 1}, "json")["correct"]
    assert not score_native_response(".", "positive", "classification", labels=["positive", "negative"])["parsed"]
    assert score_native_response("Positive", "positive", "classification", labels=["positive", "negative"])["correct"]
    assert not score_native_response("positive", "positive", "classification")["parsed"]
    assert not score_native_response("maybe", "yes", "boolean")["parsed"]
    assert not score_native_response("maybe", "yes", "boolean", labels=["maybe", "yes"])["parsed"]


def test_benchmark_runner_preserves_raw_ids_and_failed_items(tmp_path: Path):
    class FakeAdapter:
        checkpoint_sha256 = "abc123"
        model_id = "fake"

        def metadata(self):
            return {"model_id": self.model_id, "checkpoint_sha256": self.checkpoint_sha256}

        def generate(self, prompt, max_new_tokens=16):
            if prompt == "bad":
                raise RuntimeError("intentional failure")
            return {
                "generated_text": "42",
                "raw_output": "42<|endoftext|>",
                "token_ids": [100, 0],
                "prompt_token_ids": [4, 5],
                "elapsed_seconds": 0.01,
            }

    path = _write_records(tmp_path / "items.jsonl", [
        {"id": "good", "prompt": "good", "reference": "42", "task_type": "numeric"},
        {"id": "bad", "prompt": "bad", "reference": "42", "task_type": "numeric"},
    ])
    result = NativeBenchmarkRunner(FakeAdapter()).run(path)
    assert result["metrics"]["n"] == 2
    assert result["metrics"]["correct"] == 1
    assert result["metrics"]["failed_items"] == 1
    assert result["items"][0]["native"]["token_ids"] == [100, 0]
    assert result["items"][0]["prompt_token_ids"] == [4, 5]
    assert result["items"][1]["error"]
    assert result["configuration"]["external_tools_used"] is False


def test_swr03_dataset_masks_prompt_and_padding_but_supervises_response_and_eos(tmp_path: Path):
    tokenizer = _tokenizer(tmp_path)
    records = _records()
    data = Swr03Dataset(records, tokenizer, block_size=64, split="train")
    assert data.n_blocks == 2
    assert data.n_examples == 2
    prompt = "Question: Add 1.\nAnswer: "
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode("2")
    xs, ys = data.block(0)
    assert xs[:len(prompt_ids)].tolist() == prompt_ids
    assert ys[:len(prompt_ids) - 1].eq(IGNORE_INDEX).all()
    assert ys[len(prompt_ids) - 1].item() == response_ids[0]
    assert ys[len(prompt_ids) + len(response_ids) - 1].item() == tokenizer.special_ids["<|endoftext|>"]
    assert int((ys != IGNORE_INDEX).sum()) == len(response_ids) + 1
    assert not ys.eq(tokenizer.special_ids["<|pad|>"]).any()
    assert data.supervised_tokens == 2 * (len(response_ids) + 1)


def test_explicit_split_overlap_is_rejected(tmp_path: Path):
    records = _records()
    records[2]["instruction"] = records[0]["instruction"]
    path = _write_records(tmp_path / "overlap.jsonl", records)
    with pytest.raises(ValueError, match="overlap"):
        load_records(path)


def test_training_config_yaml_coerces_values(tmp_path: Path):
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump({"swr03_training": {
        "batch_size": "1", "block_size": "64", "max_steps": "2", "lr": "0.001",
        "grad_clip": None, "betas": [0.9, 0.95],
    }}), encoding="utf-8")
    cfg = Swr03TrainingConfig.from_yaml(path)
    assert cfg.batch_size == 1
    assert cfg.block_size == 64
    assert cfg.max_steps == 2
    assert cfg.lr == 0.001
    assert cfg.grad_clip is None
    assert cfg.betas == (0.9, 0.95)
    assert cfg.config_path == str(path)


def test_tiny_training_and_exact_resume(tmp_path: Path):
    tokenizer = _tokenizer(tmp_path)
    source_cfg, source_path = _model_config(tmp_path, tokenizer, "tiny-source")
    target_values = source_cfg.to_dict()
    target_values["model_name"] = "tiny-target"
    target_cfg = ModelConfig.from_dict(target_values)
    target_path = tmp_path / "tiny-target.yaml"
    target_path.write_text(yaml.safe_dump({"model": target_cfg.to_dict()}), encoding="utf-8")
    initial = _checkpoint(tmp_path, source_cfg, tokenizer)
    dataset = _write_records(tmp_path / "training.jsonl", _records())
    dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    output = tmp_path / "output"
    cfg = Swr03TrainingConfig(
        model_config_path=str(target_path),
        source_model_config_path=str(source_path),
        tokenizer_dir=str(tmp_path / "tokenizer"),
        dataset_path=str(dataset),
        checkpoint_dir=str(output),
        init_from=str(initial),
        init_dataset_hash="init-data",
        expected_init_checkpoint_sha256=checkpoint_sha256(initial),
        expected_dataset_hash=dataset_hash,
        batch_size=1,
        grad_accum_steps=1,
        block_size=64,
        max_steps=2,
        stop_after_steps=1,
        warmup_steps=1,
        log_steps=0,
        eval_steps=1,
        eval_sequences=1,
        save_steps=0,
        require_clean_repo=False,
        device="cpu",
    )
    first = train_swr03(cfg, log=lambda _: None)
    assert first["steps_done"] == 1
    assert first["supervised_tokens_train"] > 0
    assert Path(first["final_checkpoint"]).is_file()

    resumed_cfg = replace(cfg, resume_from=first["final_checkpoint"], stop_after_steps=None)
    second = train_swr03(resumed_cfg, log=lambda _: None)
    assert second["steps_done"] == 2
    assert second["resumed_from"] == first["final_checkpoint"]
    assert second["dataset_hash"] == dataset_hash
    assert second["init_checkpoint_sha256"] == checkpoint_sha256(initial)
    assert Path(second["final_checkpoint"]).is_file()
    restored = build_model(target_cfg)
    load_checkpoint(
        second["final_checkpoint"], restored, None, "cpu",
        expected_model_config_digest=target_cfg.digest(),
        expected_tokenizer_hash=tokenizer.digest(),
        expected_dataset_hash=dataset_hash,
        expected_checkpoint_sha256=second["final_checkpoint_sha256"],
        require_provenance=True,
    )


def test_fresh_run_can_replace_its_own_best_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tokenizer = _tokenizer(tmp_path)
    source_cfg, source_path = _model_config(tmp_path, tokenizer, "tiny-source")
    target_values = source_cfg.to_dict()
    target_values["model_name"] = "tiny-target"
    target_cfg = ModelConfig.from_dict(target_values)
    target_path = tmp_path / "tiny-target.yaml"
    target_path.write_text(yaml.safe_dump({"model": target_cfg.to_dict()}), encoding="utf-8")
    initial = _checkpoint(tmp_path, source_cfg, tokenizer)
    dataset = _write_records(tmp_path / "training.jsonl", _records())
    dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    cfg = Swr03TrainingConfig(
        model_config_path=str(target_path), source_model_config_path=str(source_path),
        tokenizer_dir=str(tmp_path / "tokenizer"), dataset_path=str(dataset),
        checkpoint_dir=str(tmp_path / "output"), init_from=str(initial),
        init_dataset_hash="init-data", expected_init_checkpoint_sha256=checkpoint_sha256(initial),
        expected_dataset_hash=dataset_hash, batch_size=1, grad_accum_steps=1,
        block_size=64, max_steps=2, warmup_steps=1, log_steps=0,
        eval_steps=1, eval_sequences=1, save_steps=0, require_clean_repo=False,
    )
    losses = iter([2.0, 1.0, 0.5])

    def fake_evaluate(*args, **kwargs):
        loss = next(losses)
        return {"loss": loss, "perplexity": 1.0, "targets": 1, "blocks": 1}

    monkeypatch.setattr("foundation.swr03.training._evaluate", fake_evaluate)
    report = train_swr03(cfg, log=lambda _: None)
    assert report["steps_done"] == 2
    assert report["best_eval_loss"] == 1.0
    assert Path(report["best_checkpoint"]).is_file()
    assert report["final_eval_loss"] == 0.5


def test_registry_promotion_and_service_generation_and_streaming(tmp_path: Path):
    tokenizer = _tokenizer(tmp_path)
    cfg, config_path = _model_config(tmp_path, tokenizer)
    checkpoint = _checkpoint(tmp_path, cfg, tokenizer)
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps({
        "schema_version": "swr03-model-registry-v1",
        "development": {"models": {}},
        "production": {"models": {}},
    }), encoding="utf-8")
    registry = ModelRegistry(registry_path)
    entry = {
        "checkpoint_path": str(checkpoint),
        "model_config_path": str(config_path),
        "tokenizer_dir": str(tmp_path / "tokenizer"),
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
        "dataset_hash": "init-data",
        "prompt_template": "Question: {prompt}\nAnswer: ",
    }
    registry.register("tiny", entry)
    promoted = registry.promote("tiny")
    assert promoted["environment"] == "production"
    assert promoted["production_ready"] is False
    assert "tiny" in registry.models("development")
    assert "tiny" in registry.models("production")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("tiny", entry)
    with pytest.raises(ValueError, match="SHA-256"):
        registry.register("bad", {**entry, "checkpoint_sha256": "0" * 64})

    service = InferenceService(registry)
    with pytest.raises(ServiceError) as no_model:
        service.generate("Add 1.")
    assert no_model.value.code == "no_model"
    service.switch_model("tiny")
    generated = service.generate("Add 1.", max_new_tokens=3)
    events = list(service.stream("Add 1.", max_new_tokens=3))
    streamed_ids = events[-2]["token_ids"] if len(events) >= 2 and "token_ids" in events[-2] else next(
        (event["token_ids"] for event in reversed(events) if "token_ids" in event), []
    )
    assert streamed_ids == generated["token_ids"]
    assert events[-1]["done"] is True
    assert service.health()["loaded"] is True
    assert service.health()["production_ready"] is False


def test_native_adapter_rejects_wrong_checkpoint_binding(tmp_path: Path):
    tokenizer = _tokenizer(tmp_path)
    cfg, config_path = _model_config(tmp_path, tokenizer)
    checkpoint = _checkpoint(tmp_path, cfg, tokenizer)
    with pytest.raises(ValueError, match="dataset_hash"):
        NativeAdapter(
            checkpoint, config_path, tmp_path / "tokenizer",
            expected_dataset_hash="wrong",
            expected_checkpoint_sha256=checkpoint_sha256(checkpoint),
        )
