"""SW-R02 mathematical, provenance, engine, and benchmark regression tests."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from benchmarks.dataset import BenchmarkItem
from benchmarks.guard import audit_contamination
from foundation.corpus.schema import DocumentRecord, Provenance
from foundation.corpus.storage import ShardWriter
from foundation.corpus.verify import verify_dataset
from foundation.model import ModelConfig, build_model
from foundation.model.rope import apply_rope, precompute_rope_cache
from foundation.tokenizer import TokenizerV2
from foundation.training import TrainConfig, checkpoint_sha256, load_checkpoint, save_checkpoint
from silverwing_platform.benchmarking import Swr02BenchmarkRunner, score_response
from silverwing_platform.code_execution import CodeExecutionEngine
from silverwing_platform.files import FileEngine
from silverwing_platform.math_engine import MathEngine, MathError, answers_equivalent, parse_expression
from silverwing_platform.quantum import QuantumEngine
from silverwing_platform.scientific import ScientificEngine
from silverwing_platform.statistics import StatisticsEngine
from silverwing_platform.tools import ToolRegistry


def test_exact_percentage_and_integral_rules():
    engine = MathEngine()
    assert engine.solve("What is 19% of 50?").answer == "19/2"
    assert engine.solve("What is 40% of 100?").answer == "40"
    result = engine.solve("Evaluate the indefinite integral ∫ (4x^2 + 3x + 2) dx.")
    assert answers_equivalent(result.answer, "4/3x^3 + 3/2x^2 + 2x + C")
    assert not answers_equivalent("10", "19/2")


def test_generator_uses_exact_percentage_and_integral_answers():
    from foundation.math_corpus.problems import PROBLEM_GENERATORS
    rng = random.Random(42)
    engine = MathEngine()
    for _ in range(100):
        for topic in ("arithmetic", "integration"):
            problem = PROBLEM_GENERATORS[topic](rng)
            assert answers_equivalent(problem.answer, engine.solve(problem.question, topic).answer)


def test_math_edge_cases_are_exact_and_bounded():
    engine = MathEngine()
    assert engine.solve("Evaluate 1e-3 + 2e-3.").answer == "3/1000"
    assert engine.solve("A fair six-sided die is rolled once.  What is the probability of rolling exactly 7?").answer == "0"
    assert engine.solve("Find lcm(0, 0).").answer == "0"
    assert not answers_equivalent("x + C", "x")
    assert not answers_equivalent("42", "4 2")
    with pytest.raises(MathError):
        parse_expression("4 2")


def test_swr02_initialization_provenance_is_explicit():
    cfg = TrainConfig.from_yaml("configs/swr02_training.yaml")
    assert cfg.init_from == "experiments/checkpoints/swr02-initial/initial.pt"
    assert cfg.require_init_provenance is True


def test_math_parser_is_whitelist_not_eval():
    with pytest.raises(MathError):
        parse_expression("__import__('os').system('true')")
    with pytest.raises(MathError):
        parse_expression("open('/etc/passwd')")
    assert answers_equivalent("x = -2 or x = -3", "x = -3 or x = -2")
    assert answers_equivalent("area = 9π, circumference = 6π", "area = 9*pi, circumference = 6*pi")


def test_scientific_and_statistics_execution():
    science = ScientificEngine()
    solved = science.execute("linear_solve", matrix=[[2, 1], [1, 3]], rhs=[5, 10])
    assert solved["solution"] == pytest.approx([1, 3])
    integrated = science.execute("integrate", expression="x^2", lower=0, upper=3)
    assert integrated["value"] == pytest.approx(9, abs=1e-8)
    statistics = StatisticsEngine()
    described = statistics.execute("describe", values=[1, 2, 3, 4])
    assert described["mean"] == 2.5
    assert described["variance_sample"] == pytest.approx(5 / 3)
    correlation = statistics.execute("correlation", x=[1, 2, 3], y=[2, 4, 6])
    assert correlation["pearson_r"] == pytest.approx(1)


def test_quantum_statevector_is_real_simulator():
    pytest.importorskip("qiskit")
    result = QuantumEngine().execute("bell_state")
    assert result["probabilities"][0] == pytest.approx(0.5)
    assert result["probabilities"][3] == pytest.approx(0.5)
    assert result["norm"] == pytest.approx(1.0)
    assert result["backend"] == "qiskit.statevector.Statevector"


def test_database_and_file_are_confined(tmp_path: Path):
    registry = ToolRegistry(file_root=tmp_path / "files", database_path=tmp_path / "db.sqlite")
    inserted = registry.execute("database", "insert", {"rows": [{"name": "a", "value": 2}]})
    assert inserted.ok
    queried = registry.execute("database", "query", {"sql": "SELECT name, value FROM items"})
    assert queried.output["rows"] == [["a", 2.0]]
    rejected = registry.execute("database", "query", {"sql": "DELETE FROM items"})
    assert not rejected.ok and "read-only SELECT" in rejected.error
    written = registry.execute("file", "write", {"path": "note.txt", "content": "hello"})
    assert written.ok and written.output["bytes"] == 5
    assert registry.execute("file", "read", {"path": "note.txt"}).output["content"] == "hello"
    with pytest.raises(ValueError):
        registry.files.execute("read", path="../outside")


def test_code_execution_namespace_and_network_boundary():
    engine = CodeExecutionEngine()
    if engine.unshare is None:
        pytest.skip("unshare is not available")
    result = engine.execute("print(6 * 7)")
    assert result["ok"] is True
    assert result["stdout"].strip() == "42"
    assert result["namespace"] == "user+net+mount+pid"
    blocked = engine.execute("import socket; socket.create_connection(('api.github.com', 443))")
    assert blocked["ok"] is False
    assert blocked["exit_code"] != 0


def test_hardware_inventory_is_honest():
    from silverwing_platform.hardware import HardwareEngine
    result = HardwareEngine().execute("inventory")
    assert result["cpu_count"] >= 1
    assert result["accelerator"] in {"cpu_only", "cuda", "mps"}
    assert isinstance(result["cuda_available"], bool)
    probe = HardwareEngine().execute("cpu_probe", size=8)
    assert probe["finite"] is True and probe["device"] == "cpu"


def test_checkpoint_hash_and_provenance_are_enforced(tmp_path: Path):
    tokenizer = TokenizerV2(merges=[])
    cfg = ModelConfig.from_dict({"vocab_size": tokenizer.vocab_size, "block_size": 16, "n_layer": 1, "n_head": 2, "n_kv_head": 2, "n_embd": 16, "mlp_hidden_size": 32, "tie_embeddings": True, "bias": False})
    model = build_model(cfg)
    path = save_checkpoint(tmp_path, step=1, model=model, optimizer=None, run_id="test", config_digest="c", tokenizer_hash=tokenizer.digest(), dataset_hash="dataset", git_commit="commit", model_config_digest=cfg.digest(), filename="model.pt")
    digest = checkpoint_sha256(path)
    restored = build_model(cfg)
    load_checkpoint(path, restored, expected_model_config_digest=cfg.digest(), expected_tokenizer_hash=tokenizer.digest(), expected_dataset_hash="dataset", expected_checkpoint_sha256=digest, require_provenance=True)
    with pytest.raises(ValueError, match="dataset_hash"):
        load_checkpoint(path, build_model(cfg), expected_dataset_hash="other", require_provenance=True)
    with pytest.raises(ValueError, match="SHA-256"):
        load_checkpoint(path, build_model(cfg), expected_checkpoint_sha256="0" * 64)


def test_dataset_verifier_detects_record_tampering(tmp_path: Path):
    record = DocumentRecord.build("doc", "alpha beta gamma delta", Provenance(source_id="test", source_type="manual", domain="general", language="en"))
    manifest = ShardWriter(tmp_path / "data").write({"train": [record]})
    assert verify_dataset(tmp_path / "data", manifest["dataset_hash"]).ok
    shard = tmp_path / "data/train.0.jsonl"
    value = json.loads(shard.read_text())
    value["text"] = "alpha beta CHANGED delta"
    shard.write_text(json.dumps(value) + "\n")
    result = verify_dataset(tmp_path / "data")
    assert not result.ok
    assert any("content_hash" in error for error in result.split_errors)


def test_short_prompt_contamination_is_not_zero():
    record = DocumentRecord.build("doc", "alpha beta gamma delta", Provenance(source_id="test", source_type="manual", domain="general", language="en"))
    # Use an isolated directory for the actual assertion.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        ShardWriter(directory).write({"train": [record]})
        item = BenchmarkItem(item_id="short", prompt="alpha beta", reference="", task_type="exact_match")
        result = audit_contamination([item], directory, n=8, threshold=0.6)
        assert result["flagged_items"]["short"] == 1.0


def test_float_scoring_and_mathematical_exact_match():
    assert score_response(0.4999999999999999, "0.5", "numeric")["correct"]
    assert score_response("x = -2 or x = -3", "x = -3 or x = -2", "exact_match")["correct"]
    assert not score_response("not a number", "42", "numeric")["parsed"]
    assert not score_response("", "42", "exact_match")["parsed"]


def test_rope_rejects_position_overflow():
    cos, sin = precompute_rope_cache(4, 4)
    with pytest.raises(ValueError):
        apply_rope(torch.zeros(1, 1, 3, 4), cos, sin, start_pos=2)


class _FakeAdapter:
    checkpoint_sha256 = "abc123"

    def metadata(self):
        return {"role": "test", "checkpoint_sha256": self.checkpoint_sha256}

    def generate(self, prompt, max_new_tokens=16):
        return {"raw_output": "42", "token_ids": [10, 11], "prompt_token_ids": [4, 5], "elapsed_seconds": 0.01, "decoding": {}}


def test_benchmark_runner_records_raw_ids_parsing_and_timing(tmp_path: Path):
    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps({"id": "one", "prompt": "Compute 40 + 2.", "reference": "42", "task_type": "numeric"}) + "\n")
    result = Swr02BenchmarkRunner(adapter=_FakeAdapter()).run(path, mode="native")
    item = result["items"][0]
    assert item["native"]["token_ids"] == [10, 11]
    assert item["native"]["prompt_token_ids"] == [4, 5]
    assert item["correctness"] is True
    assert item["timing"]["total_seconds"] >= 0
    assert result["configuration"]["checkpoint"]["checkpoint_sha256"] == "abc123"
    assert result["metrics"]["accuracy"] == 1.0
