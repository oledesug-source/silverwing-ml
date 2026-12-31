"""Run ledger: safety rules and lifecycle (offline)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_ledger as L  # noqa: E402


def test_weight_path_refused():
    with pytest.raises(L.LedgerRefused):
        L.check_value("artifacts", [{"name": "x", "location": "experiments/checkpoints/final.pt"}])


def test_dataset_file_refused_but_hash_allowed():
    with pytest.raises(L.LedgerRefused):
        L.check_value("datasets", [{"path": "experiments/sft/sft-v1.jsonl"}])
    L.check_value("datasets", [{"name": "sft", "sha256": "ab" * 32}])  # hashes are fine


def test_credential_refused():
    with pytest.raises(L.LedgerRefused):
        L.check_value("purpose", "token hf_" + "A" * 30)


def test_lifecycle_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "RUNS", tmp_path)
    cfg = Path(L.ROOT / "configs/sw10/qlora_sft.yaml")
    run = L.Run("configs/sw10/qlora_sft.yaml", "test lifecycle")
    run.set_gate(False, ["test reason"])
    run.finish("refused_by_gate")
    import json
    rec = json.loads((run.dir / "run.json").read_text())
    assert rec["status"] == "refused_by_gate" and rec["gate"]["open"] is False
    events = [json.loads(l)["event"] for l in (run.dir / "events.jsonl").read_text().splitlines()]
    assert events[0] == "created" and "gate_refused" in events and events[-1] == "finished"


def test_public_repo_publish_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "RUNS", tmp_path)
    run = L.Run("configs/sw10/qlora_sft.yaml", "publish test")
    with pytest.raises(L.LedgerRefused):
        L.publish(run.run_id, "oledesug-source/silverwing-ml")  # public: must be refused
