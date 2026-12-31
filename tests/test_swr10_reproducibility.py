"""SW-R10: reproducibility and regression checks over the recorded evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from foundation.corpus.hashing import dataset_root_digest, split_digest
from foundation.tokenizer import TokenizerV2
from foundation.tokenizer.identity import compute_identity
from foundation.tokenizer.tokenizer import ENCODING_CORRECTED_V2

ROOT = Path(__file__).resolve().parent.parent
R10 = ROOT / "experiments" / "sw-r10"
RELEASE_DIR = ROOT / "experiments" / "releases" / "silverwing-corpus-r10"
HIST_TOK = ROOT / "experiments" / "tokenizer"


def _j(name: str) -> dict:
    return json.loads((R10 / name).read_text(encoding="utf-8"))


def test_release_record_pins_both_renderings():
    rel = _j("SW-R10-CORPUS-RELEASE.json")
    assert rel["renderings"]["as_stored_lf"]["root_digest"].startswith("c1dd7238")
    assert rel["renderings"]["as_stored_lf"]["matches_expected_c1dd7238"] is True
    assert rel["renderings"]["historical_crlf"]["root_digest"].startswith("c0498780")
    assert rel["historical_pin"]["reproduced"] is True
    assert rel["totals"]["records"] == 3196


def test_release_copies_match_recorded_hashes():
    rel = _j("SW-R10-CORPUS-RELEASE.json")
    if not RELEASE_DIR.exists():
        pytest.skip("release copies not present in this checkout")
    for split, info in rel["split_info"].items():
        for rendering, key in (("historical-crlf", "shard_sha256_historical_crlf"), ("as-stored-lf", "shard_sha256_as_stored")):
            data = (RELEASE_DIR / rendering / info["shard"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == info[key], (split, rendering)


def test_release_root_recomputes_from_bytes_when_present():
    if not RELEASE_DIR.exists():
        pytest.skip("release copies not present")
    rel = _j("SW-R10-CORPUS-RELEASE.json")
    paths = {s: [RELEASE_DIR / "historical-crlf" / info["shard"]] for s, info in rel["split_info"].items()}
    assert dataset_root_digest({s: split_digest(p) for s, p in paths.items()}).startswith("c0498780")


def test_tokenizer_identities_recompute_exactly():
    rec = _j("tokenizer-identities.json") if (R10 / "tokenizer-identities.json").exists() else None
    assert rec is not None
    legacy = TokenizerV2.load(HIST_TOK)
    corrected = TokenizerV2(merges=legacy.merges, special_tokens=legacy.special_tokens, version=legacy.version,
                            encoding=ENCODING_CORRECTED_V2)
    assert compute_identity(legacy).to_dict() == rec["legacy_boundary_v1"]
    assert compute_identity(corrected).to_dict() == rec["corrected_v2"]
    assert rec["same_vocabulary"] and rec["behaviour_differs"]


def test_quickstart_is_excluded_and_never_included():
    inv = _j("SW-R10-DATASET-INVENTORY.json")
    assert "experiments/corpus-quickstart/train.0.jsonl" not in inv["included_in_release"]
    q = _j("SW-R10-DATA-QUALITY.json")
    assert q["per_source"]["experiments/corpus-quickstart/train.0.jsonl"]["decision"].startswith("EXCLUDED")


def test_no_split_leakage_recorded():
    q = _j("SW-R10-DATA-QUALITY.json")
    assert q["release_split_leakage"]["exact_key_overlap_across_splits"] == 0
    assert q["release_split_leakage"]["near_duplicate_train_vs_heldout_pairs"] == 0


def test_benchmarks_never_in_training_pools():
    pool = _j("SW-R10-USABLE-POOL.json")
    for name, p in pool["pools"].items():
        assert not any(f.startswith("benchmarks/") for f in p["source_files"]), name


def test_arithmetic_verifier_regression_on_release_corpus():
    from foundation.corpus.quality import verify_arithmetic_claims

    path = ROOT / "experiments" / "corpus" / "train.0.jsonl"
    if not path.exists():
        pytest.skip("corpus bytes not present")
    total = wrong = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        res = verify_arithmetic_claims(json.loads(line)["text"])
        total += res["claims_checked"]
        wrong += res["claims_wrong"]
    assert total > 3000
    assert wrong / total < 0.01, (wrong, total)


def test_registry_has_no_production_qualified_entries():
    reg = _j("SW-R10-MODEL-AND-DATA-REGISTRY.json")
    assert reg["production_qualified"] == []
    tiers = set(reg["tiers"])
    for m in reg["models"]:
        assert m["tier"] in tiers
        assert not m["qualification"].startswith("Q4") and not m["qualification"].startswith("Q5")
    ids = [m["registry_id"] for m in reg["models"]] + [d["registry_id"] for d in reg["datasets"]]
    assert len(ids) == len(set(ids))


def test_gate_does_not_overclaim():
    gate = _j("SW-R10-COMPLETION-GATE.json")
    assert gate["claims"]["intelligence_qualified"] is False
    assert gate["claims"]["production_ready"] is False
    assert gate["claims"]["training_started"] is False
    if any(not v["status"].startswith("PASS") for v in gate["requirements"].values()):
        assert gate["overall_status"] == "INCOMPLETE"


def test_checkpoint_catalogue_has_no_recovered_entries():
    cat = _j("SW-R10-CHECKPOINT-RECOVERY.json")
    assert cat["summary"]["recovered_verified"] == 0
    assert cat["summary"]["missing"] + cat["summary"]["synthetic_test_only"] == 30
    assert cat["unique_file_count"] == 29
    assert cat["duplicate_references"] == ["sw10-ckpt-11"]
