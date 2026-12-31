"""SW-R09C: versioned tokenizer encodings and historical reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundation.tokenizer import TokenizerV2
from foundation.tokenizer.bpe import encode_with_merges
from foundation.tokenizer.legacy import encode_with_merges_legacy_v1
from foundation.tokenizer.tokenizer import ENCODING_CORRECTED_V2, ENCODING_LEGACY_V1

ROOT = Path(__file__).resolve().parent.parent
PROD = ROOT / "experiments" / "tokenizer"
CORPUS_TRAIN = ROOT / "experiments" / "corpus" / "train.0.jsonl"
HISTORICAL_TRAIN_TOKENS = 340014  # experiments/checkpoints/training_report.json


def _tok(encoding: str) -> TokenizerV2:
    return TokenizerV2(merges=[("a", "b"), ("ab", "c")], encoding=encoding)


def test_legacy_reproduces_historical_defect_and_corrected_does_not():
    pr = {("a", "b"): 0, ("ab", "c"): 1}
    tr = {"ab": 0, "abc": 1}
    assert encode_with_merges_legacy_v1("abc", pr, tr) == [260, 103]
    assert encode_with_merges("abc", pr, tr) == [261]


def test_encoding_selects_algorithm():
    assert _tok(ENCODING_LEGACY_V1).encode("abc") == [260, 103]
    assert _tok(ENCODING_CORRECTED_V2).encode("abc") == [261]


def test_unknown_encoding_rejected():
    with pytest.raises(ValueError):
        _tok("tokenizer-v9")


def test_encoding_does_not_change_vocabulary_identity():
    assert _tok(ENCODING_LEGACY_V1).digest() == _tok(ENCODING_CORRECTED_V2).digest()


def test_new_save_records_encoding_and_round_trips(tmp_path: Path):
    tok = _tok(ENCODING_CORRECTED_V2)
    tok.save(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert cfg["encoding"] == ENCODING_CORRECTED_V2
    assert TokenizerV2.load(tmp_path).encoding == ENCODING_CORRECTED_V2


def test_unversioned_artifact_loads_as_legacy(tmp_path: Path):
    """Artifacts written before SW-R09 have no encoding field and were trained with the historical encoder."""
    _tok(ENCODING_LEGACY_V1).save(tmp_path)
    cfg_path = tmp_path / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    del cfg["encoding"]
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    loaded = TokenizerV2.load(tmp_path)
    assert loaded.encoding == ENCODING_LEGACY_V1
    assert loaded.encode("abc") == [260, 103]


@pytest.mark.skipif(not (PROD / "config.json").exists(), reason="production tokenizer artifact not present")
def test_production_tokenizer_identity_and_encoding():
    tok = TokenizerV2.load(PROD)
    assert tok.digest() == (PROD / "tokenizer_hash").read_text(encoding="utf-8").strip() == \
        "22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e"
    assert tok.encoding == ENCODING_LEGACY_V1


@pytest.mark.skipif(not CORPUS_TRAIN.exists(), reason="recovered corpus not present")
def test_legacy_encoding_reproduces_historical_training_token_count():
    tok = TokenizerV2.load(PROD)
    docs = [json.loads(line)["text"] for line in CORPUS_TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()]
    legacy = sum(len(encode_with_merges_legacy_v1(d, tok.pair_rank, tok.token_rank)) for d in docs)
    assert legacy + len(docs) == HISTORICAL_TRAIN_TOKENS
