"""SW-R10A: tokenizer identity, checkpoint compatibility, and substitution regressions."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from foundation.tokenizer import TokenizerV2
from foundation.tokenizer.identity import (
    HISTORICAL_LEGACY_VOCAB_DIGEST,
    TokenizerIdentityError,
    check_compatible,
    compute_identity,
)
from foundation.tokenizer.tokenizer import ENCODING_CORRECTED_V2, ENCODING_LEGACY_V1
from foundation.training.checkpoint import CheckpointError, check_checkpoint_tokenizer, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "experiments" / "tokenizer"
CORR = ROOT / "experiments" / "tokenizer-corrected-v2"
needs_release = pytest.mark.skipif(not (HIST / "merges.json").exists(), reason="production tokenizer not present")


def _tok(encoding: str) -> TokenizerV2:
    return TokenizerV2(merges=[("a", "b"), ("ab", "c")], encoding=encoding)


def test_default_encoding_for_new_tokenizers_is_corrected_v2():
    assert TokenizerV2(merges=[("a", "b")]).encoding == ENCODING_CORRECTED_V2


def test_tokenizer_config_explicitly_selects_corrected_v2():
    import yaml

    cfg = yaml.safe_load((ROOT / "configs" / "tokenizer.yaml").read_text(encoding="utf-8"))
    assert cfg["tokenizer"]["encoding"] == ENCODING_CORRECTED_V2


def test_five_digests_present_and_distinct_roles():
    ident = compute_identity(_tok(ENCODING_LEGACY_V1)).to_dict()
    for key in ("vocab_digest", "merges_digest", "config_digest", "encoding_impl_digest", "behaviour_digest"):
        assert len(ident[key]) == 64, key
    assert len({ident[k] for k in ("vocab_digest", "merges_digest", "config_digest", "encoding_impl_digest", "behaviour_digest")}) == 5


def test_same_vocabulary_different_encoder_is_detected():
    """Accidental substitution: identical vocabulary, different encoder must not pass as equal."""
    legacy = compute_identity(_tok(ENCODING_LEGACY_V1))
    corrected = compute_identity(_tok(ENCODING_CORRECTED_V2))
    assert legacy.vocab_digest == corrected.vocab_digest
    assert legacy.merges_digest == corrected.merges_digest
    assert legacy.encoding_impl_digest != corrected.encoding_impl_digest
    assert legacy.behaviour_digest != corrected.behaviour_digest


@needs_release
def test_production_vocabulary_matches_historical_digest():
    assert compute_identity(TokenizerV2.load(HIST)).vocab_digest == HISTORICAL_LEGACY_VOCAB_DIGEST


@needs_release
def test_production_tokenizer_loads_as_legacy_and_corrected_release_is_reproducible():
    legacy = TokenizerV2.load(HIST)
    assert legacy.encoding == ENCODING_LEGACY_V1
    recorded = json.loads((ROOT / "experiments" / "sw-r10" / "tokenizer-identities.json").read_text())
    assert recorded["corrected_v2"] == compute_identity(TokenizerV2.load(CORR)).to_dict()
    assert recorded["legacy_boundary_v1"] == compute_identity(legacy).to_dict()


def test_historical_checkpoint_accepted_only_under_legacy():
    legacy = _tok(ENCODING_LEGACY_V1)
    # vocab hash is historical only for the production vocabulary; use the real one
    prod = TokenizerV2(merges=_prod_merges(), encoding=ENCODING_LEGACY_V1) if (HIST / "merges.json").exists() else None
    if prod is None:
        pytest.skip("production tokenizer not present")
    check_compatible(None, HISTORICAL_LEGACY_VOCAB_DIGEST, prod)
    with pytest.raises(TokenizerIdentityError, match="requires legacy"):
        check_compatible(None, HISTORICAL_LEGACY_VOCAB_DIGEST,
                         TokenizerV2(merges=prod.merges, encoding=ENCODING_CORRECTED_V2))
    assert legacy is not None


def _prod_merges():
    return [tuple(p) for p in json.loads((HIST / "merges.json").read_text(encoding="utf-8"))]


def test_unknown_unversioned_hash_rejected():
    with pytest.raises(TokenizerIdentityError, match="unknown tokenizer_hash"):
        check_compatible(None, "0" * 64, _tok(ENCODING_LEGACY_V1))


def test_recorded_identity_must_match_exactly():
    tok = _tok(ENCODING_CORRECTED_V2)
    rec = compute_identity(tok).to_dict()
    check_compatible(rec, rec["vocab_digest"], tok)
    tampered = copy.deepcopy(rec)
    tampered["behaviour_digest"] = "f" * 64
    with pytest.raises(TokenizerIdentityError, match="behaviour_digest"):
        check_compatible(tampered, rec["vocab_digest"], tok)
    with pytest.raises(TokenizerIdentityError, match="encoding"):
        check_compatible(rec, rec["vocab_digest"], _tok(ENCODING_LEGACY_V1))


def test_checkpoint_round_trip_enforces_identity(tmp_path: Path):
    tok = _tok(ENCODING_CORRECTED_V2)
    ident = compute_identity(tok).to_dict()
    model = torch.nn.Linear(2, 2)
    path = save_checkpoint(tmp_path, step=1, model=model, optimizer=None, run_id="t", config_digest="c",
                           tokenizer_hash=ident["vocab_digest"], dataset_hash=None, git_commit="x",
                           tokenizer_identity=ident)
    ckpt = torch.load(path, weights_only=False, map_location="cpu")
    check_checkpoint_tokenizer(ckpt, tok)
    with pytest.raises(CheckpointError):
        check_checkpoint_tokenizer(ckpt, _tok(ENCODING_LEGACY_V1))


def test_legacy_checkpoint_without_identity_refused_for_corrected(tmp_path: Path):
    ckpt = {"tokenizer_hash": HISTORICAL_LEGACY_VOCAB_DIGEST}
    with pytest.raises(CheckpointError):
        check_checkpoint_tokenizer(ckpt, _tok(ENCODING_CORRECTED_V2))
