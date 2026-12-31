"""SW-R10A: complete tokenizer identity with five separately recorded digests.

The five digests are:
  1. vocab_digest           - canonical vocabulary mapping (token -> id).
  2. merges_digest          - ordered merge list.
  3. config_digest          - version, algorithm, vocab size, special tokens.
  4. encoding_impl_digest   - source text of the encoder implementation selected
                              by ``encoding`` (legacy-boundary-v1 or corrected-v2).
  5. behaviour_digest       - the encoder's output on a fixed probe set, combined
                              with digests 1-4. Catches an encoder change that
                              leaves the vocabulary identical.

Checkpoints record the full identity. Checkpoints that predate the identity
record only ``tokenizer_hash`` (the vocabulary digest). Those are historical
and are bound to ``legacy-boundary-v1``: loading them under any other encoder
is refused, never silently accepted.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import bpe as _bpe
from . import legacy as _legacy
from .tokenizer import (
    DEFAULT_ENCODING_UNVERSIONED,
    ENCODING_CORRECTED_V2,
    ENCODING_LEGACY_V1,
    TokenizerV2,
)

IDENTITY_SCHEMA = "tokenizer-identity-v1"
PROBE_STRINGS = (
    "",
    "a",
    "abc",
    "Algebra generalizes arithmetic: a(b + c) = ab + ac.",
    "x^2 - 5x - 14 = (x - 7)(x + 2)",
    "def f(n):\n    return n * (n - 1)\n",
    "naïve café — 東京 🙂",
    "<|endoftext|>text<|bos|>",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "The quick brown fox jumps over the lazy dog. " * 4,
)
HISTORICAL_LEGACY_VOCAB_DIGEST = "22398c052521a4308f9b8f8a07fd7534dd6b15a5b2aa7d047e17ef74a35c472e"


class TokenizerIdentityError(ValueError):
    """Recorded tokenizer identity does not match the tokenizer supplied."""


def _sha(payload: str | bytes) -> str:
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def encoding_implementation_source(encoding: str) -> str:
    """Return the source text of the encoder selected by ``encoding``."""
    if encoding == ENCODING_LEGACY_V1:
        return inspect.getsource(_legacy.encode_with_merges_legacy_v1)
    if encoding == ENCODING_CORRECTED_V2:
        return inspect.getsource(_bpe.encode_with_merges)
    raise ValueError(f"Unknown tokenizer encoding {encoding!r}")


@dataclass(frozen=True)
class TokenizerIdentity:
    schema: str
    encoding: str
    encoding_version: str
    vocab_digest: str
    merges_digest: str
    config_digest: str
    encoding_impl_digest: str
    behaviour_digest: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def compute_identity(tokenizer: TokenizerV2) -> TokenizerIdentity:
    vocab_digest = tokenizer.digest()
    merges_digest = _sha(_canonical([list(m) for m in tokenizer.merges]))
    config_digest = _sha(
        _canonical(
            {
                "version": tokenizer.version,
                "algorithm": "byte-level-bpe",
                "vocab_size": tokenizer.vocab_size,
                "special_tokens": list(tokenizer.special_tokens),
            }
        )
    )
    encoding_impl_digest = _sha(encoding_implementation_source(tokenizer.encoding))
    probe = [tokenizer.encode(text) for text in PROBE_STRINGS]
    behaviour_digest = _sha(
        _canonical(
            {
                "vocab": vocab_digest,
                "merges": merges_digest,
                "config": config_digest,
                "encoding": tokenizer.encoding,
                "encoding_impl": encoding_impl_digest,
                "probe": probe,
            }
        )
    )
    return TokenizerIdentity(
        schema=IDENTITY_SCHEMA,
        encoding=tokenizer.encoding,
        encoding_version=tokenizer.encoding,
        vocab_digest=vocab_digest,
        merges_digest=merges_digest,
        config_digest=config_digest,
        encoding_impl_digest=encoding_impl_digest,
        behaviour_digest=behaviour_digest,
    )


def legacy_identity_for_historical(vocab_digest: str) -> dict[str, str]:
    """Identity implied for a checkpoint that predates identity recording."""
    return {"schema": "tokenizer-identity-implied", "encoding": DEFAULT_ENCODING_UNVERSIONED, "vocab_digest": vocab_digest}


def check_compatible(recorded: dict[str, Any] | None, recorded_vocab_hash: str | None, tokenizer: TokenizerV2) -> TokenizerIdentity:
    """Raise :class:`TokenizerIdentityError` unless ``tokenizer`` matches the recording.

    ``recorded`` is the full identity dict stored in a checkpoint (may be absent).
    ``recorded_vocab_hash`` is the legacy ``tokenizer_hash`` field.
    """
    current = compute_identity(tokenizer)
    if recorded is None:
        # Historical checkpoint: only the vocabulary hash is known. It must be
        # the historical vocabulary AND the tokenizer must use the historical encoder.
        if recorded_vocab_hash != HISTORICAL_LEGACY_VOCAB_DIGEST:
            raise TokenizerIdentityError("unversioned checkpoint has an unknown tokenizer_hash")
        if tokenizer.encoding != ENCODING_LEGACY_V1:
            raise TokenizerIdentityError(
                "historical checkpoint (no identity recorded) requires legacy-boundary-v1; "
                f"got {tokenizer.encoding}"
            )
        if current.vocab_digest != recorded_vocab_hash:
            raise TokenizerIdentityError("vocabulary does not match historical tokenizer_hash")
        return current
    for key in ("schema", "encoding", "vocab_digest", "merges_digest", "config_digest",
                "encoding_impl_digest", "behaviour_digest"):
        if recorded.get(key) != getattr(current, key):
            raise TokenizerIdentityError(f"tokenizer identity mismatch on {key}")
    return current
