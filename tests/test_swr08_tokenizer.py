"""SW-R08B: BPE encoder reference-equivalence regression tests.

Round-trip decoding alone cannot detect a wrong merge order, so every case
compares the actual token IDs produced by ``encode_with_merges`` against a
deliberately simple quadratic reference encoder (repeatedly apply the
lowest-rank adjacent pair, leftmost on ties).
"""

from __future__ import annotations

import random

import pytest

from foundation.tokenizer.bpe import (
    MERGE_BASE,
    NUM_SPECIALS,
    build_ranks,
    encode_with_merges,
    train_bpe,
)


def reference_encode(text: str, merges: list[tuple[str, str]]) -> list[int]:
    pair_rank, token_rank = build_ranks(merges)
    symbols = [chr(b) for b in text.encode("utf-8")]
    while True:
        best: tuple[int, int] | None = None
        for i in range(len(symbols) - 1):
            rank = pair_rank.get((symbols[i], symbols[i + 1]))
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, i)
        if best is None:
            break
        i = best[1]
        symbols[i : i + 2] = [symbols[i] + symbols[i + 1]]
    ids: list[int] = []
    for sym in symbols:
        if len(sym) == 1:
            ids.append(ord(sym) + NUM_SPECIALS)
        else:
            ids.append(MERGE_BASE + token_rank[sym])
    return ids


def fast_encode(text: str, merges: list[tuple[str, str]]) -> list[int]:
    pair_rank, token_rank = build_ranks(merges)
    return encode_with_merges(text, pair_rank, token_rank)


CHAIN = [("a", "b"), ("ab", "c")]  # "abc" -> one token only via a chained merge
MIXED = [("a", "a"), ("b", "b"), ("a", "bb"), ("aa", "bb"), ("e", "e"), ("ee", "e")]
CASES = [
    ("ab", CHAIN),
    ("abc", CHAIN),                # beginning-of-sequence chained merge
    ("xabc", CHAIN),               # internal chained merge
    ("abcy", CHAIN),               # merge at start, trailing symbol
    ("xxabcyy", CHAIN),            # internal, both sides
    ("abcabc", CHAIN),             # repeated chained merges
    ("aaabb", MIXED),              # regression: dead-position heap entry
    ("aaaaa", MIXED),              # overlapping identical pairs
    ("eeeee", MIXED),
    ("bbaabb", MIXED),
    ("", CHAIN),                   # empty input
    ("", []),
    ("z", CHAIN),                  # single symbol, no merge possible
    ("héllo wörld 🚀 中文", CHAIN),  # unicode bytes
]


@pytest.mark.parametrize(("text", "merges"), CASES)
def test_encoder_matches_reference(text: str, merges: list[tuple[str, str]]) -> None:
    assert fast_encode(text, merges) == reference_encode(text, merges)


def test_start_and_end_merges_are_applied() -> None:
    # Expected IDs are asserted explicitly, not only compared to the reference.
    assert fast_encode("abc", CHAIN) == [MERGE_BASE + 1]
    assert fast_encode("abcy", CHAIN) == [MERGE_BASE + 1, ord("y") + NUM_SPECIALS]
    assert fast_encode("xab", CHAIN) == [ord("x") + NUM_SPECIALS, MERGE_BASE + 0]


def test_repeated_symbols_and_overlaps_match_reference() -> None:
    for text in ["aaaa", "aaaaaaa", "bbbbb", "eeeeeeee", "aabbaabb"]:
        assert fast_encode(text, MIXED) == reference_encode(text, MIXED), text


def test_trained_merges_match_reference_on_random_inputs() -> None:
    corpus = [
        "the quick brown fox jumps over the lazy dog " * 20,
        "aaaaabbbbbaaaa" * 10,
    ]
    merges, _ = train_bpe(corpus, vocab_size=600, min_frequency=1)
    rng = random.Random(0)
    alphabet = "abcdefthe ab"
    for _ in range(600):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert fast_encode(text, merges) == reference_encode(text, merges), repr(text)


def test_long_sequence_matches_reference() -> None:
    corpus = ["lorem ipsum dolor sit amet consectetur " * 30]
    merges, _ = train_bpe(corpus, vocab_size=512, min_frequency=1)
    text = "lorem ipsum dolor sit amet consectetur " * 200
    assert fast_encode(text, merges) == reference_encode(text, merges)
