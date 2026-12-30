"""Benchmark-vs-corpus contamination guards with short-prompt handling.

Long items use normalized 8-gram overlap by default.  Items shorter than the
n-gram order use exact contiguous token-sequence matching instead of silently
returning a misleading zero.  The audit is streaming over short items and does
not truncate a long item's n-gram denominator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .dataset import BenchmarkItem
from foundation.corpus.contamination import ngrams, normalize_tokens


def _corpus_records(corpus_dir: str | Path, split: str | None = None) -> Iterable[tuple[str, dict]]:
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus dir not found: {corpus_dir}")
    pattern = f"{split}.*.jsonl" if split else "*.jsonl"
    for shard in sorted(corpus_dir.glob(pattern)):
        for line_number, line in enumerate(shard.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid corpus JSON at {shard}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"corpus record is not an object at {shard}:{line_number}")
            yield shard.name.split(".", 1)[0], record


def build_corpus_fingerprint(corpus_dir: str | Path, split: str | None = "train", n: int = 8, max_items: int | None = None) -> set:
    """Fingerprint normalized n-grams of a sharded corpus split or all splits."""
    if n < 1:
        raise ValueError("n must be positive")
    fingerprint: set = set()
    items = 0
    for _, record in _corpus_records(corpus_dir, split):
        text = record.get("text", "")
        if not isinstance(text, str):
            raise ValueError("corpus text must be a string")
        fingerprint.update(ngrams(normalize_tokens(text), n))
        items += 1
        if max_items is not None and items >= max_items:
            return fingerprint
    return fingerprint


def item_contamination_ratio(item: BenchmarkItem, fingerprint: set, n: int = 8, max_ngrams: int | None = None) -> float:
    """Fraction of an item's n-grams found in a corpus fingerprint.

    ``max_ngrams`` is retained for API compatibility but defaults to no
    truncation.  A short item cannot be assessed with an n-gram fingerprint;
    use :func:`audit_contamination`, which performs sequence matching.
    """
    tokens = normalize_tokens(item.prompt + " " + item.reference)
    if len(tokens) < n:
        return 0.0
    grams = ngrams(tokens, n)
    if not grams:
        return 0.0
    sampled = grams if max_ngrams is None else grams[:max_ngrams]
    hits = sum(1 for gram in sampled if gram in fingerprint)
    return hits / len(sampled) if sampled else 0.0


def _contains_sequence(document: list[str], sequence: list[str]) -> bool:
    if not sequence or len(sequence) > len(document):
        return False
    width = len(sequence)
    return any(document[start : start + width] == sequence for start in range(len(document) - width + 1))


def audit_contamination(
    items: list[BenchmarkItem],
    corpus_dir: str | Path,
    n: int = 8,
    threshold: float = 0.6,
    splits: tuple[str, ...] | None = None,
) -> dict:
    """Return per-item overlap evidence and flagged IDs.

    All requested splits are audited by default, so a held-out benchmark cannot
    be hidden in validation or test data.  Short items are checked for exact
    contiguous normalized token sequences; long items use the full n-gram
    denominator.  No benchmark item is silently skipped.
    """
    if n < 1 or not 0 <= threshold <= 1:
        raise ValueError("invalid n-gram order or threshold")
    split_names = splits or ("train", "validation", "test")
    records = [(split, record) for split in split_names for _, record in _corpus_records(corpus_dir, split)]
    long_items: list[BenchmarkItem] = []
    short_items: list[BenchmarkItem] = []
    item_tokens: dict[str, list[str]] = {}
    for item in items:
        tokens = normalize_tokens(item.prompt + " " + item.reference)
        item_tokens[item.item_id] = tokens
        (long_items if len(tokens) >= n else short_items).append(item)
    fingerprint = set()
    if long_items:
        for _, record in records:
            fingerprint.update(ngrams(normalize_tokens(record.get("text", "")), n))
    short_matches = {item.item_id: False for item in short_items}
    for _, record in records:
        document = normalize_tokens(record.get("text", ""))
        for item in short_items:
            if not short_matches[item.item_id] and _contains_sequence(document, item_tokens[item.item_id]):
                short_matches[item.item_id] = True
    per_item: list[dict] = []
    flagged: dict[str, float] = {}
    for item in items:
        tokens = item_tokens[item.item_id]
        if len(tokens) < n:
            ratio = 1.0 if short_matches[item.item_id] else 0.0
            matched, total, order = int(ratio), max(1, len(tokens)), len(tokens)
        else:
            grams = ngrams(tokens, n)
            hits = sum(1 for gram in grams if gram in fingerprint)
            ratio = hits / len(grams) if grams else 0.0
            matched, total, order = hits, len(grams), n
        is_flagged = ratio >= threshold
        if is_flagged:
            flagged[item.item_id] = ratio
        per_item.append({
            "item_id": item.item_id,
            "ratio": ratio,
            "flagged": is_flagged,
            "matched_ngrams": matched,
            "total_ngrams": total,
            "match_order": order,
            "method": "exact-token-sequence" if len(tokens) < n else "normalized-ngram",
        })
    return {
        "ok": not flagged,
        "n": n,
        "threshold": threshold,
        "splits": list(split_names),
        "corpus_records": len(records),
        "corpus_fingerprint_size": len(fingerprint),
        "items_checked": len(items),
        "flagged_count": len(flagged),
        "flagged_items": flagged,
        "per_item": per_item,
        "method": "short items: exact contiguous normalized tokens; long items: full normalized n-gram overlap",
    }


def flag_contaminated(
    items: list[BenchmarkItem],
    corpus_dir: str | Path,
    n: int = 8,
    threshold: float = 0.6,
) -> dict[str, float]:
    """Return {item_id: ratio} for items overlapping the training corpus."""
    # Preserve the original training-only API while using the stricter audit
    # implementation for consistent short-prompt behavior.
    return audit_contamination(items, corpus_dir, n=n, threshold=threshold, splits=("train",))["flagged_items"]
