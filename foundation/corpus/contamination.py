"""Contamination detection against held-out benchmark material (SW-R08J).

A training document is contaminated when any of the following holds:

* **exact** — its raw text equals a benchmark prompt;
* **normalized** — its normalized token sequence equals a benchmark prompt;
* **near_duplicate** — Jaccard similarity of n-gram sets with a benchmark
  prompt is at least ``near_duplicate_threshold``;
* **answer** — a benchmark answer (at least ``answer_min_tokens`` tokens)
  appears as a contiguous token span, or the document equals the answer;
* **ngram_overlap** — the fraction of the document's n-grams present in one
  benchmark is at least ``threshold``.

Qualification is fail-closed: an audit or report over an empty benchmark
registry raises :class:`ContaminationAuditError`. It never reports success
because nothing was registered. Memory is bounded by ``max_items`` and
``max_benchmark_ngrams``; exceeding either raises :class:`ContaminationLimitError`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .schema import DocumentRecord

TOKEN_RE = re.compile(r"[a-z0-9]+")


class ContaminationAuditError(RuntimeError):
    """The audit cannot pass: no benchmark registered or audit otherwise invalid."""


class ContaminationLimitError(ValueError):
    """A configured memory limit for benchmark registration was exceeded."""


def normalize_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Verdict:
    contaminated: bool
    reasons: tuple[str, ...]
    max_ngram_ratio: float
    matched_items: tuple[str, ...]
    truncated: bool


@dataclass
class _Item:
    item_id: str
    benchmark: str
    tokens: tuple[str, ...]
    grams: frozenset[tuple[str, ...]]
    answer_tokens: tuple[str, ...] | None


@dataclass
class ContaminationDetector:
    n: int = 8
    threshold: float = 0.6
    max_document_ngrams: int = 5000
    max_benchmark_ngrams: int = 2_000_000
    max_items: int = 100_000
    near_duplicate_threshold: float = 0.8
    answer_min_tokens: int = 4
    require_benchmarks: bool = False

    _benchmarks: dict[str, set[tuple[str, ...]]] = field(default_factory=dict)
    _items: dict[str, _Item] = field(default_factory=dict)
    _prompt_digests: dict[str, str] = field(default_factory=dict)  # raw sha -> item_id
    _normalized_digests: dict[str, str] = field(default_factory=dict)  # token sha -> item_id
    _gram_index: dict[tuple[str, ...], list[str]] = field(default_factory=lambda: defaultdict(list))
    _union_cache: set[tuple[str, ...]] | None = None
    _total_ngrams: int = 0

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #

    def _charge(self, count: int) -> None:
        if self._total_ngrams + count > self.max_benchmark_ngrams:
            raise ContaminationLimitError(
                f"benchmark n-gram limit {self.max_benchmark_ngrams} would be exceeded"
            )
        self._total_ngrams += count

    def add_benchmark(self, text: str, name: str = "benchmark") -> None:
        """Register a whole benchmark text as a named n-gram set."""
        grams = set(ngrams(normalize_tokens(text), self.n))
        existing = self._benchmarks.get(name, set())
        self._charge(len(grams - existing))
        self._benchmarks[name] = existing | grams
        self._union_cache = None

    def add_item(
        self,
        prompt: str,
        *,
        benchmark: str = "benchmark",
        answer: str | None = None,
        item_id: str | None = None,
    ) -> str:
        """Register one benchmark prompt (and optional answer) for matching."""
        if len(self._items) >= self.max_items:
            raise ContaminationLimitError(f"benchmark item limit {self.max_items} exceeded")
        tokens = tuple(normalize_tokens(prompt))
        if not tokens:
            raise ValueError("benchmark prompt has no normalizable tokens")
        iid = item_id or f"{benchmark}:{len(self._items)}"
        if iid in self._items:
            raise ValueError(f"duplicate benchmark item id: {iid}")
        grams = frozenset(ngrams(list(tokens), self.n))
        answer_tokens = tuple(normalize_tokens(answer)) if answer else None
        self._charge(len(grams))
        self._items[iid] = _Item(iid, benchmark, tokens, grams, answer_tokens or None)
        self._prompt_digests.setdefault(_digest(prompt), iid)
        self._normalized_digests.setdefault(_digest(" ".join(tokens)), iid)
        for gram in grams:
            self._gram_index[gram].append(iid)
        self._benchmarks.setdefault(benchmark, set()).update(grams)
        self._union_cache = None
        return iid

    def add_items(self, rows: Iterable[dict], *, benchmark: str) -> int:
        count = 0
        for row in rows:
            self.add_item(
                row["prompt"],
                benchmark=benchmark,
                answer=row.get("answer") or row.get("reference"),
                item_id=str(row.get("item_id")) if row.get("item_id") is not None else None,
            )
            count += 1
        return count

    # ------------------------------------------------------------------ #
    # Registry state
    # ------------------------------------------------------------------ #

    @property
    def benchmark_names(self) -> list[str]:
        return list(self._benchmarks)

    @property
    def item_count(self) -> int:
        return len(self._items)

    @property
    def is_armed(self) -> bool:
        """True only when at least one benchmark (text or item) is registered."""
        return bool(self._benchmarks)

    def _require_armed(self) -> None:
        if not self.is_armed:
            raise ContaminationAuditError(
                "benchmark registry is empty: contamination cannot be audited, so no pass is reported"
            )

    def _union(self) -> set[tuple[str, ...]]:
        if self._union_cache is None:
            merged: set[tuple[str, ...]] = set()
            for grams in self._benchmarks.values():
                merged |= grams
            self._union_cache = merged
        return self._union_cache

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #

    def _sampled(self, text: str) -> tuple[list[tuple[str, ...]], bool]:
        grams = ngrams(normalize_tokens(text), self.n)
        truncated = len(grams) > self.max_document_ngrams
        return grams[: self.max_document_ngrams], truncated

    def contamination_ratio(self, text: str) -> float:
        sampled, _ = self._sampled(text)
        if not sampled:
            return 0.0
        union = self._union()
        return sum(1 for gram in sampled if gram in union) / len(sampled)

    def per_benchmark_ratios(self, text: str) -> dict[str, float]:
        sampled, _ = self._sampled(text)
        if not sampled:
            return {name: 0.0 for name in self._benchmarks}
        return {
            name: sum(1 for gram in sampled if gram in grams) / len(sampled)
            for name, grams in self._benchmarks.items()
        }

    def assess(self, record: DocumentRecord) -> Verdict:
        """Full verdict with reasons. Raises when no benchmark is registered."""
        self._require_armed()
        text = record.text
        tokens = normalize_tokens(text)
        joined = " ".join(tokens)
        reasons: list[str] = []
        matched: list[str] = []

        raw_hit = self._prompt_digests.get(_digest(text))
        if raw_hit is not None:
            reasons.append("exact")
            matched.append(raw_hit)
        norm_hit = self._normalized_digests.get(_digest(joined))
        if norm_hit is not None and norm_hit not in matched:
            reasons.append("normalized")
            matched.append(norm_hit)

        sampled, truncated = self._sampled(text)
        doc_grams = set(sampled)
        candidates: dict[str, int] = defaultdict(int)
        for gram in doc_grams:
            for iid in self._gram_index.get(gram, ()):
                candidates[iid] += 1
        for iid, shared in candidates.items():
            item = self._items[iid]
            union_size = len(doc_grams) + len(item.grams) - shared
            if union_size and shared / union_size >= self.near_duplicate_threshold:
                if "near_duplicate" not in reasons:
                    reasons.append("near_duplicate")
                if iid not in matched:
                    matched.append(iid)
                break

        for iid, item in self._items.items():
            if item.answer_tokens is None:
                continue
            ans = " ".join(item.answer_tokens)
            if joined == ans:
                reasons.append("answer_only")
                matched.append(iid)
                break
            if len(item.answer_tokens) >= self.answer_min_tokens and f" {ans} " in f" {joined} ":
                reasons.append("answer")
                matched.append(iid)
                break

        ratio = self.contamination_ratio(text)
        if sampled and ratio >= self.threshold:
            reasons.append("ngram_overlap")

        unique_reasons = tuple(dict.fromkeys(reasons))
        return Verdict(
            contaminated=bool(unique_reasons),
            reasons=unique_reasons,
            max_ngram_ratio=ratio,
            matched_items=tuple(dict.fromkeys(matched)),
            truncated=truncated,
        )

    def is_contaminated(self, record: DocumentRecord) -> bool:
        if not self.is_armed:
            if self.require_benchmarks:
                self._require_armed()
            return False
        return self.assess(record).contaminated

    def filter(self, records: Iterable[DocumentRecord]) -> tuple[list[DocumentRecord], int, list[DocumentRecord]]:
        if self.require_benchmarks:
            self._require_armed()
        kept, dropped, flagged = [], 0, []
        for record in records:
            if self.is_contaminated(record):
                dropped += 1
                flagged.append(record)
            else:
                kept.append(record)
        return kept, dropped, flagged

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #

    def report(self, records: Iterable[DocumentRecord]) -> dict:
        self._require_armed()
        stats = {name: {"checked": 0, "max_ratio": 0.0, "over_threshold": 0} for name in self._benchmarks}
        flagged = 0
        truncated = 0
        reason_counts: dict[str, int] = defaultdict(int)
        total = 0
        for record in records:
            total += 1
            ratios = self.per_benchmark_ratios(record.text)
            for name, ratio in ratios.items():
                entry = stats[name]
                entry["checked"] += 1
                entry["max_ratio"] = max(entry["max_ratio"], ratio)
                if ratio >= self.threshold:
                    entry["over_threshold"] += 1
            verdict = self.assess(record)
            truncated += int(verdict.truncated)
            if verdict.contaminated:
                flagged += 1
                for reason in verdict.reasons:
                    reason_counts[reason] += 1
        return {
            "n": self.n,
            "threshold": self.threshold,
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "status": "failed" if flagged else "passed",
            "records_checked": total,
            "records_flagged": flagged,
            "reason_counts": dict(sorted(reason_counts.items())),
            "truncated_documents": truncated,
            "registered_items": len(self._items),
            "benchmarks": stats,
        }

    def write_report(self, records: Iterable[DocumentRecord], path: Path | str) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.report(records), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def load_benchmark_jsonl(detector: ContaminationDetector, path: Path | str, *, benchmark: str) -> int:
    """Register prompts (and answers) from a JSONL file with ``prompt`` fields."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return detector.add_items(rows, benchmark=benchmark)


def build_default_detector() -> ContaminationDetector:
    """An unarmed, fail-closed detector. Benchmark content must be registered.

    No benchmark text is embedded in this module: the earlier implementation
    registered a single placeholder string and therefore detected nothing.
    """
    return ContaminationDetector(require_benchmarks=True)
