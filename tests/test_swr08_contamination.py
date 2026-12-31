"""SW-R08J: contamination detection against registered benchmark content."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from foundation.corpus.contamination import (
    ContaminationAuditError,
    ContaminationDetector,
    ContaminationLimitError,
    build_default_detector,
    load_benchmark_jsonl,
)
from foundation.corpus.schema import DocumentRecord, Provenance

PROMPT = (
    "A train leaves the station at nine in the morning travelling at sixty kilometres "
    "per hour while a second train leaves the same station two hours later travelling "
    "at eighty kilometres per hour along the same track. How many kilometres from the "
    "station will the second train overtake the first one assuming both trains keep "
    "their constant speeds for the entire journey without any stops or delays on the way"
)


def rec(doc_id: str, text: str) -> DocumentRecord:
    return DocumentRecord.build(
        document_id=doc_id,
        text=text,
        provenance=Provenance(source_id="t", source_type="manual", domain="math", language="en"),
    )


def armed(**kwargs) -> ContaminationDetector:
    detector = ContaminationDetector(n=8, threshold=0.6, **kwargs)
    detector.add_item(PROMPT, benchmark="held-out-math", answer="480 kilometres", item_id="q1")
    return detector


# --------------------------------------------------------------------------- #
# Contaminated examples are detected
# --------------------------------------------------------------------------- #


def test_exact_prompt_duplicate_detected() -> None:
    verdict = armed().assess(rec("d", PROMPT))
    assert verdict.contaminated and "exact" in verdict.reasons
    assert verdict.matched_items == ("q1",)


def test_normalized_duplicate_detected() -> None:
    noisy = PROMPT.upper().replace(" ", "   ").replace(".", "!!!").replace(",", " ,")
    verdict = armed().assess(rec("d", noisy))
    assert verdict.contaminated
    assert "normalized" in verdict.reasons
    assert "exact" not in verdict.reasons


def test_near_duplicate_detected() -> None:
    long_prompt = " ".join(f"w{i}" for i in range(200))
    detector = ContaminationDetector(n=8, threshold=1.1)  # isolate the near-duplicate rule
    detector.add_item(long_prompt, benchmark="b", item_id="long")
    edited = long_prompt.replace("w100", "changed")
    verdict = detector.assess(rec("d", edited))
    assert verdict.contaminated
    assert verdict.reasons == ("near_duplicate",)


def test_answer_only_duplicate_detected() -> None:
    detector = ContaminationDetector(n=8, threshold=1.1)
    detector.add_item("What is seventeen times two?", benchmark="b", answer="34", item_id="a1")
    verdict = detector.assess(rec("d", "34"))
    assert verdict.contaminated and "answer_only" in verdict.reasons


def test_answer_embedded_in_document_detected() -> None:
    detector = ContaminationDetector(n=8, threshold=1.1, answer_min_tokens=4)
    detector.add_item("Name the capital", benchmark="b", answer="the capital is Paris France", item_id="a2")
    verdict = detector.assess(rec("d", "Study notes: the capital is Paris France and nothing else."))
    assert verdict.contaminated and "answer" in verdict.reasons


def test_short_answer_not_matched_as_embedded() -> None:
    """Short answers only match as whole documents, to avoid flagging common numbers."""
    detector = ContaminationDetector(n=8, threshold=1.1, answer_min_tokens=4)
    detector.add_item("Count the items", benchmark="b", answer="7", item_id="a3")
    verdict = detector.assess(rec("d", "There were 7 items in the 2019 report about trade."))
    assert "answer" not in verdict.reasons and not verdict.contaminated


def test_ngram_overlap_detected_over_threshold() -> None:
    detector = ContaminationDetector(n=3, threshold=0.5)
    detector.add_benchmark("alpha beta gamma delta epsilon", name="suite")
    doc = rec("d", "alpha beta gamma delta epsilon alpha beta gamma delta epsilon")
    verdict = detector.assess(doc)
    assert verdict.contaminated and "ngram_overlap" in verdict.reasons


# --------------------------------------------------------------------------- #
# Unrelated and boundary records
# --------------------------------------------------------------------------- #


def test_unrelated_record_is_clean() -> None:
    verdict = armed().assess(rec("c", "Photosynthesis converts light energy into chemical energy in plants."))
    assert not verdict.contaminated and verdict.reasons == ()


def test_empty_document_is_clean() -> None:
    assert not armed().assess(rec("e", "   ")).contaminated


def test_per_benchmark_ratios_are_independent() -> None:
    """Regression: the previous implementation shadowed `grams` and returned 1.0 everywhere."""
    detector = ContaminationDetector(n=3, threshold=0.5)
    detector.add_benchmark("one two three four five six", name="math")
    detector.add_benchmark("alpha beta gamma delta", name="code")
    ratios = detector.per_benchmark_ratios("one two three four five six seven eight nine ten")
    assert ratios["math"] == 0.5  # 4 of 8 document trigrams occur in the math benchmark
    assert ratios["code"] == 0.0


def test_contamination_ratio_is_fraction_not_binary() -> None:
    detector = ContaminationDetector(n=3, threshold=0.5)
    detector.add_benchmark("one two three four", name="x")
    ratio = detector.contamination_ratio("one two three four " + " ".join(f"z{i}" for i in range(40)))
    assert 0.0 < ratio < 0.5


# --------------------------------------------------------------------------- #
# Fail-closed qualification
# --------------------------------------------------------------------------- #


def test_empty_registry_audit_fails_closed(tmp_path: Path) -> None:
    detector = ContaminationDetector()
    records = [rec("a", "anything")]
    with pytest.raises(ContaminationAuditError):
        detector.report(records)
    with pytest.raises(ContaminationAuditError):
        detector.write_report(records, tmp_path / "c.json")
    assert not (tmp_path / "c.json").exists()


def test_required_registry_blocks_filtering_when_empty() -> None:
    detector = build_default_detector()
    with pytest.raises(ContaminationAuditError):
        detector.is_contaminated(rec("a", "text"))
    with pytest.raises(ContaminationAuditError):
        detector.filter([rec("a", "text")])


def test_unarmed_optional_detector_is_visibly_unaudited() -> None:
    detector = ContaminationDetector()
    assert detector.is_armed is False  # pipeline reports audited=False in this case


def test_report_status_reflects_findings(tmp_path: Path) -> None:
    detector = armed()
    clean_report = detector.report([rec("c", "Photosynthesis in plants.")])
    assert clean_report["status"] == "passed" and clean_report["records_flagged"] == 0
    dirty_report = detector.report([rec("d", PROMPT)])
    assert dirty_report["status"] == "failed"
    assert dirty_report["reason_counts"]["exact"] == 1
    path = detector.write_report([rec("d", PROMPT)], tmp_path / "contamination.json")
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "failed"


# --------------------------------------------------------------------------- #
# Registration, limits and loading
# --------------------------------------------------------------------------- #


def test_max_items_limit_enforced() -> None:
    detector = ContaminationDetector(max_items=2)
    detector.add_item("first benchmark prompt here", benchmark="b")
    detector.add_item("second benchmark prompt here", benchmark="b")
    with pytest.raises(ContaminationLimitError):
        detector.add_item("third benchmark prompt here", benchmark="b")


def test_max_ngram_budget_enforced() -> None:
    detector = ContaminationDetector(n=3, max_benchmark_ngrams=10)
    with pytest.raises(ContaminationLimitError):
        detector.add_benchmark(" ".join(f"t{i}" for i in range(50)), name="big")


def test_duplicate_item_id_rejected() -> None:
    detector = ContaminationDetector()
    detector.add_item("alpha beta gamma delta", benchmark="b", item_id="x")
    with pytest.raises(ValueError):
        detector.add_item("other words here now", benchmark="b", item_id="x")


def test_empty_benchmark_prompt_rejected() -> None:
    with pytest.raises(ValueError):
        ContaminationDetector().add_item("?!  ...", benchmark="b")


def test_load_benchmark_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "bench.jsonl"
    rows = [
        {"item_id": "r1", "prompt": PROMPT, "answer": "480 kilometres"},
        {"item_id": "r2", "prompt": "What is the boiling point of water in celsius at sea level"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    detector = ContaminationDetector(n=8, threshold=0.6)
    assert load_benchmark_jsonl(detector, path, benchmark="held-out") == 2
    assert detector.item_count == 2
    assert detector.assess(rec("d", PROMPT)).contaminated


def test_large_corpus_is_processed_within_bounds() -> None:
    """Scale check: many clean documents against a registry, with the union computed once."""
    detector = armed()
    docs = [rec(f"d{i}", " ".join(f"tok{i}x{j}" for j in range(60))) for i in range(1500)]
    start = time.perf_counter()
    kept, dropped, _ = detector.filter(docs)
    elapsed = time.perf_counter() - start
    assert dropped == 0 and len(kept) == 1500
    assert elapsed < 30, f"filtering 1500 documents took {elapsed:.1f}s"
    assert detector._union_cache is not None  # cached, not rebuilt per gram


def test_large_contaminated_document_is_truncated_explicitly() -> None:
    detector = ContaminationDetector(n=3, threshold=0.5, max_document_ngrams=20)
    detector.add_benchmark("alpha beta gamma", name="x")
    big = " ".join(f"w{i}" for i in range(500))
    verdict = detector.assess(rec("d", "alpha beta gamma " + big))
    assert verdict.truncated is True
