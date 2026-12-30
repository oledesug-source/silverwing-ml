#!/usr/bin/env python3
"""Build and independently validate the SW-R02 corrected math corpus.

The original ``experiments/raw-math`` and ``experiments/corpus`` trees are
read-only inputs.  The corrected release is written only below
``experiments/swr02`` and is refused if it already exists unless --force is
 explicitly supplied for an SW-R02-owned output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foundation.corpus.schema import DocumentRecord, Provenance, SplitOptions
from foundation.corpus.split import Splitter
from foundation.corpus.storage import ShardWriter
from foundation.corpus.verify import verify_dataset
from foundation.math_corpus import MathCorpusConfig, generate_math_corpus
from foundation.tokenizer import TokenizerV2
from silverwing_platform.math_engine import MathEngine, answers_equivalent

RAW_DIR = ROOT / "experiments/raw-math"
ORIGINAL_CORPUS = ROOT / "experiments/corpus"
CORRECTED_RAW = ROOT / "experiments/swr02/math-corrected-raw"
CORRECTED_CORPUS = ROOT / "experiments/swr02/math-corrected-corpus"
EVAL_DIR = ROOT / "experiments/eval"
ROUNDING_RULE = {
    "percentages": "Compute p% of x as Fraction(p*x, 100); emit an integer when denominator is 1, otherwise the lowest-term fraction n/d. Never round implicitly.",
    "integrals": "Integrate each term exactly; a constant c integrates to c*x. Preserve exact rational coefficients and add C for indefinite integrals.",
    "general": "No binary floating-point rounding is used for corpus answers. Any future explicitly requested decimal rounding must be separate, documented, and half-up.",
}


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def file_hashes(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.rglob("*")) if path.is_file()}


def parse_document(text: str) -> list[dict[str, str]]:
    """Extract the eight independently checkable problems in a raw document."""
    try:
        worked = text.split("## Worked Examples\n", 1)[1].split("\n## Exercises", 1)[0]
        exercises = text.split("## Exercises\n", 1)[1].split("\n## Answer Key", 1)[0]
        key = text.split("## Answer Key\n", 1)[1]
    except IndexError as exc:
        raise ValueError("raw document is missing a required section") from exc
    items = [
        {"kind": "worked", "index": int(match.group(1)), "question": match.group(2), "answer": match.group(4)}
        for match in re.finditer(
            r"(?m)^(\d+)\. ([^\n]+)\n   Solution: ([^\n]+)\n   Answer: ([^\n]+)", worked
        )
    ]
    questions = re.findall(r"(?m)^\d+\. ([^\n]+)", exercises)
    answers = re.findall(r"(?m)^\d+\. ([^\n]+)", key)
    if len(questions) != len(answers):
        raise ValueError("exercise and answer-key counts differ")
    items.extend(
        {"kind": "exercise", "index": index + 1, "question": question, "answer": answer}
        for index, (question, answer) in enumerate(zip(questions, answers))
    )
    if len(items) != 8:
        raise ValueError(f"expected eight problems, found {len(items)}")
    return items


def validate_raw(root: Path, engine: MathEngine) -> dict:
    counts: Counter[str] = Counter()
    by_topic: Counter[str] = Counter()
    incorrect: list[dict] = []
    errors: list[dict] = []
    documents = 0
    for path in sorted(root.glob("*.txt")):
        topic = path.name.rsplit("_", 1)[0]
        documents += 1
        for item in parse_document(path.read_text(encoding="utf-8")):
            counts["problems"] += 1
            by_topic[topic] += 1
            try:
                result = engine.solve(item["question"], topic)
                correct = answers_equivalent(item["answer"], result.answer)
                counts["correct" if correct else "incorrect"] += 1
                if not correct and len(incorrect) < 2000:
                    incorrect.append({
                        "file": path.name,
                        "topic": topic,
                        "kind": item["kind"],
                        "index": item["index"],
                        "question": item["question"],
                        "expected": item["answer"],
                        "computed": result.answer,
                        "method": result.method,
                    })
            except Exception as exc:
                counts["unsupported"] += 1
                errors.append({"file": path.name, "question": item["question"], "error": f"{type(exc).__name__}: {exc}"})
    return {
        "documents": documents,
        "problems": counts["problems"],
        "correct": counts["correct"],
        "incorrect": counts["incorrect"],
        "unsupported": counts["unsupported"],
        "problems_by_topic": dict(sorted(by_topic.items())),
        "incorrect_examples": incorrect,
        "errors": errors,
        "ok": counts["problems"] > 0 and counts["unsupported"] == 0 and counts["incorrect"] == 0,
    }


def compare_raw(original: Path, corrected: Path) -> dict:
    original_files = sorted(original.glob("*.txt"))
    corrected_files = sorted(corrected.glob("*.txt"))
    if [p.name for p in original_files] != [p.name for p in corrected_files]:
        raise ValueError("corrected raw file set differs from original")
    changed_documents = 0
    changed_answers = 0
    question_changes: list[dict] = []
    for before, after in zip(original_files, corrected_files):
        before_text, after_text = before.read_text(encoding="utf-8"), after.read_text(encoding="utf-8")
        before_items, after_items = parse_document(before_text), parse_document(after_text)
        if [item["question"] for item in before_items] != [item["question"] for item in after_items]:
            question_changes.append(before.name)
        document_changed = False
        for old, new in zip(before_items, after_items):
            if old["answer"] != new["answer"]:
                changed_answers += 1
                document_changed = True
        if before_text != after_text:
            changed_documents += 1
            if not document_changed:
                # Solution-only changes are allowed and counted separately.
                pass
    if question_changes:
        raise ValueError(f"question text changed in {question_changes[:5]}")
    return {"documents_compared": len(original_files), "changed_documents": changed_documents, "changed_answers": changed_answers, "question_text_changes": question_changes}


def build_release(corrected_raw: Path, output: Path, tokenizer: TokenizerV2, config: MathCorpusConfig) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty SW-R02 output: {output}")
    records: list[DocumentRecord] = []
    for path in sorted(corrected_raw.glob("*.txt")):
        topic, index = path.stem.rsplit("_", 1)
        text = path.read_text(encoding="utf-8").strip()
        provenance = Provenance(
            source_id="math-corrected-swr02",
            source_type="math",
            domain="math",
            language="en",
            collection_timestamp="2026-12-30T00:00:00+00:00",
            parent_document=f"experiments/raw-math/{path.name}",
            processing_version="swr02-math-corrected-v2",
        )
        record = DocumentRecord.build(
            document_id=f"swr02-math-{topic}-{index}",
            text=text,
            provenance=provenance,
        )
        record.token_count = len(tokenizer.encode(text))
        record.flags = {
            "original_document": path.name,
            "original_sha256": hashlib.sha256((RAW_DIR / path.name).read_bytes()).hexdigest(),
            "correction_rules": ["exact-rational-percentage", "exact-termwise-integration"],
            "generator_config_digest": config.digest(),
        }
        records.append(record)
    if len(records) != config.total_documents:
        raise ValueError(f"expected {config.total_documents} records, found {len(records)}")
    splits = Splitter(SplitOptions(train=0.96, validation=0.02, test=0.02)).split(records)
    manifest = ShardWriter(output, dataset_name="silverwing-swr02-math-corrected-v2").write(splits)
    manifest["created_at"] = "2026-12-30T00:00:00+00:00"
    manifest["swr02"] = {
        "source_raw_dir": str(RAW_DIR.relative_to(ROOT)),
        "corrected_raw_dir": str(corrected_raw.relative_to(ROOT)),
        "rounding_rules": ROUNDING_RULE,
        "tokenizer_hash": tokenizer.digest(),
        "generator_config_digest": config.digest(),
        "original_raw_tree_sha256": tree_sha256(RAW_DIR),
        "corrected_raw_tree_sha256": tree_sha256(corrected_raw),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    verification = verify_dataset(output, expected_dataset_hash=manifest["dataset_hash"])
    if not verification.ok:
        raise ValueError(f"corrected dataset verification failed: {verification.to_dict()}")
    return {"manifest": manifest, "verification": verification.to_dict(), "records": len(records), "splits": {name: len(rows) for name, rows in splits.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="allow replacing only the SW-R02-owned output directories")
    args = parser.parse_args()
    os.chdir(ROOT)
    if (CORRECTED_RAW.exists() and any(CORRECTED_RAW.iterdir())) or (CORRECTED_CORPUS.exists() and any(CORRECTED_CORPUS.iterdir())):
        if not args.force:
            raise SystemExit("SW-R02 outputs already exist; refusing to overwrite without --force")
        # Do not recursively delete unrelated data.  The script only accepts
        # these exact owned paths and removes their known generated files.
        for directory in (CORRECTED_RAW, CORRECTED_CORPUS):
            if directory.exists():
                for path in directory.iterdir():
                    if path.is_file() or path.is_symlink():
                        path.unlink()
                    else:
                        raise SystemExit(f"refusing to remove directory {path}")
    original_raw_hash = tree_sha256(RAW_DIR)
    original_corpus_hash = tree_sha256(ORIGINAL_CORPUS)
    original_raw_files = file_hashes(RAW_DIR)
    engine = MathEngine()
    print("validating original raw corpus", flush=True)
    original_validation = validate_raw(RAW_DIR, engine)
    print(f"original: {original_validation}", flush=True)
    base = MathCorpusConfig.from_yaml(ROOT / "configs/math_corpus.yaml")
    config = replace(
        base,
        version="math-corpus-swr02-v2",
        staging_dir=str(CORRECTED_RAW.relative_to(ROOT)),
        corpus_dir=str(CORRECTED_CORPUS.relative_to(ROOT)),
    )
    print("generating corrected raw corpus", flush=True)
    generation = generate_math_corpus(config)
    corrected_raw_hash = tree_sha256(CORRECTED_RAW)
    comparison = compare_raw(RAW_DIR, CORRECTED_RAW)
    print("validating corrected raw corpus", flush=True)
    corrected_validation = validate_raw(CORRECTED_RAW, engine)
    if not corrected_validation["ok"]:
        (EVAL_DIR / "swr02-corrected-validation-failed.json").write_text(json.dumps(corrected_validation, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit("corrected validation failed; release was not built")
    tokenizer = TokenizerV2.load(ROOT / "experiments/tokenizer")
    release = build_release(CORRECTED_RAW, CORRECTED_CORPUS, tokenizer, config)
    if tree_sha256(RAW_DIR) != original_raw_hash or tree_sha256(ORIGINAL_CORPUS) != original_corpus_hash:
        raise SystemExit("original input tree changed; aborting")
    report = {
        "schema_version": "swr02-data-quality-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "original_preservation": {
            "raw_tree_sha256_before": original_raw_hash,
            "raw_tree_sha256_after": tree_sha256(RAW_DIR),
            "corpus_tree_sha256_before": original_corpus_hash,
            "corpus_tree_sha256_after": tree_sha256(ORIGINAL_CORPUS),
            "unchanged": True,
        },
        "rounding_rules": ROUNDING_RULE,
        "original_validation": original_validation,
        "corrected_validation": corrected_validation,
        "comparison": comparison,
        "generation": generation,
        "corrected_raw_tree_sha256": corrected_raw_hash,
        "corrected_release": release,
        "tokenizer_hash": tokenizer.digest(),
        "source_code_sha256": {
            "foundation/math_corpus/problems.py": hashlib.sha256((ROOT / "foundation/math_corpus/problems.py").read_bytes()).hexdigest(),
            "silverwing_platform/math_engine.py": hashlib.sha256((ROOT / "silverwing_platform/math_engine.py").read_bytes()).hexdigest(),
            "scripts/swr02_prepare_data.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "original_raw_file_hashes": original_raw_files,
        "corrected_raw_file_hashes": file_hashes(CORRECTED_RAW),
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "swr02-data-quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "original_incorrect": original_validation["incorrect"], "corrected_correct": corrected_validation["correct"], "dataset_hash": release["manifest"]["dataset_hash"], "comparison": comparison}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
