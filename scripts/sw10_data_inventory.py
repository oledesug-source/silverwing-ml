"""SW-R10C: inventory, classify, and quality-measure every recovered JSONL source.

Inputs are read from a pinned git ref (default origin/main 890857c) via `git archive`,
plus the verified release experiments/releases/silverwing-corpus-r10 (SW-R10B).
Token counts use the real tokenizer streams (corrected-v2 and legacy-boundary-v1), never
manifest values.  Outputs:
  experiments/sw-r10/SW-R10-DATASET-INVENTORY.json
  experiments/sw-r10/SW-R10-DATA-QUALITY.json
Usage: python scripts/sw10_data_inventory.py [--ref origin/main] [--skip-quickstart-tokens]
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.corpus.quality import (  # noqa: E402
    contamination_fraction,
    exact_key,
    jaccard,
    lsh_candidate_pairs,
    minhash_signature,
    ngram_set,
    shingles,
    verify_arithmetic_claims,
)
from foundation.tokenizer import TokenizerV2  # noqa: E402
from foundation.tokenizer.tokenizer import ENCODING_CORRECTED_V2, ENCODING_LEGACY_V1  # noqa: E402

OUT_DIR = ROOT / "experiments" / "sw-r10"
CONTAM_N = 8
CONTAM_THRESHOLD = 0.6  # configs/corpus.yaml contamination.threshold
SIM_THRESHOLD = 0.85  # configs/corpus.yaml deduplication.similarity_threshold

# (glob, group, licence_status, suitable_for, decision, rationale)
CLASSIFICATION = [
    ("experiments/corpus/combined_train.jsonl", "unlisted-local-copy",
     "Not listed in the historical manifest; provenance not established",
     [], "EXCLUDED",
     "Present in experiments/corpus but absent from manifest.json; not in SW-R10 release."),
    ("experiments/corpus/expanded_v2.jsonl", "unlisted-local-copy",
     "Not listed in the historical manifest; provenance not established",
     [], "EXCLUDED",
     "Present in experiments/corpus but absent from manifest.json; not in SW-R10 release."),
    ("experiments/corpus-quickstart/*", "external-web",
     "UNVERIFIED: OpenWebText-derived web text (CNN and news sources). No licence record in repo.",
     ["continued_pretraining (blocked)"], "EXCLUDED pending licensing review",
     "configs/external_sources.yaml names HuggingFace openwebtext; redistribution rights not established."),
    ("experiments/corpus/*", "project-generated-math",
     "Project-generated (scripts/generate_math_corpus.py from in-repo M08 generators)",
     ["continued_pretraining (math)", "mathematical_reasoning (reference text)"], "INCLUDED in silverwing-corpus-r10",
     "Algebra/arithmetic textbook-style text. Narrow domain; not general language."),
    ("experiments/sft/*", "project-generated-sft",
     "Project-generated: answers computed in code by in-repo generators (configs/sft_dataset.yaml)",
     ["supervised_fine_tuning (arithmetic/algebra)", "tool_use (tool-traces-v1)"], "SFT ONLY; not pretraining",
     "Templated instruction/response; never mixed into pretraining streams."),
    ("experiments/reasoning/*", "project-generated-reasoning",
     "Project-generated (scripts/build_reasoning_dataset.py)",
     ["mathematical_reasoning (SFT)"], "SFT ONLY",
     "Reasoning traces are templated from the same generators; shares problems with sft/ and curriculum/."),
    ("experiments/curriculum/*", "project-generated-curriculum",
     "Project-generated (scripts/build_curriculum_datasets.py)",
     ["supervised_fine_tuning (staged)"], "SFT ONLY; overlaps sft/",
     "Stage datasets reuse generator problems already present in sft/ (measured below)."),
    ("experiments/alignment/*", "project-generated-preference",
     "Project-generated (scripts/build_preference_dataset.py); chosen/rejected from code",
     ["preference_optimisation (DPO)"], "DPO ONLY",
     "Rejected answers are synthetic distractors; never used as SFT targets."),
    ("benchmarks/*", "evaluation-benchmark",
     "Project benchmark (SW-R05/SW-R08 protocols)",
     ["evaluation only"], "NEVER TRAINED (held out)",
     "Used as contamination reference; training on it invalidates evaluation."),
    ("legacy/*", "legacy-unverified",
     "Unverified provenance (legacy phase files, no manifest)",
     [], "EXCLUDED",
     "No manifest, no licence record, not referenced by any current config."),
    ("datasets/*", "sample", "Sample file in repo", [], "EXCLUDED", "Sample only."),
]


def classify(path: str) -> tuple[str, str, list[str], str, str]:
    for pattern, group, lic, suit, decision, why in CLASSIFICATION:
        if fnmatch.fnmatch(path, pattern):
            return group, lic, suit, decision, why
    return "unclassified", "UNKNOWN", [], "EXCLUDED", "No classification rule."


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def list_jsonl(ref: str) -> list[tuple[str, int]]:
    out = subprocess.run(["git", "ls-tree", "-r", "-l", ref], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        if path.endswith(".jsonl"):
            rows.append((path, int(meta.split()[3])))
    return rows


def parse_jsonl(text: str) -> tuple[list[dict], int]:
    """Parse JSON lines; lines that are not JSON but are Python literals are accepted via
    ast.literal_eval (no eval). Anything else is counted as unparseable and skipped."""
    import ast

    recs: list[dict] = []
    bad = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            try:
                obj = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                bad += 1
                continue
        if isinstance(obj, dict):
            recs.append(obj)
        else:
            bad += 1
    return recs, bad


def record_text(rec: dict) -> tuple[str, str]:
    """Return (training_text, prompt_for_contamination)."""
    if "text" in rec and isinstance(rec["text"], str):
        return rec["text"], rec["text"]
    if "reasoning_steps" in rec and "problem" in rec:
        steps = rec["reasoning_steps"]
        steps_txt = " ".join(steps) if isinstance(steps, list) else str(steps)
        return f"{rec['problem']}\n{steps_txt}\nAnswer: {rec.get('final_answer', '')}", rec["problem"]
    if "instruction" in rec and "response" in rec:
        return f"{rec['instruction']}\n{rec['response']}", rec["instruction"]
    if "instruction" in rec and "chosen" in rec:
        return f"{rec['instruction']}\n{rec['chosen']}", rec["instruction"]
    if "prompt" in rec and "reference" in rec:
        return f"{rec['prompt']} {rec['reference']}", rec["prompt"]
    return json.dumps(rec, ensure_ascii=False, sort_keys=True), ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="origin/main")
    ap.add_argument("--skip-quickstart-tokens", action="store_true")
    args = ap.parse_args()
    started = time.time()

    commit = subprocess.run(["git", "rev-parse", args.ref], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    files = list_jsonl(args.ref)
    legacy = TokenizerV2.load(ROOT / "experiments" / "tokenizer")
    corrected = TokenizerV2(merges=legacy.merges, special_tokens=legacy.special_tokens,
                            version=legacy.version, encoding=ENCODING_CORRECTED_V2)
    legacy_enc = TokenizerV2(merges=legacy.merges, special_tokens=legacy.special_tokens,
                             version=legacy.version, encoding=ENCODING_LEGACY_V1)
    eos_c = corrected.special_ids["<|endoftext|>"]

    with tempfile.TemporaryDirectory(prefix="sw10-src-") as tmp:
        arch = subprocess.run(["git", "archive", "--format=tar", args.ref] + [p for p, _ in files]
                              + ["benchmarks", "configs/corpus.yaml"], cwd=ROOT, check=True, capture_output=True).stdout
        import io, tarfile
        with tarfile.open(fileobj=io.BytesIO(arch)) as tf:
            tf.extractall(tmp)  # archive is from a pinned git ref; no untrusted paths
        base = Path(tmp)

        # benchmark n-gram reference (held-out evaluation text)
        bench_texts = []
        for bp in ("benchmarks/math/math-v1.jsonl", "benchmarks/unified/unified-v2.jsonl"):
            for line in (base / bp).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    bench_texts.append(f"{rec.get('prompt', '')} {rec.get('reference', '')}")
        bench_ngrams: set = set()
        for t in bench_texts:
            bench_ngrams |= ngram_set(t, CONTAM_N)
        bench_prompt_keys = {exact_key(json.loads(l).get("prompt", "")) for l in
                             (base / "benchmarks/math/math-v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        bench_prompt_keys |= {exact_key(json.loads(l).get("prompt", "")) for l in
                              (base / "benchmarks/unified/unified-v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

        # the verified release (SW-R10B) is the same bytes as origin/main experiments/corpus
        release_dir = ROOT / "experiments" / "releases" / "silverwing-corpus-r10"
        sources: dict[str, list[dict]] = {}
        sha_info: dict[str, dict] = {}
        for path, size in files:
            if path.startswith("benchmarks/"):
                continue
            data = (base / path).read_bytes()
            sha_info[path] = {"sha256": sha256_bytes(data), "bytes": size}
            recs, bad = parse_jsonl(data.decode("utf-8", errors="replace"))
            sha_info[path]["unparseable_lines"] = bad
            sources[path] = recs

    per_source: dict[str, dict] = {}
    global_keys: dict[str, set[str]] = defaultdict(set)  # exact key -> sources
    release_split_keys: dict[str, set[str]] = defaultdict(set)
    total_quickstart = None

    for path, recs in sources.items():
        group, lic, suit, decision, why = classify(path)
        texts, prompts = zip(*[record_text(r) for r in recs]) if recs else ((), ())
        keys = [exact_key(t) for t in texts]
        for k in set(keys):
            global_keys[k].add(path)
        dup_exact = len(keys) - len(set(keys))

        norm_key_counts = Counter(keys)
        contaminated = [i for i, t in enumerate(texts)
                        if contamination_fraction(t, bench_ngrams, CONTAM_N) >= CONTAM_THRESHOLD]
        bench_prompt_hits = sum(1 for p in prompts if exact_key(p) in bench_prompt_keys)
        bench_any_overlap = sum(1 for t in texts if contamination_fraction(t, bench_ngrams, CONTAM_N) > 0.0)

        # near-duplicates (MinHash LSH); cap for speed on very large sources
        sample_idx = list(range(len(texts)))
        sh = [shingles(texts[i]) for i in sample_idx]
        sigs = [minhash_signature(s) for s in sh]
        near_pairs = 0
        near_checked = 0
        for i, j in lsh_candidate_pairs(sigs):
            near_checked += 1
            if jaccard(sh[i], sh[j]) >= SIM_THRESHOLD:
                near_pairs += 1

        arith = Counter()
        for t in texts:
            arith.update(verify_arithmetic_claims(t))

        quality_scores = []
        for t in texts:
            alpha = sum(c.isalpha() for c in t) / max(1, len(t))
            length_ok = 1.0 if 200 <= len(t) <= 8000 else 0.5
            quality_scores.append(round(min(1.0, alpha * 1.6) * length_ok, 4))

        if args.skip_quickstart_tokens and path.startswith("experiments/corpus-quickstart"):
            tok_c = tok_l = None
        else:
            tok_c = sum(len(corrected.encode(t)) + 1 for t in texts)
            tok_l = sum(len(legacy_enc.encode(t)) + 1 for t in texts)

        per_source[path] = {
            "group": group,
            "sha256": sha_info[path]["sha256"],
            "bytes": sha_info[path]["bytes"],
            "records": len(recs),
            "fields": sorted({k for r in recs[:500] for k in r}),
            "tokens_corrected_v2_stream": tok_c,
            "tokens_legacy_boundary_v1_stream": tok_l,
            "exact_duplicates_within_source": dup_exact,
            "near_duplicate_pairs_within_source": near_pairs,
            "near_duplicate_candidate_pairs_checked": near_checked,
            "benchmark_contaminated_records_8gram_ge_0.6": len(contaminated),
            "benchmark_exact_prompt_matches": bench_prompt_hits,
            "benchmark_any_8gram_overlap_records": bench_any_overlap,
            "arithmetic_claims": dict(arith),
            "quality_score_mean": round(sum(quality_scores) / max(1, len(quality_scores)), 4),
            "licence_status": lic,
            "suitable_for": suit,
            "decision": decision,
            "rationale": why,
        }
        if path == "experiments/corpus-quickstart/train.0.jsonl":
            pass

    # Release-level checks (SW-R10B records): split leakage and cross-source overlap.
    release_records = {}
    for split, name in (("train", "train.0.jsonl"), ("validation", "validation.0.jsonl"), ("test", "test.0.jsonl")):
        recs = sources[f"experiments/corpus/{name}"]
        release_records[split] = [record_text(r)[0] for r in recs]
        for t in release_records[split]:
            release_split_keys[exact_key(t)].add(split)
    leak_exact = sum(1 for k, s in release_split_keys.items() if len(s) > 1)
    cross_split_near = 0
    all_sh = {sp: [shingles(t) for t in ts] for sp, ts in release_records.items()}
    tr_sigs = [minhash_signature(s) for s in all_sh["train"]]
    te_sigs = [minhash_signature(s) for s in all_sh["test"] + all_sh["validation"]]
    eval_sh = all_sh["test"] + all_sh["validation"]
    for ti, tj in lsh_candidate_pairs(tr_sigs + te_sigs):
        a, b = (ti, tj)
        if a < len(tr_sigs) <= b:
            if jaccard(all_sh["train"][a], eval_sh[b - len(tr_sigs)]) >= SIM_THRESHOLD:
                cross_split_near += 1

    cross_source_exact = sum(1 for k, s in global_keys.items() if len(s) > 1)

    inventory_rows = []
    for path, row in per_source.items():
        inventory_rows.append({"path": path, **{k: row[k] for k in ("group", "records", "bytes", "sha256", "licence_status",
                                                                       "suitable_for", "decision")}})

    included = [p for p, r in per_source.items() if r["decision"].startswith("INCLUDED")]
    now = datetime.now(timezone.utc).isoformat()
    inventory = {
        "schema": "sw10-dataset-inventory-v1",
        "generated_at": now,
        "source_ref": args.ref,
        "source_commit": commit,
        "file_count": len(per_source),
        "total_records": sum(r["records"] for r in per_source.values()),
        "classification_rules": [{"pattern": p, "group": g, "licence": l, "decision": d} for p, g, l, _s, d, _w in CLASSIFICATION],
        "included_in_release": included,
        "sources": inventory_rows,
        "unlisted_but_present_locally": {"experiments/corpus/combined_train.jsonl": "not in manifest; excluded",
                                          "experiments/corpus/expanded_v2.jsonl": "not in manifest; excluded"},
    }
    quality = {
        "schema": "sw10-data-quality-v1",
        "generated_at": now,
        "source_commit": commit,
        "thresholds": {"contamination_ngram": CONTAM_N, "contamination_fraction": CONTAM_THRESHOLD,
                       "near_duplicate_jaccard": SIM_THRESHOLD, "shingle": "word 3-gram", "minhash_perms": 64,
                       "lsh": "16 bands x 4 rows"},
        "benchmark_reference": {"files": ["benchmarks/math/math-v1.jsonl", "benchmarks/unified/unified-v2.jsonl"],
                                "items": len(bench_texts), "distinct_8grams": len(bench_ngrams)},
        "release_split_leakage": {"exact_key_overlap_across_splits": leak_exact,
                                   "near_duplicate_train_vs_heldout_pairs": cross_split_near},
        "cross_source_exact_overlap_keys": cross_source_exact,
        "per_source": per_source,
        "runtime_seconds": round(time.time() - started, 1),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "SW-R10-DATASET-INVENTORY.json").write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "SW-R10-DATA-QUALITY.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"sources": len(per_source), "included": included,
                      "release_leak_exact": leak_exact, "cross_split_near": cross_split_near,
                      "seconds": quality["runtime_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
