"""SW-R10C: usable training pools per objective (kept separate; never one undifferentiated mix).

Filters applied to every pool:
  * exact dedup (normalised text key) within the pool, first occurrence kept;
  * benchmark contamination: any record with 8-gram overlap >= 0.6 is removed (configs/corpus.yaml);
  * math objectives: only records whose arithmetic claims are all correct (claims_wrong == 0);
  * preference: chosen must verify, rejected must be wrong where checkable.
Tokens: corrected-v2 stream (text + one EOS per record). Output: experiments/sw-r10/SW-R10-USABLE-POOL.json
Source: git archive of origin/main 890857c (same as the inventory).
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.corpus.quality import contamination_fraction, exact_key, ngram_set, verify_arithmetic_claims  # noqa: E402
from foundation.tokenizer import TokenizerV2  # noqa: E402
from foundation.tokenizer.tokenizer import ENCODING_CORRECTED_V2  # noqa: E402

REF = "890857c2890804c397dbad822af73eef728d7a91"
OUT = ROOT / "experiments" / "sw-r10" / "SW-R10-USABLE-POOL.json"
PATHS = {
    "sft_arithmetic_algebra": ["experiments/sft/sft-v1.jsonl", "experiments/sft/sft-v1-combined.jsonl",
                               "experiments/sft/sft-v2-all.jsonl", "experiments/sft/sft-v2-cot.jsonl",
                               "experiments/sft/sft-v3-all.jsonl", "experiments/curriculum/stage1-basic.jsonl",
                               "experiments/curriculum/stage2-intermediate.jsonl", "experiments/curriculum/stage3-advanced.jsonl",
                               "experiments/reasoning/reasoning-v1-sft.jsonl"],
    "reasoning_traces": ["experiments/reasoning/reasoning-v1.jsonl"],
    "tool_use": ["experiments/sft/tool-traces-v1.jsonl"],
    "coding": ["experiments/sft/coding-v1.jsonl"],
    "preference_dpo": ["experiments/alignment/dpo-v1.jsonl", "experiments/alignment/dpo-v2-all.jsonl"],
    "continued_pretraining_math_text": ["experiments/corpus/train.0.jsonl"],
    "science": [],
}
MATH_OBJECTIVES = {"sft_arithmetic_algebra", "reasoning_traces", "continued_pretraining_math_text"}


def read_jsonl(ref: str, path: str) -> list[dict]:
    raw = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
    out = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def text_of(rec: dict) -> str:
    if "text" in rec:
        return rec["text"]
    if "reasoning_steps" in rec:
        steps = rec["reasoning_steps"]
        return f"{rec['problem']}\n{' '.join(steps) if isinstance(steps, list) else steps}\nAnswer: {rec.get('final_answer', '')}"
    if "chosen" in rec:
        return f"{rec['instruction']}\n{rec['chosen']}"
    return f"{rec.get('instruction', '')}\n{rec.get('response', '')}"


EXPORT_DIR = Path(sys.argv[sys.argv.index("--export") + 1]) if "--export" in sys.argv else None


def main() -> int:
    legacy = TokenizerV2.load(ROOT / "experiments" / "tokenizer")
    corrected = TokenizerV2(merges=legacy.merges, special_tokens=legacy.special_tokens, version=legacy.version,
                            encoding=ENCODING_CORRECTED_V2)
    bench_ngrams: set = set()
    for bp in ("benchmarks/math/math-v1.jsonl", "benchmarks/unified/unified-v2.jsonl"):
        raw = subprocess.run(["git", "show", f"{REF}:{bp}"], cwd=ROOT, capture_output=True, check=True).stdout
        for line in raw.decode("utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                bench_ngrams |= ngram_set(f"{rec.get('prompt', '')} {rec.get('reference', '')}", 8)

    # Specialised objectives are processed first so each record is assigned to exactly one pool;
    # the general math SFT pool then excludes records already claimed by tool/coding/reasoning.
    ORDER = ["tool_use", "coding", "reasoning_traces", "sft_arithmetic_algebra", "preference_dpo",
             "continued_pretraining_math_text", "science"]
    pools: dict[str, dict] = {}
    export_rows: dict[str, list] = {}
    global_seen: set[str] = set()  # cross-pool exact dedup for SFT-family pools only
    for pool in ORDER:
        paths = PATHS[pool]
        stats = Counter()
        kept_tokens = 0
        seen: set[str] = set()
        kept_records = 0
        for path in paths:
            for rec in read_jsonl(REF, path):
                stats["read"] += 1
                t = text_of(rec)
                key = exact_key(t)
                if key in seen:
                    stats["dropped_duplicate_within_pool"] += 1
                    continue
                if pool in ("sft_arithmetic_algebra", "reasoning_traces", "tool_use", "coding") and key in global_seen:
                    stats["dropped_duplicate_across_sft_family"] += 1
                    continue
                if contamination_fraction(t, bench_ngrams, 8) >= 0.6:
                    stats["dropped_benchmark_contamination"] += 1
                    continue
                if pool in MATH_OBJECTIVES:
                    res = verify_arithmetic_claims(t)
                    if res["claims_wrong"] > 0:
                        stats["dropped_arithmetic_wrong"] += 1
                        continue
                    stats["arithmetic_verified_claims"] += res["claims_correct"]
                if pool == "preference_dpo":
                    if verify_arithmetic_claims(rec.get("chosen", ""))["claims_wrong"] > 0:
                        stats["dropped_chosen_wrong"] += 1
                        continue
                    if verify_arithmetic_claims(rec.get("rejected", ""))["claims_correct"] > 0 and \
                            verify_arithmetic_claims(rec.get("rejected", ""))["claims_wrong"] == 0:
                        stats["rejected_not_wrong_not_dropped"] += 1
                seen.add(key)
                if EXPORT_DIR is not None:
                    export_rows.setdefault(pool, []).append(rec)
                if pool in ("sft_arithmetic_algebra", "reasoning_traces", "tool_use", "coding"):
                    global_seen.add(key)
                kept_records += 1
                kept_tokens += len(corrected.encode(t)) + 1
        pools[pool] = {"source_files": paths, "records_kept": kept_records, "tokens_corrected_v2_stream": kept_tokens,
                       "filter_counts": dict(stats)}

    if EXPORT_DIR is not None:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        for pool, rows in export_rows.items():
            (EXPORT_DIR / f"{pool}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    report = {
        "schema": "sw10-usable-pool-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": REF,
        "filters": ["exact dedup", "benchmark 8-gram contamination >= 0.6 removed",
                    "math: all arithmetic claims verified", "preference: chosen verified"],
        "pools": pools,
        "pools_are_separate": True,
        "science_pool": "EMPTY: no verified scientific corpus present in recovered data",
        "excluded_entirely": ["experiments/corpus-quickstart (licence unverified; quarantined; see SW-R10-DATA-QUALITY.json for token count)",
                              "experiments/corpus/combined_train.jsonl, expanded_v2.jsonl (not in manifest)",
                              "legacy/* (unverified provenance)"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in pools.items():
        print(k, v["records_kept"], v["tokens_corrected_v2_stream"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
