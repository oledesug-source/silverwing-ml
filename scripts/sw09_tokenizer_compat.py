"""SW-R09C: historical vs corrected BPE encoder compatibility report.

Compares the frozen historical encoder (``legacy-boundary-v1``) with the
corrected encoder (``corrected-v2``) on the recovered corpus, the preserved
held-out benchmarks, and targeted probes (math, science, code, Unicode,
begin/end-of-sequence merges, special-token boundaries, seeded stress set).

Usage (repository root)::

    python scripts/sw09_tokenizer_compat.py \
        --tokenizer-dir experiments/tokenizer \
        --corpus-dir experiments/corpus \
        --benchmark-dir /path/to/benchmarks \
        --out experiments/sw-r09/SW-R09-TOKENIZER-COMPATIBILITY.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.tokenizer import TokenizerV2  # noqa: E402
from foundation.tokenizer.bpe import MERGE_BASE, NUM_SPECIALS, encode_with_merges  # noqa: E402
from foundation.tokenizer.legacy import encode_with_merges_legacy_v1  # noqa: E402

MATH_PROBES = [
    r"\frac{d}{dx} x^2 = 2x", r"\int_0^1 x^2\,dx = \frac{1}{3}", r"\sum_{k=1}^{n} k = \frac{n(n+1)}{2}",
    "∑ᵢ aᵢ² ≤ (∑ᵢ aᵢ)²", "√(a² + b²) ≥ (a + b)/√2", "det(A) = ad − bc", "x² − 5x + 6 = (x − 2)(x − 3)",
    "P(A∣B) = P(A∩B)/P(B)", "∇·F = 0 and ∇×∇f = 0", "e^{iπ} + 1 = 0", "lim_{x→0} sin(x)/x = 1",
    "12.5% of 240 = 30", "3/4 + 5/6 = 19/12", "A = [[1, 2], [3, 4]], det = -2", "2x + 3 = 11 ⇒ x = 4",
    "Compute 123 + 456 = 579.", "What is 17 × 23? Answer: 391", "Solve for x: 3x − 7 = 2x + 5",
]
SCIENCE_PROBES = [
    "The photon energy E = hf, where h ≈ 6.626×10⁻³⁴ J·s.", "Schrödinger equation: iħ ∂ψ/∂t = Ĥψ",
    "H₂O, CO₂, C₆H₁₂O₆ and NaCl are common compounds.", "Mitochondria produce ATP via oxidative phosphorylation.",
    "A qubit |ψ⟩ = α|0⟩ + β|1⟩ with |α|² + |β|² = 1.", "Ohm's law: V = IR; power P = VI = I²R.",
    "DNA replicates semi-conservatively; base pairs A–T and G≡C.", "Bernoulli: P + ½ρv² + ρgh = constant",
    "Entropy ΔS ≥ 0 for an isolated system (2nd law).", "The Ångström (Å) equals 0.1 nm; μm and nm differ.",
]
CODE_PROBES = [
    "def add(a, b):\n    return a + b\n", "for i in range(10):\n\tprint(i)\n", "if (x >= 0 && y != 0) { return x / y; }",
    "SELECT name, COUNT(*) FROM users GROUP BY name;", "fn main() -> Result<(), Box<dyn Error>> { Ok(()) }",
    "const f = (x) => x ** 2;", "int main(void) { return 0; }", "import numpy as np\nnp.linalg.inv(A)",
    "assert add(2, 2) == 4, 'expected 4'", "try:\n    risky()\nexcept ValueError as e:\n    raise",
]
UNICODE_PROBES = [
    "naïve café résumé", "日本語のテキストと漢字", "مرحبا بالعالم", "नमस्ते दुनिया", "Habari ya asubuhi, Nairobi! 🇰🇪",
    "emoji 🚀🔬🧪 test", "e\u0301 combining accent", "Ελληνικά και Кириллица", "︎zero-width\u200bspace", "\U0001F600\U0001F4A9",
]
SPECIAL_BOUNDARY_PROBES = [
    "<|bos|>Hello world<|endoftext|>", "<|endoftext|>", "<|bos|><|endoftext|>", "text<|pad|>more<|unk|>end",
    "<|endoftext|>the the the<|endoftext|>", "a<|bos|>a", "",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_docs(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def strings_from_json(obj) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(strings_from_json(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(strings_from_json(v))
    return out


def benchmark_strings(bench_dir: Path, want_training: bool) -> tuple[list[str], list[dict]]:
    """Strings from benchmark files. ``want_training`` selects training-split files instead of held-out files."""
    texts: list[str] = []
    sources: list[dict] = []
    for path in sorted(bench_dir.rglob("*")):
        if not path.is_file() or path.suffix not in {".json", ".jsonl"}:
            continue
        if "source" in path.parts or path.name.endswith(".manifest.json") or path.name in {"manifest.json", "contamination-audit.json"}:
            continue
        if ("training" in path.name) != want_training:
            continue
        if path.suffix == ".json":
            found = strings_from_json(json.loads(path.read_text(encoding="utf-8")))
        else:
            found = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    found.extend(strings_from_json(json.loads(line)))
        if found:
            texts.extend(found)
            sources.append({"path": str(path.relative_to(bench_dir.parent)), "sha256": sha256_file(path), "strings": len(found)})
    return texts, sources


def stress_strings(tok: TokenizerV2, seed: int, count: int) -> list[str]:
    rng = random.Random(seed)
    pieces = [tok_str for tok_str, _ in (
        (m[0] + m[1], i) for i, m in enumerate(tok.merges[:300]))] + [chr(c) for c in range(32, 127)]
    out = []
    for _ in range(count):
        n = rng.randint(2, 24)
        out.append("".join(rng.choice(pieces) for _ in range(n)))
    return out


def boundary_strings(tok: TokenizerV2, limit: int = 200) -> list[str]:
    """Strings that begin or end with a merge pair, the case the defect affects."""
    out = []
    for a, b in tok.merges[:limit]:
        left, right = a + b, b
        pair_text = (a + b).encode("latin-1").decode("utf-8", errors="ignore")
        if not pair_text:
            continue
        out.append(pair_text + " x")
        out.append("x " + pair_text)
        out.append(pair_text + pair_text)
    return out


def compare(name: str, texts: list[str], tok: TokenizerV2, id_counts_leg: Counter, id_counts_cor: Counter) -> dict:
    identical = changed = roundtrip_leg = roundtrip_cor = 0
    leg_tokens = cor_tokens = 0
    changed_ids: Counter = Counter()
    for s in texts:
        a = encode_with_merges_legacy_v1(s, tok.pair_rank, tok.token_rank)
        b = encode_with_merges(s, tok.pair_rank, tok.token_rank)
        leg_tokens += len(a)
        cor_tokens += len(b)
        id_counts_leg.update(a)
        id_counts_cor.update(b)
        if a == b:
            identical += 1
        else:
            changed += 1
            changed_ids.update(set(a) ^ set(b))
        roundtrip_leg += tok.decode(a) == s
        roundtrip_cor += tok.decode(b) == s
    return {
        "set": name,
        "strings": len(texts),
        "identical_tokenizations": identical,
        "changed_tokenizations": changed,
        "legacy_tokens": leg_tokens,
        "corrected_tokens": cor_tokens,
        "legacy_roundtrip_ok": roundtrip_leg,
        "corrected_roundtrip_ok": roundtrip_cor,
        "distinct_ids_in_changed_strings": len(changed_ids),
        "top_changed_ids": [{"id": i, "token": tok.decode([i]) if i >= NUM_SPECIALS else f"<special {i}>", "strings_changed": c} for i, c in changed_ids.most_common(10)],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", type=Path, default=ROOT / "experiments/tokenizer")
    ap.add_argument("--corpus-dir", type=Path, default=ROOT / "experiments/corpus")
    ap.add_argument("--benchmark-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/sw-r09/SW-R09-TOKENIZER-COMPATIBILITY.json")
    ap.add_argument("--stress-count", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260101)
    args = ap.parse_args(argv)

    tok = TokenizerV2.load(args.tokenizer_dir)
    tok_hash = (args.tokenizer_dir / "tokenizer_hash").read_text().strip()
    if tok.digest() != tok_hash:
        raise SystemExit(f"tokenizer digest {tok.digest()} != recorded {tok_hash}")

    sets: dict[str, list[str]] = {}
    corpus_meta = {}
    for split in ("train", "validation", "test"):
        path = args.corpus_dir / f"{split}.0.jsonl"
        sets[f"corpus_{split}"] = load_docs(path)
        corpus_meta[split] = {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "sha256": sha256_file(path), "documents": len(sets[f"corpus_{split}"])}
    bench_sources: list[dict] = []
    if args.benchmark_dir and args.benchmark_dir.exists():
        bt, bench_sources = benchmark_strings(args.benchmark_dir, want_training=False)
        sets["held_out_benchmarks"] = bt
        tt, train_sources = benchmark_strings(args.benchmark_dir, want_training=True)
        sets["benchmark_training_items"] = tt
        bench_sources = bench_sources + train_sources
    sets["math_notation"] = MATH_PROBES
    sets["scientific_text"] = SCIENCE_PROBES
    sets["code"] = CODE_PROBES
    sets["unicode"] = UNICODE_PROBES
    sets["bos_eos_and_special_boundaries"] = SPECIAL_BOUNDARY_PROBES
    sets["begin_end_merge_boundaries"] = boundary_strings(tok)
    sets["seeded_stress"] = stress_strings(tok, args.seed, args.stress_count)

    leg_counts: Counter = Counter()
    cor_counts: Counter = Counter()
    results = [compare(name, texts, tok, leg_counts, cor_counts) for name, texts in sets.items()]

    # Validate the corrected encoder against a naive greedy reference (lowest-rank pair first).
    def naive(text: str) -> list[int]:
        seq = [chr(b) for b in text.encode("utf-8")]
        while True:
            best = None
            for i in range(len(seq) - 1):
                r = tok.pair_rank.get((seq[i], seq[i + 1]))
                if r is not None and (best is None or r < best):
                    best = r
            if best is None:
                break
            a, b = tok.merges[best]
            out, i = [], 0
            while i < len(seq):
                if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        return [ord(t) + NUM_SPECIALS if len(t) == 1 else MERGE_BASE + tok.token_rank[t] for t in seq]

    ref_sample = [s for s in sets["corpus_train"][:200]] + sets["begin_end_merge_boundaries"][:100]
    ref_ok = sum(encode_with_merges(s, tok.pair_rank, tok.token_rank) == naive(s) for s in ref_sample)
    legacy_ref_ok = sum(encode_with_merges_legacy_v1(s, tok.pair_rank, tok.token_rank) == naive(s) for s in ref_sample)

    # Historical training-count identity: legacy tokens + one end-of-document token per document.
    train_docs = sets["corpus_train"]
    train_legacy = sum(len(encode_with_merges_legacy_v1(s, tok.pair_rank, tok.token_rank)) for s in train_docs)
    train_corrected = sum(len(encode_with_merges(s, tok.pair_rank, tok.token_rank)) for s in train_docs)
    historical_reported_train_tokens = 340014  # experiments/checkpoints/training_report.json (run 20260816T114210Z)

    total_strings = sum(r["strings"] for r in results)
    total_changed = sum(r["changed_tokenizations"] for r in results)
    affected_ids = {x["id"] for r in results for x in r["top_changed_ids"]}
    report = {
        "schema_version": "sw-r09-tokenizer-compatibility-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": {
            "artifact_version": tok.version,
            "tokenizer_hash": tok_hash,
            "vocab_size": tok.vocab_size,
            "config_encoding_field": "absent" if "encoding" not in json.loads((args.tokenizer_dir / "config.json").read_text()) else "present",
            "loaded_encoding": tok.encoding,
        },
        "encoders": {
            "legacy-boundary-v1": {"source": "foundation/tokenizer/legacy.py (verbatim from commit 99469171)", "role": "historical; reproduces existing checkpoints"},
            "corrected-v2": {"source": "foundation/tokenizer/bpe.py encode_with_merges (SW-R08)", "role": "default for new tokenizers"},
        },
        "corpus": corpus_meta,
        "benchmark_sources": bench_sources,
        "sets": results,
        "totals": {
            "strings_tested": total_strings,
            "identical_tokenizations": total_strings - total_changed,
            "changed_tokenizations": total_changed,
            "changed_fraction": round(total_changed / total_strings, 6) if total_strings else None,
            "distinct_token_ids_in_top_changed_lists": len(affected_ids),
        },
        "reference_validation": {
            "naive_greedy_reference_strings": len(ref_sample),
            "corrected_matches_reference": ref_ok,
            "legacy_matches_reference": legacy_ref_ok,
        },
        "historical_training_count_identity": {
            "train_split_documents": len(train_docs),
            "legacy_tokens": train_legacy,
            "legacy_tokens_plus_one_eos_per_document": train_legacy + len(train_docs),
            "corrected_tokens_plus_one_eos_per_document": train_corrected + len(train_docs),
            "historical_reported_train_tokens_in_corpus": historical_reported_train_tokens,
            "legacy_matches_historical_count": train_legacy + len(train_docs) == historical_reported_train_tokens,
            "corrected_matches_historical_count": train_corrected + len(train_docs) == historical_reported_train_tokens,
        },
        "frequency_profile": {
            "top_legacy_ids": [{"id": i, "count": c} for i, c in leg_counts.most_common(5)],
            "top_corrected_ids": [{"id": i, "count": c} for i, c in cor_counts.most_common(5)],
            "distinct_ids_used_legacy": len(leg_counts),
            "distinct_ids_used_corrected": len(cor_counts),
        },
        "checkpoint_compatibility": {
            "historical_102m_runs": "tokenizer_hash 22398c05...; training token count reproduces ONLY under legacy-boundary-v1",
            "decision": "checkpoints from the historical runs are evaluated and served with legacy-boundary-v1; corrected-v2 is not used for them",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    t = report["totals"]
    print(f"strings={t['strings_tested']} identical={t['identical_tokenizations']} changed={t['changed_tokenizations']}")
    print(f"train count identity: legacy+eos={train_legacy + len(train_docs)} corrected+eos={train_corrected + len(train_docs)} reported={historical_reported_train_tokens}")
    print(f"reference: corrected {ref_ok}/{len(ref_sample)}, legacy {legacy_ref_ok}/{len(ref_sample)}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
