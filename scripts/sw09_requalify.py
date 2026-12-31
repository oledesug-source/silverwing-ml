"""SW-R09E: native-only requalification harness (new evaluation release sw09-native-v1).

Runs the preserved SW-R05 native items (general + math + regression; tool items
are excluded because this is native-only) through the repaired Generator with
greedy decoding. Records raw outputs and exact scoring.

Scorer sw09-scorer-v1 (strict, documented):
  numeric    -> the output must BE the answer (a bare number, optionally followed
                by a period), or end with an explicit "answer:", "result:" or "="
                followed by the number. A number merely appearing somewhere in
                noisy text does not count (the first lenient version credited
                random-output noise; see the control report). Fractions a/b are
                evaluated; tolerance 1e-6.
  exact_text -> lowercase, strip surrounding punctuation/space, equality.
This scorer is NOT the historical swr05-protocol-v1 scorer, so its numbers are
a new release and must not be compared directly with historical reports.

Checkpoint handling:
  * the file's SHA-256 is checked against --expected-sha256 when given;
  * if the file is absent, the run is recorded as blocked (no fabricated result);
  * tokenizer encoding is taken from the tokenizer directory (legacy-boundary-v1
    for historical artifacts), so a checkpoint is evaluated with its own encoder.

Usage:
  python scripts/sw09_requalify.py --checkpoint PATH --expected-sha256 HEX \
      --model-config configs/model.yaml --benchmark-dir DIR --out OUT.json [--limit-per-category N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.inference.generator import Generator  # noqa: E402
from foundation.model import ModelConfig, build_model  # noqa: E402
from foundation.tokenizer import TokenizerV2  # noqa: E402
from foundation.training.checkpoint import load_checkpoint  # noqa: E402

SCORER = "sw09-scorer-v1"
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")


def _to_float(token: str) -> float | None:
    token = token.replace(" ", "")
    try:
        if "/" in token:
            num, den = token.split("/")
            return float(Fraction(int(num), int(den)))
        return float(token)
    except (ValueError, ZeroDivisionError):
        return None


NUM_BARE = re.compile(r"^\s*(-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?)\s*\.?\s*$")
NUM_STATED = re.compile(r"(?:answer|result|final answer|=)\s*[:=]?\s*(-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?)\s*\.?\s*$", re.IGNORECASE)


def extract_numeric_answer(output: str) -> str | None:
    """Return the stated answer, or None when the output does not state one cleanly."""
    m = NUM_BARE.match(output) or NUM_STATED.search(output.strip())
    return m.group(1) if m else None


def score(item: dict, output: str) -> dict:
    expected = str(item["expected"]).strip()
    kind = item.get("task_type")
    if kind == "numeric":
        candidate = extract_numeric_answer(output)
        got = _to_float(candidate) if candidate else None
        want = _to_float(expected)
        ok = got is not None and want is not None and abs(got - want) <= 1e-6
        return {"correct": bool(ok), "parsed": candidate is not None, "parsed_value": candidate}
    if kind == "exact_text":
        norm = lambda s: re.sub(r"^[\s\W_]+|[\s\W_]+$", "", s.lower())  # noqa: E731
        ok = norm(output) == norm(expected)
        return {"correct": bool(ok), "parsed": bool(output.strip()), "parsed_value": output.strip()[:120]}
    return {"correct": False, "parsed": False, "parsed_value": None, "note": f"unsupported task_type {kind!r}"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_items(bench_dir: Path, limit: int | None) -> list[dict]:
    items: list[dict] = []
    for name in ["general.json", "math.json", "regression.json"]:
        data = json.loads((bench_dir / "swr05" / name).read_text(encoding="utf-8"))
        selected = [it for it in data["items"] if it.get("execution_mode", "native_only") == "native_only"]
        if limit is not None:
            per_cat: dict[str, int] = defaultdict(int)
            kept = []
            for it in selected:
                if per_cat[it["category"]] < limit:
                    per_cat[it["category"]] += 1
                    kept.append(it)
            selected = kept
        items.extend(selected)
    return items


def blocked(args, reason: str) -> dict:
    return {
        "status": "blocked", "reason": reason, "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "expected_sha256": args.expected_sha256, "scorer": SCORER, "items_evaluated": 0, "results": None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--model-config", type=Path, default=ROOT / "configs/model.yaml")
    ap.add_argument("--tokenizer-dir", type=Path, default=ROOT / "experiments/tokenizer")
    ap.add_argument("--benchmark-dir", type=Path, required=True)
    ap.add_argument("--limit-per-category", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    report: dict = {"schema_version": "sw-r09-native-requalification-v1", "label": args.label,
                    "generated_at": datetime.now(timezone.utc).isoformat(), "protocol": {
                        "scorer": SCORER, "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
                        "tools": "none (native-only)", "prompt_template": None,
                        "benchmark_dir": str(args.benchmark_dir)}}

    if args.checkpoint is None or not args.checkpoint.exists():
        report["candidate"] = blocked(args, "checkpoint file not present in this environment")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"BLOCKED: {report['candidate']['reason']}")
        return 0

    actual = sha256(args.checkpoint)
    if args.expected_sha256 and actual != args.expected_sha256:
        report["candidate"] = blocked(args, f"sha256 mismatch: {actual} != expected {args.expected_sha256}")
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("BLOCKED: sha256 mismatch")
        return 2

    cfg = ModelConfig.from_yaml(args.model_config)
    model = build_model(cfg)
    load_checkpoint(str(args.checkpoint), model, None, "cpu")
    model.eval()
    tok = TokenizerV2.load(args.tokenizer_dir)
    gen = Generator(model, tok, device="cpu", max_new_tokens=args.max_new_tokens, temperature=0.0)

    items = load_items(args.benchmark_dir, args.limit_per_category)
    rows = []
    started = time.time()
    for it in items:
        t0 = time.time()
        try:
            res = gen.generate(it["prompt"])
            out_text = res.text
            n_tokens = len(res.token_ids)
            err = None
        except Exception as exc:  # recorded, never silently dropped
            out_text, n_tokens, err = "", 0, f"{type(exc).__name__}: {exc}"
        s = score(it, out_text)
        rows.append({"id": it["id"], "category": it["category"], "task_type": it["task_type"], "expected": it["expected"],
                     "raw_output": out_text, "generated_tokens": n_tokens, "seconds": round(time.time() - t0, 3),
                     "error": err, **s})

    by_cat: dict = defaultdict(lambda: {"n": 0, "correct": 0, "parsed": 0})
    for r in rows:
        c = by_cat[r["category"]]
        c["n"] += 1
        c["correct"] += int(r["correct"])
        c["parsed"] += int(r["parsed"])
    for c in by_cat.values():
        c["accuracy"] = round(c["correct"] / c["n"], 4) if c["n"] else None
        c["parse_rate"] = round(c["parsed"] / c["n"], 4) if c["n"] else None
    total_correct = sum(r["correct"] for r in rows)
    report["candidate"] = {
        "status": "evaluated", "checkpoint": str(args.checkpoint), "checkpoint_sha256": actual,
        "expected_sha256": args.expected_sha256, "model_config": str(args.model_config),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "tokenizer_hash": tok.digest(), "tokenizer_encoding": tok.encoding, "scorer": SCORER,
        "items_evaluated": len(rows), "overall_accuracy": round(total_correct / len(rows), 4) if rows else None,
        "categories": dict(by_cat), "seconds_total": round(time.time() - started, 1),
    }
    report["results"] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"evaluated {len(rows)} items; overall accuracy {report['candidate']['overall_accuracy']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
