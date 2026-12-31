"""SW-R09H/I: training-readiness and failure-evidence measurements.

Writes two JSON files under experiments/sw-r09/:
  * CORPUS-RELEASE-RECOVERED-v1.json  a versioned release record for the recovered
    corpus, with the root digest the bytes actually produce. It does NOT change the
    historical manifest or the pinned expected_dataset_hash in configs (those stay
    as recorded; a config change is required to train against this release).
  * SW-R09-FAILURE-EVIDENCE.json  measurements used by the failure analysis:
    vocabulary utilisation per encoder, tokens per parameter, and a CPU
    resource estimate from the measured historical throughput.

Usage: python scripts/sw09_training_readiness.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.corpus.hashing import dataset_root_digest, split_digest  # noqa: E402
from foundation.model import ModelConfig, build_model  # noqa: E402
from foundation.tokenizer import TokenizerV2  # noqa: E402
from foundation.tokenizer.bpe import encode_with_merges  # noqa: E402
from foundation.tokenizer.legacy import encode_with_merges_legacy_v1  # noqa: E402

OUT = ROOT / "experiments" / "sw-r09"
CORPUS = ROOT / "experiments" / "corpus"
HIST_REPORT = "experiments/checkpoints/training_report.json"  # on origin/main
HIST_THROUGHPUT_TOKS_PER_S = 70.4  # training_report.json throughput_tokens_per_sec (run 20260816T114210Z, CPU)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    shard_digests: dict[str, str] = {}
    shards: dict = {}
    split_info: dict = {}
    for split, info in manifest["splits"].items():
        paths = [CORPUS / s for s in info["shards"]]
        shard_digests[split] = split_digest(paths)
        ok_records = 0
        for p in paths:
            shards[p.name] = {"sha256": sha256(p), "bytes": p.stat().st_size}
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if hashlib.sha256(rec["text"].encode("utf-8")).hexdigest() == rec["content_hash"]:
                        ok_records += 1
        split_info[split] = {"records": info["records"], "records_content_verified": ok_records,
                             "tokens_manifest": info["tokens"]}
    root = dataset_root_digest(shard_digests)
    commit = subprocess.run(["git", "rev-parse", "origin/main"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    release = {
        "schema_version": "sw-r09-corpus-release-v1",
        "release_id": "corpus-recovered-v1",
        "status": "recovered; content-verified; root digest differs from historical pin",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {"ref": "origin/main", "commit": commit, "path": "experiments/corpus",
                   "original_generation": "experiments/raw-math (absent locally), pipeline report 2026-08-16"},
        "historical_pin": {"dataset_hash": manifest["dataset_hash"], "used_by": "configs/training.yaml expected_dataset_hash; 102M runs",
                           "reproduced_from_bytes": root == manifest["dataset_hash"]},
        "root_digest_from_bytes": root,
        "splits": split_info,
        "shards": shards,
        "unlisted_files_present": sorted(p.name for p in CORPUS.glob("*.jsonl") if p.name not in shards),
        "note": "Unlisted files (combined_train.jsonl, expanded_v2.jsonl) are not part of the manifest and are not used by this release.",
        "training_use": "A training run against this release requires an explicit config change to expected_dataset_hash = root_digest_from_bytes, recorded as a new run.",
    }
    (OUT / "CORPUS-RELEASE-RECOVERED-v1.json").write_text(json.dumps(release, indent=2), encoding="utf-8")

    # Failure evidence
    tok = TokenizerV2.load(ROOT / "experiments" / "tokenizer")
    docs = [json.loads(line)["text"] for line in (CORPUS / "train.0.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    vocab = {}
    for name, fn in [("legacy-boundary-v1", encode_with_merges_legacy_v1), ("corrected-v2", encode_with_merges)]:
        counts: Counter = Counter()
        for d in docs:
            counts.update(fn(d, tok.pair_rank, tok.token_rank))
        vocab[name] = {"vocab_size": tok.vocab_size, "distinct_ids_in_train": len(counts),
                       "unused_ids": tok.vocab_size - len(counts),
                       "unused_fraction": round((tok.vocab_size - len(counts)) / tok.vocab_size, 4),
                       "ids_seen_at_most_twice": sum(1 for v in counts.values() if v <= 2),
                       "train_tokens": sum(counts.values())}
    model = build_model(ModelConfig.from_yaml(ROOT / "configs" / "model.yaml"))
    n_params = sum(p.numel() for p in model.parameters())
    train_tokens = vocab["legacy-boundary-v1"]["train_tokens"] + len(docs)  # + one EOS per document
    chinchilla_tokens = 20 * n_params
    hours_per_epoch = train_tokens / HIST_THROUGHPUT_TOKS_PER_S / 3600
    evidence = {
        "schema_version": "sw-r09-failure-evidence-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": {"config": "configs/model.yaml", "num_parameters": n_params},
        "training_corpus": {"train_documents": len(docs), "train_tokens_legacy_plus_eos": train_tokens,
                            "historical_reported_tokens_in_corpus": 340014},
        "data_scale": {
            "tokens_per_parameter": round(train_tokens / n_params, 5),
            "conventional_compute_optimal_tokens_20_per_param": chinchilla_tokens,
            "shortfall_factor": round(chinchilla_tokens / train_tokens, 1),
            "note": "20 tokens/parameter is a conventional planning heuristic, not a Silverwing measurement.",
        },
        "historical_training": {"tokens_seen_512k_run": 512000, "passes_over_train_corpus": round(512000 / train_tokens, 2),
                                "throughput_tokens_per_s_measured": HIST_THROUGHPUT_TOKS_PER_S,
                                "throughput_source": f"{HIST_REPORT} (origin/main)"},
        "vocabulary_utilisation": vocab,
        "resource_estimates_cpu_2vcpu": {
            "one_epoch_over_train_corpus_hours": round(hours_per_epoch, 2),
            "tokens_needed_for_20_per_param_hours": round(chinchilla_tokens / HIST_THROUGHPUT_TOKS_PER_S / 3600, 0),
            "assumption": "throughput for the 102M architecture at the historical CPU rate; this machine has 2 vCPU and no CUDA",
        },
        "historical_eval_points": {
            "102M_300_steps_final_eval_loss": 5.113317489624023,
            "102M_1000_steps_cont_final_eval_loss": 3.3376710414886475,
            "102M_sft_final_eval_loss": 2.5051615238189697,
            "note": "Losses are on each run's own validation split; they are not comparable across splits.",
        },
    }
    (OUT / "SW-R09-FAILURE-EVIDENCE.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("root digest from bytes:", root)
    print("historical pin reproduced:", root == manifest["dataset_hash"])
    print("tokens per parameter:", evidence["data_scale"]["tokens_per_parameter"], "shortfall x", evidence["data_scale"]["shortfall_factor"])
    print("unused vocab (legacy):", vocab["legacy-boundary-v1"]["unused_fraction"], "(corrected):", vocab["corrected-v2"]["unused_fraction"])
    print("one epoch hours (CPU est.):", evidence["resource_estimates_cpu_2vcpu"]["one_epoch_over_train_corpus_hours"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
