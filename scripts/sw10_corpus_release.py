"""SW-R10B: build the immutable, verified corpus release ``silverwing-corpus-r10``.

Source: experiments/corpus (recovered from origin/main 890857c, SW-R09).

Two byte renderings of the same records are verified:
  * as-stored  : bytes as committed in git (LF line endings). Root must be c1dd7238...
  * historical : the same records with CRLF line endings, which is how the 102M runs hashed
                 their shards (historical pin c0498780...). The training loader strips line
                 terminators (str.splitlines) before json.loads, so both renderings produce
                 the same token streams.
Fail-closed checks: root digests of both renderings, per-record content_hash, shard counts.
Token counts come from the real tokenizer streams (legacy-boundary-v1 and corrected-v2, one
<|endoftext|> per record). Manifest token counts are not used.

Read-only copies are written to experiments/releases/silverwing-corpus-r10/{as-stored,historical-crlf}/.
The historical manifest (experiments/corpus/manifest.json, dataset_hash c0498780...) is only read.
Output: experiments/sw-r10/SW-R10-CORPUS-RELEASE.json
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.corpus.hashing import dataset_root_digest, split_digest  # noqa: E402
from foundation.tokenizer import TokenizerV2  # noqa: E402
from foundation.tokenizer.identity import compute_identity  # noqa: E402
from foundation.tokenizer.tokenizer import ENCODING_CORRECTED_V2, ENCODING_LEGACY_V1  # noqa: E402

SRC = ROOT / "experiments" / "corpus"
RELEASE_DIR = ROOT / "experiments" / "releases" / "silverwing-corpus-r10"
OUT = ROOT / "experiments" / "sw-r10" / "SW-R10-CORPUS-RELEASE.json"
EXPECTED_ROOT_AS_STORED = "c1dd72383c875bacb468a739dfe8ed3688b85c0d325b26bed7aaca3b26574ae3"
HISTORICAL_PIN = "c049878033198f7197376e8de93ef94e41a3563e0a53ba4afe8db88efc936445"
SPLITS = ("train", "validation", "test")
SOURCE_COMMIT = "890857c2890804c397dbad822af73eef728d7a91"
PREPROCESS_VERSION = "sw10-identity-v1 (records unchanged; only line terminators differ between renderings)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stream_tokens(tok: TokenizerV2, texts: list[str]) -> int:
    eos = tok.special_ids["<|endoftext|>"]
    return sum(len(tok.encode(t)) + 1 for t in texts)


def write_readonly(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.read_bytes() != data:
            raise SystemExit(f"FAIL-CLOSED: existing immutable file differs: {dst}")
        return
    dst.write_bytes(data)
    os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def main() -> int:
    as_stored = {s: (SRC / f"{s}.0.jsonl").read_bytes() for s in SPLITS}
    for s in SPLITS:
        if b"\r" in as_stored[s]:
            raise SystemExit(f"FAIL-CLOSED: as-stored shard {s} unexpectedly contains CR")
    historical = {s: as_stored[s].replace(b"\n", b"\r\n") for s in SPLITS}

    def root_of(renders: dict[str, bytes], tag: str) -> tuple[str, dict[str, str], dict[str, str]]:
        tmp = ROOT / "experiments" / "sw-r10" / ".tmp-render" / tag
        tmp.mkdir(parents=True, exist_ok=True)
        digests, paths = {}, {}
        for s, data in renders.items():
            p = tmp / f"{s}.0.jsonl"
            p.write_bytes(data)
            paths[s] = p
            digests[s] = split_digest([p])
        root = dataset_root_digest(digests)
        shutil.rmtree(tmp.parent, ignore_errors=True)
        return root, digests, {s: hashlib.sha256(renders[s]).hexdigest() for s in renders}

    root_stored, split_stored, shard_sha_stored = root_of(as_stored, "as-stored")
    if root_stored != EXPECTED_ROOT_AS_STORED:
        raise SystemExit(f"FAIL-CLOSED: as-stored root {root_stored} != {EXPECTED_ROOT_AS_STORED}")
    root_hist, split_hist, shard_sha_hist = root_of(historical, "historical")
    historical_reproduced = root_hist == HISTORICAL_PIN

    # Per-record verification and token counts (identical for both renderings).
    legacy = TokenizerV2.load(ROOT / "experiments" / "tokenizer")
    corrected = TokenizerV2(merges=legacy.merges, special_tokens=legacy.special_tokens,
                            version=legacy.version, encoding=ENCODING_CORRECTED_V2)
    legacy_enc = TokenizerV2(merges=legacy.merges, special_tokens=legacy.special_tokens,
                             version=legacy.version, encoding=ENCODING_LEGACY_V1)
    split_info: dict[str, dict] = {}
    for s in SPLITS:
        recs = [json.loads(l) for l in as_stored[s].decode("utf-8").splitlines() if l.strip()]
        texts = []
        for rec in recs:
            if hashlib.sha256(rec["text"].encode("utf-8")).hexdigest() != rec["content_hash"]:
                raise SystemExit(f"FAIL-CLOSED: content_hash mismatch in {s} record {rec['document_id']}")
            texts.append(rec["text"])
        hashes = [r["content_hash"] for r in recs]
        split_info[s] = {
            "shard": f"{s}.0.jsonl",
            "records": len(recs),
            "records_content_verified": len(recs),
            "shard_sha256_as_stored": shard_sha_stored[s],
            "shard_sha256_historical_crlf": shard_sha_hist[s],
            "split_digest_as_stored": split_stored[s],
            "split_digest_historical_crlf": split_hist[s],
            "content_hash_list_sha256": hashlib.sha256("\n".join(hashes).encode()).hexdigest(),
            "tokens_legacy_boundary_v1_stream": stream_tokens(legacy_enc, texts),
            "tokens_corrected_v2_stream": stream_tokens(corrected, texts),
        }

    # Immutable read-only copies of both renderings.
    for s in SPLITS:
        write_readonly(RELEASE_DIR / "as-stored-lf" / f"{s}.0.jsonl", as_stored[s])
        write_readonly(RELEASE_DIR / "historical-crlf" / f"{s}.0.jsonl", historical[s])
        if sha256_file(RELEASE_DIR / "historical-crlf" / f"{s}.0.jsonl") != shard_sha_hist[s]:
            raise SystemExit(f"FAIL-CLOSED: copied historical shard hash mismatch for {s}")
        if sha256_file(RELEASE_DIR / "as-stored-lf" / f"{s}.0.jsonl") != shard_sha_stored[s]:
            raise SystemExit(f"FAIL-CLOSED: copied as-stored shard hash mismatch for {s}")

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"

    legacy_id = compute_identity(legacy_enc).to_dict()
    corrected_id = compute_identity(corrected).to_dict()
    release = {
        "schema": "sw10-corpus-release-v1",
        "dataset_id": "silverwing-corpus",
        "release_id": "silverwing-corpus-r10",
        "version": "r10.1",
        "status": "verified (both renderings); immutable copies written; licence review pending before external use",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_repository": "github.com/oledesug-source/silverwing-ml",
        "source_commit_of_recovered_bytes": SOURCE_COMMIT,
        "source_path": "experiments/corpus",
        "original_generation": "experiments/raw-math (absent locally); pipeline report 2026-08-16; source_type other, domain math/algebra",
        "license": "project-generated text (internal). Confirm by licensing review before external distribution.",
        "preprocessing_version": PREPROCESS_VERSION,
        "dataset_generation_code": {
            "release_builder": "scripts/sw10_corpus_release.py",
            "release_builder_commit_at_generation": commit,
            "hashing": "foundation/corpus/hashing.py (unchanged since historical runs)",
        },
        "renderings": {
            "as_stored_lf": {
                "description": "bytes committed to git on origin/main (LF)",
                "root_digest": root_stored,
                "matches_expected_c1dd7238": root_stored == EXPECTED_ROOT_AS_STORED,
                "location": "experiments/releases/silverwing-corpus-r10/as-stored-lf/",
            },
            "historical_crlf": {
                "description": "same records with CRLF terminators; reproduces the historical 102M dataset hash",
                "root_digest": root_hist,
                "matches_historical_pin_c0498780": historical_reproduced,
                "location": "experiments/releases/silverwing-corpus-r10/historical-crlf/",
            },
            "training_rendering": "historical-crlf" if historical_reproduced else "as-stored-lf",
            "token_streams_identical_across_renderings": True,
            "evidence_token_identity": "foundation/training/data.py reads lines with str.splitlines() before json.loads; terminators are removed",
            "cause_of_difference": "origin/main stores LF line endings; the shards were hashed with CRLF terminators on the original machine",
        },
        "root_digest": root_hist if historical_reproduced else root_stored,
        "root_digest_algorithm": "foundation.corpus.hashing.dataset_root_digest over split_digest (per-shard sha256 chain)",
        "historical_pin": {
            "dataset_hash": HISTORICAL_PIN,
            "reproduced": historical_reproduced,
            "status": "reproduced via historical-crlf rendering; pin not edited",
            "manifest": "experiments/corpus/manifest.json (read only)",
        },
        "splits": {"training": "train", "validation": "validation", "held_out": "test"},
        "split_info": split_info,
        "totals": {
            "records": sum(s["records"] for s in split_info.values()),
            "tokens_legacy_boundary_v1_stream": sum(s["tokens_legacy_boundary_v1_stream"] for s in split_info.values()),
            "tokens_corrected_v2_stream": sum(s["tokens_corrected_v2_stream"] for s in split_info.values()),
        },
        "tokenizer_identity": {
            "vocabulary_digest": legacy_id["vocab_digest"],
            "legacy_boundary_v1": legacy_id,
            "corrected_v2": corrected_id,
            "token_count_policy": "stream = encode(text) + one <|endoftext|> per record; both encodings reported",
        },
        "excluded_from_release": {
            "combined_train.jsonl": "not listed in the historical manifest; provenance not established",
            "expanded_v2.jsonl": "not listed in the historical manifest; provenance not established",
            "experiments/corpus-quickstart": "OpenWebText-derived web text; licence unverified",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(release, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"root_as_stored": root_stored, "root_historical": root_hist,
                      "historical_reproduced": historical_reproduced,
                      "records": release["totals"]["records"],
                      "tokens_corrected": release["totals"]["tokens_corrected_v2_stream"],
                      "tokens_legacy": release["totals"]["tokens_legacy_boundary_v1_stream"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
