"""SW-R10.1 Task 2: independent corpus verification.

Recomputes every digest from bytes. It does not trust the stored release JSON. It checks:
- the as-stored LF shards against origin/main commit 890857c (git show);
- the historical CRLF rendering against the historical pin c0498780;
- record-level hashes, split digests, root digests;
- token counts under legacy-boundary-v1 and corrected-v2, and whether the token streams agree across renderings.
Writes experiments/sw-r10/SW-R10.1-CORPUS-VERIFICATION.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # import this repo's foundation/, not another copy

from foundation.corpus.hashing import dataset_root_digest, split_digest, stream_sha256
from foundation.tokenizer import TokenizerV2
from foundation.tokenizer.tokenizer import ENCODING_CORRECTED_V2

ROOT = Path(__file__).resolve().parent.parent
REL = ROOT / "experiments" / "releases" / "silverwing-corpus-r10"
SOURCE_COMMIT = "890857c2890804c397dbad822af73eef728d7a91"
SPLITS = ["train", "validation", "test"]
PIN = "c049878033198f7197376e8de93ef94e41a3563e0a53ba4afe8db88efc936445"
LF_EXPECTED = "c1dd72383c875bacb468a739dfe8ed3688b85c0d325b26bed7aaca3b26574ae3"


def records(path: Path) -> list[str]:
    return [l for l in path.read_bytes().decode("utf-8").splitlines() if l.strip()]


def rendering(name: str) -> dict:
    d = REL / name
    shards = {s: d / f"{s}.0.jsonl" for s in SPLITS}
    split_d = {s: split_digest([p]) for s, p in shards.items()}
    recs = {s: records(p) for s, p in shards.items()}
    record_hashes = {s: [hashlib.sha256(r.encode("utf-8")).hexdigest() for r in recs[s]] for s in SPLITS}
    return {
        "location": str(d.relative_to(ROOT)),
        "shard_sha256": {s: stream_sha256(p) for s, p in shards.items()},
        "split_digest": split_d,
        "root_digest": dataset_root_digest(split_d),
        "record_count": {s: len(recs[s]) for s in SPLITS},
        "record_hash_chain": {s: hashlib.sha256("".join(record_hashes[s]).encode()).hexdigest() for s in SPLITS},
        "_recs": recs,
    }


def git_shard_hash(split: str) -> str:
    raw = subprocess.run(["git", "show", f"{SOURCE_COMMIT}:experiments/corpus/{split}.0.jsonl"],
                         cwd=ROOT, capture_output=True, check=True).stdout
    return hashlib.sha256(raw).hexdigest()


def token_counts(recs: dict[str, list[str]]) -> dict:
    out = {}
    tok_legacy = TokenizerV2.load(ROOT / "experiments" / "tokenizer")
    tok_corr = TokenizerV2(merges=tok_legacy.merges, special_tokens=tok_legacy.special_tokens,
                           version=tok_legacy.version, encoding=ENCODING_CORRECTED_V2)
    streams = {}
    for label, tok in (("legacy-boundary-v1", tok_legacy), ("corrected-v2", tok_corr)):
        total, text_only = {}, {}
        for s in SPLITS:
            ids_all = [tuple(tok.encode(json.loads(line)["text"])) for line in recs[s]]
            text_only[s] = sum(len(i) for i in ids_all)
            total[s] = text_only[s] + len(ids_all)  # release policy: one <|endoftext|> per record
            streams[(label, s)] = ids_all
        out[label] = {"stream_with_eos_per_record": total, "text_only": text_only}
    return out, streams


def main() -> None:
    as_stored = rendering("as-stored-lf")
    crlf = rendering("historical-crlf")
    counts, streams_lf = token_counts(as_stored.pop("_recs"))
    _, streams_crlf = token_counts(crlf.pop("_recs"))
    git_match = {s: git_shard_hash(s) == as_stored["shard_sha256"][s] for s in SPLITS}
    doc = {
        "schema": "sw10.1-corpus-verification-v1",
        "method": "recomputed from bytes; not read from the stored release JSON",
        "source_commit": SOURCE_COMMIT,
        "as_stored_lf": as_stored | {"root_matches_expected_c1dd7238": as_stored["root_digest"] == LF_EXPECTED},
        "historical_crlf": crlf | {"root_matches_historical_pin_c0498780": crlf["root_digest"] == PIN},
        "as_stored_shard_equals_origin_main_blob": git_match,
        "token_counts": counts,
        "token_counts_match_release_totals": {
            "legacy-boundary-v1": sum(counts["legacy-boundary-v1"]["stream_with_eos_per_record"].values()) == 354861,
            "corrected-v2": sum(counts["corrected-v2"]["stream_with_eos_per_record"].values()) == 126722,
        },
        "token_streams_identical_across_renderings": {
            f"{label}:{s}": streams_lf[(label, s)] == streams_crlf[(label, s)]
            for (label, s) in streams_lf
        },
        "provenance_note": {
            "pin_preserved": "c0498780… is the historical dataset_hash; it is reported, never replaced.",
            "crlf_cause": "INFERENCE: the historical hashing ran on a Windows machine (backslash paths in run records), "
                          "so CRLF terminators are the likely cause of the difference. Not directly observed.",
            "source_commit_of_bytes": f"{SOURCE_COMMIT} (origin/main); generation code commit 3cb2315",
            "original_raw_math": "experiments/raw-math is absent locally; the generation step cannot be re-run from raw input",
        },
        "licence": "project-generated internal text; licence review pending before any external use",
    }
    doc["verdict"] = "PASS" if (doc["as_stored_lf"]["root_matches_expected_c1dd7238"]
                                and doc["historical_crlf"]["root_matches_historical_pin_c0498780"]
                                and all(git_match.values())
                                and all(doc["token_streams_identical_across_renderings"].values())
                                and all(doc["token_counts_match_release_totals"].values())) else "FAIL"
    (ROOT / "experiments/sw-r10/SW-R10.1-CORPUS-VERIFICATION.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": doc["verdict"], "lf_root": as_stored["root_digest"][:12],
                      "crlf_root": crlf["root_digest"][:12], "git_match": git_match, "tokens": counts}))


if __name__ == "__main__":
    main()
