"""Artifact bootstrap and checker (SW-R08M).

Two modes:

``check``  Verify that the assets a command needs are present. Exit 1 with an
           actionable message when production assets are missing.
``smoke``  Create a clearly labelled, SYNTHETIC test-only tokenizer and
           randomly initialised checkpoint for exercising the code paths.
           The output is never a pretrained or intelligent model.

Usage (any OS; run from the repository root)::

    python scripts/bootstrap_artifacts.py check --tokenizer-dir experiments/tokenizer
    python scripts/bootstrap_artifacts.py smoke --out-dir experiments/smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SMOKE_LABEL = "SYNTHETIC-SMOKE-TEST-ONLY: randomly initialised; not a pretrained or capable model"
SMOKE_MODEL = {
    "model_name": "silverwing-decoder-v2",
    "vocab_size": 260,
    "block_size": 32,
    "n_layer": 2,
    "n_head": 4,
    "n_kv_head": 2,
    "n_embd": 64,
    "mlp_hidden_size": 128,
}
MISSING_HELP = (
    "Production assets are not stored in this repository (they are ignored by git).\n"
    "  - Regenerate the tokenizer:  python scripts/train_tokenizer.py  (see docs/ARTIFACTS.md)\n"
    "  - Obtain a checkpoint from the project owner and place it at the path in your config.\n"
    "  - For code-path testing only:  python scripts/bootstrap_artifacts.py smoke"
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(tokenizer_dir: Path, checkpoint: Path | None) -> int:
    missing = []
    if not (tokenizer_dir / "config.json").exists():
        missing.append(str(tokenizer_dir / "config.json"))
    if checkpoint is not None and not checkpoint.is_file():
        missing.append(str(checkpoint))
    if missing:
        print("MISSING ARTIFACTS:", *missing, sep="\n  - ", file=sys.stderr)
        print(MISSING_HELP, file=sys.stderr)
        return 1
    print("all requested artifacts present")
    return 0


def smoke(out_dir: Path, seed: int) -> dict:
    import torch

    from foundation.model import ModelConfig, build_model
    from foundation.tokenizer import TokenizerV2
    from foundation.training.checkpoint import save_checkpoint

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = out_dir / "tokenizer"
    TokenizerV2(merges=[]).save(tok_dir)

    cfg = ModelConfig.from_dict(SMOKE_MODEL)
    torch.manual_seed(seed)
    model = build_model(cfg)
    ckpt_path = save_checkpoint(
        out_dir / "checkpoints",
        step=0,
        model=model,
        optimizer=None,
        run_id="smoke",
        config_digest="synthetic-smoke",
        tokenizer_hash=TokenizerV2(merges=[]).digest(),
        dataset_hash=None,
        git_commit="smoke",
        model_config_digest=cfg.digest(),
        filename="SYNTHETIC-smoke.pt",
    )
    files = {
        "tokenizer/config.json": tok_dir / "config.json",
        "checkpoints/SYNTHETIC-smoke.pt": ckpt_path,
    }
    manifest = {
        "label": SMOKE_LABEL,
        "kind": "synthetic-smoke",
        "production_asset": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "model_config": SMOKE_MODEL,
        "model_config_digest": cfg.digest(),
        "files": {
            name: {"sha256": sha256_of(path), "bytes": path.stat().st_size}
            for name, path in files.items()
        },
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "SYNTHETIC-SMOKE-ONLY.txt").write_text(SMOKE_LABEL + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    chk = sub.add_parser("check", help="verify required artifacts are present")
    chk.add_argument("--tokenizer-dir", type=Path, default=Path("experiments/tokenizer"))
    chk.add_argument("--checkpoint", type=Path, default=None)
    sm = sub.add_parser("smoke", help="create SYNTHETIC test-only artifacts")
    sm.add_argument("--out-dir", type=Path, default=Path("experiments/smoke"))
    sm.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args.tokenizer_dir, args.checkpoint)
    manifest = smoke(args.out_dir, args.seed)
    print(f"wrote {args.out_dir} ({len(manifest['files'])} files) — {SMOKE_LABEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
