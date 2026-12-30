#!/usr/bin/env python3
"""Evaluate a pinned pretrained model from a verified local snapshot.

No pretrained model is downloaded by default.  A real run requires an exact
registry candidate, an immutable revision, and SHA-256 verification of the
local snapshot.  HTTP/GGUF candidates are blocked until the serving endpoint
can attest which artifact it loaded; a server-side model name alone is not
sufficient provenance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr04 import BenchmarkRunner
from foundation.swr04.pretrained import PretrainedAdapter
from foundation.swr04.provenance import (
    load_registry,
    resolve_candidate,
    verify_remote_code_manifest,
    verify_snapshot,
    write_snapshot_marker,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-key", required=True, help="key in configs/pretrained_candidates.json")
    parser.add_argument("--candidate-registry", default="configs/pretrained_candidates.json")
    parser.add_argument("--model", help="must match the registry base_model when supplied")
    parser.add_argument("--backend", choices=("transformers", "http"), default="transformers")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--revision", help="must exactly match the registry revision")
    parser.add_argument("--checkpoint-sha256", help="optional single-artifact hash; registry verification is authoritative")
    parser.add_argument("--snapshot-dir", help="exact revision cache path, or a local_dir snapshot with its provenance marker")
    parser.add_argument("--allow-download", action="store_true", help="explicitly permit snapshot_download before hash verification")
    parser.add_argument("--quantization", choices=("none", "4bit"))
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--reviewed-custom-code-manifest")
    parser.add_argument("--endpoint", help="reserved for a future attested HTTP backend")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--tool-format", choices=("auto", "xml", "json"), default="auto")
    parser.add_argument("--model-type", help="must match the registry model_type when supplied")
    parser.add_argument("--benchmark", default="benchmarks/swr04/items.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("native_only", "tool_assisted"), default="native_only")
    parser.add_argument("--allow-tools", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    registry = load_registry(args.candidate_registry)
    candidate = resolve_candidate(registry, args.candidate_key)
    if args.model is not None and args.model != candidate["base_model"]:
        parser.error("--model does not match the pinned candidate base_model")
    if args.revision is not None and args.revision != candidate["revision"]:
        parser.error("--revision does not match the pinned candidate revision")
    if args.model_type is not None and args.model_type != candidate["model_type"]:
        parser.error("--model-type does not match the pinned candidate model_type")
    if args.tool_format != "auto" and args.tool_format != candidate["tool_format"]:
        parser.error("--tool-format does not match the pinned candidate tool_format")
    if args.backend != candidate["backend"]:
        parser.error("selected backend does not match the pinned candidate backend")
    if args.backend == "http":
        parser.error("HTTP/GGUF evaluation is blocked until the endpoint can attest its exact artifact")
    quantization = args.quantization or candidate["quantization"]
    if quantization != candidate["quantization"]:
        parser.error("quantization does not match the pinned candidate")
    if args.mode == "tool_assisted" and not args.allow_tools:
        parser.error("tool_assisted requires explicit --allow-tools")
    if candidate["trust_remote_code"] and not args.trust_remote_code:
        parser.error("this candidate requires --trust-remote-code and a reviewed custom-code manifest")
    if not candidate["trust_remote_code"] and args.trust_remote_code:
        parser.error("trust_remote_code was not requested by the pinned candidate")

    snapshot_dir = args.snapshot_dir
    if args.allow_download:
        if not snapshot_dir:
            parser.error("--allow-download requires an explicit --snapshot-dir")
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            parser.error(f"snapshot download requires huggingface_hub: {exc}")
        snapshot_download(repo_id=candidate["base_model"], revision=candidate["revision"], local_dir=snapshot_dir)
        write_snapshot_marker(snapshot_dir, candidate)
    if not snapshot_dir:
        parser.error("--snapshot-dir is required for verified local pretrained evaluation")
    try:
        verification = verify_snapshot(candidate, snapshot_dir)
        review = None
        if candidate["trust_remote_code"]:
            if not args.reviewed_custom_code_manifest:
                parser.error("this candidate requires --reviewed-custom-code-manifest")
            review = verify_remote_code_manifest(candidate, verification, args.reviewed_custom_code_manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    if args.checkpoint_sha256:
        expected_hashes = {item["sha256"] for item in candidate["weight_files"]}
        if args.checkpoint_sha256 not in expected_hashes:
            parser.error("--checkpoint-sha256 is not one of the pinned candidate weight hashes")

    adapter = PretrainedAdapter(
        candidate["base_model"],
        backend=args.backend,
        device=args.device,
        revision=candidate["revision"],
        checkpoint_sha256=args.checkpoint_sha256,
        quantization=quantization,
        local_files_only=not args.allow_download,
        trust_remote_code=args.trust_remote_code,
        review_manifest=args.reviewed_custom_code_manifest,
        endpoint=args.endpoint,
        local_snapshot=snapshot_dir,
        artifact_verification=verification,
        model_id=args.model_id or args.candidate_key,
        candidate_key=args.candidate_key,
        tool_format=candidate["tool_format"],
        model_type=candidate["model_type"],
    )
    try:
        result = BenchmarkRunner(
            adapter,
            args.benchmark,
            mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            allow_tools=args.allow_tools,
            limit=args.limit,
            model_metadata=adapter.metadata(),
        ).run()
        result["candidate"] = {
            "key": args.candidate_key,
            "registry": args.candidate_registry,
            "revision": candidate["revision"],
            "base_model": candidate["base_model"],
            "license": candidate["license"],
        }
        result["provenance"] = verification
        result["custom_code_review"] = review
        result["evidence_class"] = "real_local_pretrained_verified_snapshot"
        result["capability_claim_allowed"] = False
        result["production_ready"] = False
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(json.dumps({"output": str(output), "mode": args.mode, "metrics": result["metrics"], "model": result["model"]}, indent=2, default=str))
    finally:
        del adapter


if __name__ == "__main__":
    main()
