#!/usr/bin/env python3
"""Build SW-R04 evidence registry and human/machine reports from final runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from foundation.swr04 import load_release
from foundation.swr04.benchmark import PROTOCOL_VERSION, SCORER_VERSION, file_sha256

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "experiments/eval"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def evidence(path: Path) -> dict[str, Any]:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": file_sha256(path)}


def main() -> None:
    manifest_path = ROOT / "configs/swr04_native_manifest.json"
    manifest = read_json(manifest_path)
    release_path = ROOT / "benchmarks/swr04/items.json"
    release = load_release(release_path)
    release_hash = file_sha256(release_path)
    if release.get("protocol_revision") != PROTOCOL_VERSION:
        raise ValueError("release protocol does not match runner")
    candidate_path = ROOT / "configs/pretrained_candidates.json"
    candidates = read_json(candidate_path)
    models = []
    native_rows = []
    tool_rows = []
    for entry in manifest["checkpoints"]:
        key = entry["key"]
        model_evidence = {}
        for mode, expected_n in (("native_only", 17), ("tool_assisted", 3)):
            path = EVAL / f"swr04-{key}-{mode}-final.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            result = read_json(path)
            if result.get("protocol_version") != PROTOCOL_VERSION:
                raise ValueError(f"wrong protocol in {path}")
            if result.get("scorer") != SCORER_VERSION:
                raise ValueError(f"wrong scorer in {path}")
            if result["benchmark"]["sha256"] != release_hash:
                raise ValueError(f"stale release hash in {path}")
            if result["mode"] != mode or result["metrics"]["n"] != expected_n:
                raise ValueError(f"wrong track or item count in {path}")
            model = result["model"]
            for field in ("checkpoint_path", "model_config_path", "dataset_hash", "checkpoint_sha256"):
                if model.get(field) != entry[field]:
                    raise ValueError(f"provenance mismatch in {path}: {field}")
            if result.get("production_ready") is not False or result.get("capability_qualified") is not False:
                raise ValueError(f"unexpected qualification in {path}")
            item = evidence(path)
            item["metrics"] = result["metrics"]
            model_evidence[mode] = item
            row = {
                "checkpoint": key,
                "mode": mode,
                "metrics": result["metrics"],
                "evidence": item,
            }
            (native_rows if mode == "native_only" else tool_rows).append(row)
        models.append({
            "key": key,
            "checkpoint_path": entry["checkpoint_path"],
            "model_config_path": entry["model_config_path"],
            "tokenizer_dir": manifest["tokenizer_dir"],
            "dataset_hash": entry["dataset_hash"],
            "checkpoint_sha256": entry["checkpoint_sha256"],
            "evidence": model_evidence,
            "environment": "development",
            "production_ready": False,
        })
    registry = {
        "schema_version": "swr04-evidence-registry-v1",
        "release": {
            "path": release_path.relative_to(ROOT).as_posix(),
            "sha256": release_hash,
            "schema_version": release["schema_version"],
            "protocol_revision": PROTOCOL_VERSION,
            "scorer": SCORER_VERSION,
            "item_count": len(release["items"]),
        },
        "native_manifest": {
            "path": manifest_path.relative_to(ROOT).as_posix(),
            "sha256": file_sha256(manifest_path),
        },
        "development": {"models": {model["key"]: model for model in models}},
        "pretrained_candidates": {
            "path": candidate_path.relative_to(ROOT).as_posix(),
            "sha256": file_sha256(candidate_path),
            "status": "pinned_metadata_only_not_evaluated",
            "candidate_count": len(candidates["candidates"]),
        },
        "production": {"models": {}},
        "native_capability_qualified": False,
        "production_ready": False,
    }
    write_json(ROOT / "configs/swr04_registry.json", registry)

    probe_paths = [
        EVAL / "swr04-trained300-final-context-probe.json",
        EVAL / "swr04-swr03-final-context-probe.json",
    ]
    probes = []
    for path in probe_paths:
        payload = read_json(path)
        probes.append({**evidence(path), "items": payload["items"], "method": payload["method"]})
    selftest_path = EVAL / "swr04-tool-selftest-final.json"
    selftest = read_json(selftest_path)
    evaluation = {
        "schema_version": "swr04-evaluation-v1",
        "status": "completed_with_qualifications",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "branch": "arena/052e533b-silverwing-ml",
            "base_commit": "99469171cbf1f0e04dbd228dafccdb834e2fdf51",
            "new_training_performed": False,
            "pretrained_weights_downloaded": False,
            "pretrained_runtime_loaded": False,
            "device": "cpu",
        },
        "release": registry["release"],
        "implementation_doc": "SW-R04-IMPLEMENTATION.md",
        "native_matrix": native_rows,
        "tool_assisted_matrix": tool_rows,
        "context_probes": probes,
        "restricted_tool_selftest": {**evidence(selftest_path), "result": selftest},
        "pretrained_candidates": {
            "registry": registry["pretrained_candidates"],
            "status": "blocked_no_local_weights_or_verified_runtime",
            "candidates": [
                {
                    "key": item["candidate_key"],
                    "revision": item["revision"],
                    "adapter_status": item["adapter_status"],
                    "local_result": item["local_result"],
                    "benchmark_status": item["benchmark_status"],
                }
                for item in candidates["candidates"]
            ],
        },
        "limitations": [
            "All eight preserved native checkpoints scored 0/17 in the native-only track.",
            "Tool-assisted model runs parsed 0/3 valid calls and executed 0 tools; this is a model result, not a tool-engine failure.",
            "The restricted arithmetic/Python engine passed separate known-answer tests; no model tool capability is inferred from that selftest. Python filesystem isolation is false and remains unqualified.",
            "No pretrained candidate was downloaded or loaded; advertised upstream scores are not used.",
            "CPU-only measurements are not accelerator or production qualification.",
            "The newly authored release has no semantic leakage or generalization claim.",
        ],
        "native_capability_qualified": False,
        "production_ready": False,
    }
    write_json(ROOT / "SW-R04-EVALUATION.json", evaluation)

    lines = [
        "# SW-R04 — Held-out Evaluation Infrastructure and Evidence",
        "",
        "## Status",
        "",
        "Infrastructure and raw native evidence are complete with qualifications. **Native capability failed; pretrained candidates are unverified; production readiness is false.** No fake-adapter, compatibility-check, or advertised-score result is used as capability evidence.",
        "",
        f"Release: `{release_path.relative_to(ROOT).as_posix()}`",
        f"SHA-256: `{release_hash}`",
        f"Protocol: `{PROTOCOL_VERSION}`; scorer: `{SCORER_VERSION}`.",
        "",
        "The native-only track evaluates all 17 items without tools. The three tool-marked items also have direct-answer `native_prompt` variants. The permissioned tool-assisted track evaluates only those three items.",
        "",
        "## Native-only results",
        "",
        "| Checkpoint | Correct | Parsed | Failed items | Generated tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in native_rows:
        m = row["metrics"]
        lines.append(f"| `{row['checkpoint']}` | {m['correct']}/{m['n']} | {m['parsed']}/{m['n']} | {m['failed_items']} | {m['total_generated_tokens']} |")
    lines += [
        "",
        "## Permissioned tool-assisted results",
        "",
        "| Checkpoint | Correct | Valid calls parsed | Tools executed | Failed items | Generated tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in tool_rows:
        m = row["metrics"]
        lines.append(f"| `{row['checkpoint']}` | {m['correct']}/{m['n']} | {m['tool_calls_parsed']}/{m['n']} | {m['tool_calls_executed']} | {m['failed_items']} | {m['total_generated_tokens']} |")
    lines += [
        "",
        "Every tool-assisted run ended with `no valid tool call parsed`. Full raw calls/observations (when present), token IDs, prompts, errors, and timing are in the final JSON files.",
        "",
        "## Independent infrastructure checks",
        "",
        "- Native context probes completed with finite logits at 32/128/512/2048 tokens for the 102M checkpoint and 32/64/96/128 tokens for the compact checkpoint. A full context window skips an impossible extra decode.",
        "- Separate known-answer arithmetic and printed-Python tool tests passed. Python programs with no stdout are treated as unsuccessful; full observations remain in evidence. Python filesystem isolation is **false** and remains unqualified.",
        "- Tool follow-ups retain the task, cap observation text at 32 characters, and use at most 16 new tokens. The compact worst-case probe fit within 120/128 tokens including generation.",
        "- The pretrained registry pins eight candidates by immutable revision and artifact hashes. No candidate has a local benchmark result; HTTP/GGUF candidates are blocked until endpoint artifact attestation exists.",
        "",
        "## Evidence and gates",
        "",
        "- Implementation and reproduction: `SW-R04-IMPLEMENTATION.md`",
        "- Machine report: `SW-R04-EVALUATION.json`",
        "- Evidence registry: `configs/swr04_registry.json`",
        "- Native manifest: `configs/swr04_native_manifest.json`",
        "- Pretrained candidate registry: `configs/pretrained_candidates.json`",
        "- Raw final runs: `experiments/eval/swr04-*-final.json`",
        "- Independent verification and completion gate: `SW-R04-INDEPENDENT-VERIFICATION.json`, `SW-R04-COMPLETION-GATE.json`",
        "",
        "**Native capability gate: failed. Pretrained qualification: blocked. Production promotion: blocked.**",
        "",
    ]
    (ROOT / "SW-R04-CAPABILITY-EVIDENCE.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"registry": "configs/swr04_registry.json", "evaluation": "SW-R04-EVALUATION.json", "native_runs": len(native_rows), "tool_runs": len(tool_rows), "release_sha256": release_hash}, indent=2))


if __name__ == "__main__":
    main()
