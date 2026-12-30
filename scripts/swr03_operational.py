#!/usr/bin/env python3
"""Register SW-R03 development models and run an in-process service smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foundation.swr03 import InferenceService, ModelRegistry

PROMPT_TEMPLATE = "Question: {prompt}\nAnswer: "
BASELINE_HASH = "ea447c5890a74e176c0f3c0fafc2c31a1c0fbb44105734f04bea20056c9a21d6"
BASELINE_DATASET = "f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6"


def _entry(checkpoint: str, model_config: str, dataset_hash: str, checkpoint_hash: str, role: str) -> dict:
    return {
        "checkpoint_path": checkpoint,
        "model_config_path": model_config,
        "tokenizer_dir": "experiments/tokenizer",
        "checkpoint_sha256": checkpoint_hash,
        "dataset_hash": dataset_hash,
        "prompt_template": PROMPT_TEMPLATE,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "stop_on_eos": True,
        "production_ready": False,
        "role": role,
    }


def _entries() -> dict[str, dict]:
    report_path = Path("experiments/checkpoints/swr03-native/training_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "swr02-compact-baseline": _entry(
            "experiments/checkpoints/swr02-native/final.pt",
            "configs/swr02_model.yaml",
            BASELINE_DATASET,
            BASELINE_HASH,
            "swr02_compact_baseline",
        ),
        "swr03-compact-adapted": _entry(
            report["final_checkpoint"],
            report["model_config_path"],
            report["dataset_hash"],
            report["final_checkpoint_sha256"],
            "swr03_bounded_compact_adaptation",
        ),
    }


def _register(registry: ModelRegistry) -> dict:
    entries = _entries()
    registered = {}
    for model_id, entry in entries.items():
        try:
            existing = registry.get(model_id, "development")
        except KeyError:
            registry.register(model_id, entry, "development")
            registered[model_id] = "registered"
        else:
            comparable = dict(existing)
            comparable.pop("environment", None)
            if comparable != entry:
                raise ValueError(f"existing registry entry differs for {model_id}; refusing to overwrite")
            registered[model_id] = "already_registered"
    return {
        "status": registered,
        "development_models": sorted(registry.models("development")),
        "production_models": sorted(registry.models("production")),
        "production_ready": False,
    }


def _smoke(registry: ModelRegistry, output: Path) -> dict:
    service = InferenceService(registry, environment="development")
    before = service.health()
    metadata = service.switch_model("swr03-compact-adapted")
    prompt = "Compute 13 + 17."
    generated = service.generate(prompt, max_new_tokens=4)
    events = list(service.stream(prompt, max_new_tokens=4))
    evaluation = service.evaluate("benchmarks/swr03/heldout.jsonl", max_new_tokens=4, limit=1)
    result = {
        "schema_version": "swr03-service-smoke-v1",
        "health_before": before,
        "switched_model": metadata,
        "health_after": service.health(),
        "generation": generated,
        "stream_events": events,
        "evaluation": evaluation,
        "production_ready": False,
        "native_capability_qualified": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {
        "output": str(output),
        "health_after": result["health_after"],
        "generated_token_ids": generated["token_ids"],
        "stream_event_count": len(events),
        "evaluation_metrics": evaluation["metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("register", "smoke", "all"), default="all")
    parser.add_argument("--registry", default="configs/swr03_registry.json")
    parser.add_argument("--output", default="experiments/eval/swr03-service-smoke.json")
    args = parser.parse_args()
    registry = ModelRegistry(args.registry)
    result = {}
    if args.action in {"register", "all"}:
        result["registration"] = _register(registry)
    if args.action in {"smoke", "all"}:
        result["smoke"] = _smoke(registry, Path(args.output))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
