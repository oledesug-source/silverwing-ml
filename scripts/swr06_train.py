#!/usr/bin/env python3
"""Train a reproducible Silverwing-specific LoRA derivative of the acquired GGUF.

Only the preserved training split is sampled.  Validation records are used only
for a final loss report; qualification sets and their answers are never inputs
to optimization or checkpoint selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from foundation.swr06.adapter import HFAdapter, file_sha256, memory_usage, now
from foundation.swr06.lora import DEFAULT_TARGETS, apply_lora, lora_parameters, save_adapter

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/swr06_protocol.json"
DATA = ROOT / "benchmarks/swr05/training.jsonl"
MODEL = ROOT / "models/swr06/SmolLM2-135M-Instruct.Q4_1.gguf"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


def _example(adapter: HFAdapter, row: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    prompt_text = adapter.render_prompt([{"role": "user", "content": row["instruction"]}])
    prompt_ids = adapter.encode(prompt_text)
    response_ids = adapter.encode(row["response"] + "<|im_end|>\n")
    truncated = False
    if len(response_ids) > max_tokens - 2:
        response_ids = response_ids[: max_tokens - 2]
        truncated = True
    available = max_tokens - len(response_ids)
    if available < 1:
        raise ValueError("sequence budget leaves no prompt tokens")
    if len(prompt_ids) > available:
        prompt_ids = prompt_ids[-available:]
        truncated = True
    ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids
    return {
        "input_ids": ids, "labels": labels, "prompt_tokens": len(prompt_ids),
        "response_tokens": len(response_ids), "truncated": truncated,
        "rendered_prompt": prompt_text,
    }


def _loss(adapter: HFAdapter, example: dict[str, Any]) -> float:
    ids = torch.tensor([example["input_ids"]], dtype=torch.long)
    labels = torch.tensor([example["labels"]], dtype=torch.long)
    with torch.no_grad():
        output = adapter.model(
            input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
            use_cache=False,
        )
    return float(output.loss.detach().cpu())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output", default="experiments/checkpoints/swr06-smollm2-lora-run1")
    parser.add_argument("--smoke", action="store_true", help="One-step development run; not a qualification checkpoint")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    adaptation = protocol["adaptation"]
    steps = 1 if args.smoke else int(args.steps or adaptation["steps"])
    if steps < 1:
        parser.error("steps must be positive")
    expected_data_hash = adaptation["training_data_sha256"]
    actual_data_hash = file_sha256(DATA)
    if actual_data_hash != expected_data_hash:
        raise ValueError(f"training data hash changed: {actual_data_hash} != {expected_data_hash}")
    if file_sha256(PROTOCOL) == "":
        raise ValueError("protocol hash unavailable")
    rows = _rows()
    train = [row for row in rows if row.get("split") == "train"]
    validation = [row for row in rows if row.get("split") == "validation"]
    if len(train) != 3551 or len(validation) != 365:
        raise ValueError("unexpected preserved train/validation split")
    # Exact prompt overlap is an additional guard, not a semantic independence
    # claim.  No qualification item is read into the training sampler.
    qualification_prompts = set()
    for name in ("math", "general", "unified-diagnostic", "regression", "tool"):
        release = json.loads((ROOT / f"benchmarks/swr05/{name}.json").read_text(encoding="utf-8"))
        qualification_prompts.update(str(item["prompt"]).strip() for item in release["items"])
    overlap = [row["id"] for row in train if str(row["instruction"]).strip() in qualification_prompts]
    if overlap:
        raise ValueError(f"training/qualification exact prompt overlap: {overlap[:5]}")
    rng = random.Random(int(adaptation["seed"]))
    selected = rng.sample(train, min(steps, len(train)))
    validation_selected = validation[:8]
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    base_hash = file_sha256(MODEL)
    print(f"loading foundation {base_hash}", file=sys.stderr, flush=True)
    adapter = HFAdapter(MODEL, n_ctx=protocol["generation"]["context_tokens"], n_threads=2)
    config = {
        "method": "LoRA", "rank": int(adaptation["rank"]), "alpha": float(adaptation["alpha"]),
        "targets": list(DEFAULT_TARGETS), "seed": int(adaptation["seed"]),
        "steps": steps, "learning_rate": float(adaptation["learning_rate"]),
        "max_sequence_tokens": int(adaptation["max_sequence_tokens"]),
        "training_data": str(DATA.relative_to(ROOT)), "training_data_sha256": actual_data_hash,
        "training_split": "train", "validation_split": "validation",
        "selected_training_ids": [row["id"] for row in selected],
        "qualification_answers_used_for_training": False,
        "checkpoint_selection": "fixed final step; no qualification score used",
        "base_gguf_sha256": base_hash,
    }
    apply_lora(
        adapter.model, rank=config["rank"], alpha=config["alpha"], targets=config["targets"], seed=config["seed"],
    )
    adapter.model.train()
    adapter.model.config.use_cache = False
    optimizer = torch.optim.AdamW(lora_parameters(adapter.model), lr=config["learning_rate"], foreach=False)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step, row in enumerate(selected, 1):
        example = _example(adapter, row, config["max_sequence_tokens"])
        ids = torch.tensor([example["input_ids"]], dtype=torch.long)
        labels = torch.tensor([example["labels"]], dtype=torch.long)
        step_started = time.perf_counter()
        output_result = adapter.model(
            input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False,
        )
        output_result.loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_parameters(adapter.model), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        record = {
            "step": step, "training_id": row["id"], "loss": float(output_result.loss.detach().cpu()),
            "input_tokens": len(example["input_ids"]), "supervised_tokens": example["response_tokens"],
            "prompt_tokens": example["prompt_tokens"], "truncated": example["truncated"],
            "seconds": time.perf_counter() - step_started, "memory": memory_usage(),
        }
        history.append(record)
        print(f"step {step}/{steps} loss={record['loss']:.6f} tokens={record['input_tokens']}", file=sys.stderr, flush=True)
    adapter.model.eval()
    validation_losses = []
    for row in validation_selected:
        example = _example(adapter, row, config["max_sequence_tokens"])
        validation_losses.append({"id": row["id"], "loss": _loss(adapter, example)})
    duration = time.perf_counter() - started
    adapter_path = output / "adapter.pt"
    adapter_info = save_adapter(adapter_path, adapter.model, base_gguf_sha256=base_hash, config=config)
    if file_sha256(MODEL) != base_hash:
        raise RuntimeError("original GGUF changed during adaptation")
    report = {
        "schema_version": "swr06-adaptation-report-v1", "created_at": _now(),
        "status": "completed_fixed_final_step" if not args.smoke else "smoke_not_qualified",
        "foundation": {"path": str(MODEL.relative_to(ROOT)), "sha256": base_hash, "unchanged": True},
        "adapter": adapter_info, "config": config,
        "hardware": {"device": "cpu", "torch_threads": 2, "platform": __import__("platform").platform(), "memory": memory_usage()},
        "duration_seconds": duration, "steps_done": len(history), "history": history,
        "validation": {"records": validation_losses, "mean_loss": sum(x["loss"] for x in validation_losses) / len(validation_losses), "used_for_checkpoint_selection": False},
        "training_examples": [{"id": row["id"], "source": row["source"], "split": row["split"]} for row in selected],
        "qualification_prompt_exact_overlap": overlap,
        "runtime": {"transformers": __import__("transformers").__version__, "torch": torch.__version__},
        "limitations": "LoRA adapter plus immutable external GGUF base; not native Silverwing pretraining and not production-qualified by training completion alone.",
    }
    _write(output / "training_report.json", report)
    report_name = "swr06-smoke-training-report.json" if args.smoke else "swr06-adapted-training-report.json"
    _write(ROOT / f"experiments/eval/{report_name}", report)
    print(json.dumps({"adapter": adapter_info, "steps": len(history), "duration_seconds": duration, "validation_mean_loss": report["validation"]["mean_loss"]}, indent=2), flush=True)
    adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
