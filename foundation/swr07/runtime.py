"""Official-checkpoint GPU qualification and controlled SW-R07 execution.

All heavyweight imports are lazy so metadata/tests remain usable on CPU-only
hosts.  No function in this module promotes a checkpoint or claims production
readiness.  Qualification is limited to the exact loaded checkpoint and runtime.
"""
from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterable

from foundation.swr07.artifacts import (
    ROOT,
    assert_disjoint_training_and_qualification,
    directory_manifest,
    load_json,
    sha256,
    source_model,
    verify_model_files,
    verify_runtime_files,
    write_json,
)
from foundation.swr07.benchmark import read_jsonl, score_response

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DEFAULT_DECODING = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "enable_thinking": False,
}


def cuda_snapshot() -> dict[str, Any]:
    """Return environment information without treating it as qualification."""
    try:
        import torch
    except Exception as exc:
        return {"cuda_available": False, "torch_available": False, "error": f"{type(exc).__name__}: {exc}"}
    result: dict[str, Any] = {
        "torch_available": True,
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "devices": [],
    }
    if result["cuda_available"]:
        for index in range(result["device_count"]):
            properties = torch.cuda.get_device_properties(index)
            result["devices"].append({
                "index": index, "name": properties.name,
                "total_memory_bytes": properties.total_memory,
                "major": properties.major, "minor": properties.minor,
            })
    return result


def verify_runtime_environment() -> dict[str, Any]:
    """Enforce the pinned runtime before importing or loading a model."""
    from importlib.metadata import version
    from packaging.version import Version
    import torch

    config = load_json(ROOT / "configs/swr07_runtime.json")
    expected = {
        "transformers": config["transformers"]["version"],
        "accelerate": config["accelerate"]["version"],
        "peft": config["peft"]["version"],
        "huggingface-hub": config["huggingface_hub"]["version"],
    }
    actual = {name: version(name) for name in expected}
    if actual != expected:
        raise RuntimeError(f"SW-R07 runtime pins do not match: {actual} != {expected}")
    torch_version = Version(torch.__version__.split("+")[0])
    if torch_version < Version(config["torch"]["minimum_version"]):
        raise RuntimeError(f"Torch {torch.__version__} is below required {config['torch']['minimum_version']}")
    try:
        from transformers.models.qwen3_5 import Qwen3_5ForConditionalGeneration  # noqa: F401
        from transformers.models.auto.modeling_auto import AutoModelForMultimodalLM  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("pinned Transformers release lacks the required Qwen3.5 classes") from exc
    return {"status": "pinned_runtime_verified", "packages": actual, "torch_version": torch.__version__}


def assert_qualification_runtime(report: dict[str, Any]) -> None:
    """Require the recorded qualification runtime to match this process."""
    current = verify_runtime_environment()
    recorded = report.get("runtime")
    if not isinstance(recorded, dict) or recorded.get("packages") != current["packages"]:
        raise RuntimeError("GPU qualification runtime package pins differ from this process")
    if recorded.get("torch_version") != current["torch_version"]:
        raise RuntimeError("GPU qualification Torch build differs from this process")


def verify_official_checkpoint(model_name: str, model_path: str | Path) -> dict[str, Any]:
    """Verify weights and runtime files before any Transformers model load."""
    weights = verify_model_files(model_name, model_path)
    runtime = verify_runtime_files(model_name, model_path)
    config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    expected = source_model(model_name)
    if config.get("architectures") != [expected["architecture"]]:
        raise ValueError(f"architecture mismatch for {model_name}: {config.get('architectures')}")
    if config.get("model_type") != expected["model_type"]:
        raise ValueError(f"model_type mismatch for {model_name}")
    return {"weights": weights, "runtime": runtime, "architecture_verified": True, "model_type_verified": True}


def load_official_model(model_name: str, model_path: str | Path, *, device: str | None = None, adapter_path: str | Path | None = None):
    """Load a verified official checkpoint with remote code disabled."""
    verify_runtime_environment()
    verify_official_checkpoint(model_name, model_path)
    import torch
    from transformers.models.auto.modeling_auto import AutoModelForCausalLM, AutoModelForMultimodalLM
    from transformers.models.auto.tokenization_auto import AutoTokenizer

    model_class = AutoModelForMultimodalLM if source_model(model_name)["model_type"] == "qwen3_5" else AutoModelForCausalLM
    options: dict[str, Any] = {
        "torch_dtype": "bfloat16",
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    if device is not None:
        options["device_map"] = {"": device}
    model = model_class.from_pretrained(str(model_path), **options)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=False, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if adapter_path is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    return model, tokenizer


def apply_lora(model, *, rank: int = 8, alpha: int = 16, targets: Iterable[str] | None = None):
    """Freeze the base and attach LoRA only to modules present in the model."""
    from peft import LoraConfig, get_peft_model

    requested = list(targets or DEFAULT_TARGETS)
    module_names = {name.rsplit(".", 1)[-1] for name, module in model.named_modules() if isinstance(module, __import__("torch").nn.Module)}
    present = [name for name in requested if name in module_names]
    if not present:
        raise ValueError("no requested LoRA target modules exist in the verified architecture")
    config = LoraConfig(
        r=int(rank), lora_alpha=int(alpha), target_modules=present,
        bias="none", task_type="CAUSAL_LM",
    )
    adapted = get_peft_model(model, config)
    trainable = [name for name, parameter in adapted.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("LoRA produced no trainable parameters")
    adapted.swr07_target_modules = present
    return adapted, present


def _adapter_state(model) -> dict[str, Any]:
    import torch
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if "lora_" in name
    }


def _assert_adapter_equal(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    import torch
    if set(expected) != set(actual):
        raise ValueError("adapter reload changed parameter names")
    for name in expected:
        if not torch.equal(expected[name], actual[name]):
            raise ValueError(f"adapter reload changed parameter: {name}")


def _memory_snapshot() -> dict[str, int]:
    import torch
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "max_allocated_bytes": torch.cuda.max_memory_allocated(),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def qualify_gpu(model_name: str, model_path: str | Path, output_dir: str | Path, *, device: str = "cuda:0", approval_reference: str | None = None, external_allocation: bool = False) -> dict[str, Any]:
    """Qualify real model forward/backward/optimizer/save/reload on a GPU.

    The function writes a failed/blocked report on every error.  It never marks
    a checkpoint promoted and never treats device detection as a pass.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "gpu_qualification.json"
    started = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": "swr07-gpu-qualification-v1",
        "model": model_name,
        "model_path": str(model_path),
        "device_requested": device,
        "external_allocation": external_allocation,
        "approval_reference": approval_reference,
        "environment": cuda_snapshot(),
        "model_qualification": False,
        "production_ready": False,
        "checkpoint_promoted": False,
    }
    try:
        if external_allocation and not approval_reference:
            raise ValueError("external GPU allocation requires an explicit approval reference")
        import torch
        if not torch.cuda.is_available():
            report["status"] = "blocked_no_cuda_device"
            report["error"] = "No accessible CUDA device; model qualification was not run"
            write_json(report_path, report)
            return report
        if device not in {f"cuda:{i}" for i in range(torch.cuda.device_count())}:
            raise ValueError(f"requested device is not allocated: {device}")
        runtime_info = verify_runtime_environment()
        report["runtime"] = runtime_info
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer = load_official_model(model_name, model_path, device=device)
        model, targets = apply_lora(model)
        model.train()
        model.config.use_cache = False
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError("no trainable parameters after LoRA attachment")
        optimizer = torch.optim.AdamW(trainable, lr=1e-4)
        prompt = "Answer the following arithmetic question with only the number: 2+2."
        encoded = tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        labels = encoded["input_ids"].clone()
        before = _adapter_state(model)
        timings: dict[str, float] = {}
        mark = time.perf_counter()
        output_value = model(**encoded, labels=labels, use_cache=False)
        loss = output_value.loss
        if loss is None or not math.isfinite(float(loss.detach().cpu())):
            raise ValueError("model forward produced a non-finite loss")
        torch.cuda.synchronize()
        timings["forward_seconds"] = time.perf_counter() - mark
        mark = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        timings["backward_seconds"] = time.perf_counter() - mark
        mark = time.perf_counter()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        timings["optimizer_step_seconds"] = time.perf_counter() - mark
        after = _adapter_state(model)
        changed = [name for name in before if not torch.equal(before[name], after[name])]
        if not changed:
            raise ValueError("optimizer step did not change any LoRA parameter")
        adapter_dir = output / "unpromoted-adapter"
        model.save_pretrained(adapter_dir, safe_serialization=True)
        tokenizer.save_pretrained(adapter_dir)
        expected_after = _adapter_state(model)
        adapter_metadata = {
            "status": "unpromoted_qualification_adapter",
            "base_model": model_name,
            "base_revision": source_model(model_name)["revision"],
            "base_sha256": {item["path"]: item.get("sha256") for item in source_model(model_name)["files"] if item["path"].endswith(".safetensors")},
            "targets": targets,
            "rank": 8,
            "alpha": 16,
            "training_example": "fixed arithmetic forward/backward qualification probe; not benchmark training",
            "qualification_answers_used": False,
        }
        write_json(adapter_dir / "swr07_adapter.json", adapter_metadata)
        # Release the large base before the required reload check.
        del model, optimizer, output_value, loss, encoded, labels
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        reloaded_base, _ = load_official_model(model_name, model_path, device=device)
        from peft import PeftModel
        reloaded = PeftModel.from_pretrained(reloaded_base, str(adapter_dir), is_trainable=False)
        _assert_adapter_equal(expected_after, _adapter_state(reloaded))
        reload_equal = True
        report.update({
            "status": "passed_for_this_checkpoint_and_runtime",
            "model_qualification": True,
            "checks": {
                "allocation": True,
                "forward_finite_loss": True,
                "backward_completed": True,
                "optimizer_changed_lora_parameters": True,
                "checkpoint_saved": True,
                "checkpoint_reloaded_equal": reload_equal,
            },
            "changed_lora_parameters": changed,
            "timings_seconds": timings,
            "total_seconds": time.perf_counter() - started,
            "memory": _memory_snapshot(),
            "adapter_path": str(adapter_dir),
            "adapter_status": "unpromoted",
            "limitations": "Qualifies only this exact checkpoint/runtime and probe; not benchmark capability, production isolation, or promotion.",
        })
    except Exception as exc:
        report.update({
            "status": "failed_or_blocked",
            "model_qualification": False,
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": time.perf_counter() - started,
            "memory": _memory_snapshot(),
        })
    write_json(report_path, report)
    return report


def generate_text(model, tokenizer, prompt: str, *, seed: int = 0, max_new_tokens: int = 256, decoding: dict[str, Any] | None = None, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Generate through the official chat template with a fixed protocol."""
    import torch
    settings = dict(DEFAULT_DECODING)
    settings.update(decoding or {})
    messages = [{"role": "user", "content": prompt}]
    template_options: dict[str, Any] = {
        "tokenize": False, "add_generation_prompt": True,
        "enable_thinking": settings.pop("enable_thinking", False),
    }
    if tools is not None:
        template_options["tools"] = tools
    rendered = tokenizer.apply_chat_template(messages, **template_options)
    encoded = tokenizer(rendered, return_tensors="pt")
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        generated = model.generate(
            **encoded, max_new_tokens=int(max_new_tokens),
            pad_token_id=tokenizer.pad_token_id,
            **settings,
        )
    new_ids = generated[0][encoded["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_ids, skip_special_tokens=False)
    visible = tokenizer.decode(new_ids, skip_special_tokens=True)
    return {
        "prompt": prompt,
        "rendered_prompt": rendered,
        "raw_output": raw,
        "visible_output": visible,
        "generated_token_count": len(new_ids),
        "finish_reason": "length" if len(new_ids) >= int(max_new_tokens) else "stop_or_eos",
        "seed": seed,
        "decoding": {**settings, "enable_thinking": False, "max_new_tokens": int(max_new_tokens)},
    }


def evaluate_items(model, tokenizer, items: Iterable[dict[str, Any]], *, seed: int = 0, max_new_tokens: int = 256) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate and score native/text items without executing any tool call."""
    raw: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if item.get("allow_tools"):
            raise ValueError("tool items require the separately gated tool evaluator")
        generation = generate_text(model, tokenizer, item["prompt"], seed=seed + index, max_new_tokens=max_new_tokens)
        score = score_response(generation["visible_output"], item)
        record = {"item_id": item["id"], "domain": item["domain"], **generation, "score": score}
        raw.append(record)
        scores.append(score)
    correct = sum(bool(item["correct"]) for item in scores)
    return raw, {"items": len(scores), "correct": correct, "accuracy": correct / len(scores) if scores else None}


def train_adapter(model_name: str, model_path: str | Path, training_data: str | Path, output_dir: str | Path, *, qualification_data: str | Path, qualification_report: str | Path, steps: int = 32, seed: int = 0, device: str = "cuda:0") -> dict[str, Any]:
    """Run fixed-step LoRA adaptation after model-specific GPU qualification."""
    import torch
    qualification = json.loads(Path(qualification_report).read_text(encoding="utf-8"))
    if not qualification.get("model_qualification") or qualification.get("model") != model_name:
        raise RuntimeError("adaptation requires a passed GPU qualification for the same model")
    if qualification.get("device_requested") != device:
        raise RuntimeError("adaptation device must match the qualified device")
    assert_qualification_runtime(qualification)
    required_checks = {"allocation", "forward_finite_loss", "backward_completed", "optimizer_changed_lora_parameters", "checkpoint_saved", "checkpoint_reloaded_equal"}
    if not required_checks.issubset(qualification.get("checks", {})) or not all(qualification["checks"].get(name) for name in required_checks):
        raise RuntimeError("GPU qualification is incomplete")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU-backed adaptation requires an accessible qualified CUDA runtime")
    train_rows = [row for row in read_jsonl(training_data) if row.get("split") == "train"]
    qualification_rows = read_jsonl(qualification_data)
    assert_disjoint_training_and_qualification(train_rows, qualification_rows)
    if not train_rows:
        raise ValueError("training split is empty")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_official_model(model_name, model_path, device=device)
    model, targets = apply_lora(model)
    model.train()
    model.config.use_cache = False
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    rng = random.Random(seed)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step in range(int(steps)):
        row_index = rng.randrange(len(train_rows))
        row = train_rows[row_index]
        messages = [{"role": "user", "content": row["prompt"]}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt_ids = tokenizer(rendered, return_tensors="pt")["input_ids"][0]
        response_ids = tokenizer(row["response"], return_tensors="pt")["input_ids"][0]
        ids = torch.cat([prompt_ids, response_ids]).unsqueeze(0).to(device)
        labels = torch.cat([torch.full_like(prompt_ids, -100), response_ids]).unsqueeze(0).to(device)
        result = model(input_ids=ids, labels=labels, use_cache=False)
        if result.loss is None or not math.isfinite(float(result.loss.detach().cpu())):
            raise ValueError("non-finite training loss")
        result.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        history.append({"step": step + 1, "training_row_index": row_index, "training_id": row.get("id"), "loss": float(result.loss.detach().cpu())})
    adapter_dir = output / "unpromoted-adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    report = {
        "schema_version": "swr07-training-report-v1",
        "status": "completed_fixed_step_unpromoted",
        "model": model_name,
        "base_revision": source_model(model_name)["revision"],
        "training_data": str(training_data),
        "training_data_sha256": sha256(training_data),
        "qualification_data": str(qualification_data),
        "qualification_data_sha256": sha256(qualification_data),
        "gpu_qualification_report": str(qualification_report),
        "base_sha256": {item["path"]: item.get("sha256") for item in source_model(model_name)["files"] if item["path"].endswith(".safetensors")},
        "qualification_answers_used_for_training": False,
        "steps_requested": int(steps), "steps_completed": len(history),
        "history": history, "targets": targets,
        "duration_seconds": time.perf_counter() - started,
        "adapter_path": str(adapter_dir), "adapter_status": "unpromoted",
        "production_ready": False,
        "limitations": "Fixed-step adaptation is not a controlled improvement result until a matched baseline/adapted evaluation is independently verified.",
    }
    report["adapter_files"] = directory_manifest(adapter_dir)
    # Re-verify the official base after adaptation; an adapter run must not
    # mutate or replace the source checkpoint.
    verify_official_checkpoint(model_name, model_path)
    write_json(output / "training_report.json", report)
    return report


__all__ = [
    "DEFAULT_DECODING", "DEFAULT_TARGETS", "apply_lora", "assert_qualification_runtime", "cuda_snapshot",
    "evaluate_items", "generate_text", "load_official_model", "qualify_gpu",
    "train_adapter", "verify_official_checkpoint", "verify_runtime_environment",
]
