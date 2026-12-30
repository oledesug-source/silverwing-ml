"""Bounded, resumable SW-R03 response-masked adaptation.

The SW-R03 data format is deliberately explicit: one complete SFT example per
block.  This avoids dropping prompt-only context when packed blocks contain
no supervised target.  Only response tokens and the example terminator are
supervised; prompt, format markers, and right-padding are ignored.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from foundation.model import ModelConfig, build_model
from foundation.sft.dataset import IGNORE_INDEX, SftExample, _tokenize_example
from foundation.tokenizer import TokenizerV2
from foundation.training.checkpoint import (
    capture_rng_state,
    checkpoint_sha256,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from foundation.training.data import ShuffledBatchStream
from foundation.training.optimizer import build_optimizer
from foundation.training.repo import git_commit, require_clean_repo
from foundation.training.scheduler import schedule_lr


_INT_FIELDS = {
    "batch_size", "grad_accum_steps", "block_size", "max_steps",
    "stop_after_steps", "warmup_steps", "seed", "log_steps", "eval_steps",
    "eval_sequences", "save_steps", "early_stopping_patience",
}
_FLOAT_FIELDS = {"lr", "min_lr_ratio", "weight_decay", "eps", "grad_clip", "min_delta"}
_BOOL_FIELDS = {"require_clean_repo"}


def _coerce(name: str, value: Any) -> Any:
    if value is None:
        return None
    if name in _BOOL_FIELDS:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"true", "1", "yes", "on"}
    if name in _INT_FIELDS:
        return int(value)
    if name in _FLOAT_FIELDS:
        return float(value)
    if name == "betas":
        return tuple(float(item) for item in value)
    return value


@dataclass(frozen=True)
class Swr03TrainingConfig:
    version: str = "swr03-training-v1"
    model_config_path: str = "configs/swr03_model.yaml"
    source_model_config_path: str = "configs/swr02_model.yaml"
    tokenizer_dir: str = "experiments/tokenizer"
    dataset_path: str = "benchmarks/swr03/training.jsonl"
    checkpoint_dir: str = "experiments/checkpoints/swr03-native"
    init_from: str = "experiments/checkpoints/swr02-native/final.pt"
    init_dataset_hash: str | None = "f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6"
    expected_init_checkpoint_sha256: str | None = None
    resume_from: str | None = None
    batch_size: int = 1
    grad_accum_steps: int = 2
    block_size: int = 128
    max_steps: int = 120
    stop_after_steps: int | None = None
    warmup_steps: int = 12
    lr: float = 1.0e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1.0e-8
    grad_clip: float | None = 1.0
    seed: int = 42
    log_steps: int = 20
    eval_steps: int = 40
    eval_sequences: int = 8
    save_steps: int = 40
    early_stopping_patience: int = 0
    min_delta: float = 0.0
    require_clean_repo: bool = True
    device: str = "cpu"
    expected_dataset_hash: str | None = None
    config_path: str | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.grad_accum_steps <= 0 or self.block_size < 2:
            raise ValueError("batch_size/grad_accum_steps must be positive and block_size must be at least 2")
        if self.max_steps < 1 or (self.stop_after_steps is not None and self.stop_after_steps < 1):
            raise ValueError("max_steps and stop_after_steps must be positive")
        if self.warmup_steps < 0 or self.lr <= 0:
            raise ValueError("invalid warmup or learning rate")
        if not 0.0 <= self.min_lr_ratio <= 1.0 or self.weight_decay < 0:
            raise ValueError("invalid schedule or weight decay")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive or null")
        if min(self.log_steps, self.eval_steps, self.save_steps) < 0:
            raise ValueError("log/eval/save intervals must be non-negative")
        if self.eval_sequences <= 0 or self.early_stopping_patience < 0:
            raise ValueError("invalid evaluation settings")
        if not self.init_from:
            raise ValueError("SW-R03 requires an explicit init_from checkpoint")
        if self.init_dataset_hash is None:
            raise ValueError("SW-R03 requires the initialization dataset hash")

    def to_dict(self) -> dict[str, Any]:
        values = {field.name: getattr(self, field.name) for field in fields(self)}
        values["betas"] = list(self.betas)
        return values

    def digest(self) -> str:
        values = self.to_dict()
        values.pop("config_path", None)
        payload = json.dumps(values, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def resume_digest(self) -> str:
        values = self.to_dict()
        for key in ("checkpoint_dir", "resume_from", "stop_after_steps", "config_path"):
            values.pop(key, None)
        payload = json.dumps(values, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Swr03TrainingConfig":
        import yaml

        path = Path(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        section = raw.get("swr03_training", raw.get("training", raw))
        if not isinstance(section, dict):
            raise ValueError("SW-R03 training config must be a mapping")
        known = {field.name for field in fields(cls)}
        values = {
            key: _coerce(key, value)
            for key, value in section.items()
            if key in known
        }
        values["config_path"] = str(path)
        return cls(**values)


def load_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"empty SW-R03 dataset: {path}")
    if any(not isinstance(row, dict) for row in records):
        raise ValueError("SW-R03 records must be JSON objects")
    ids = [str(row.get("id", "")) for row in records]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("SW-R03 dataset IDs must be present and unique")
    for row in records:
        if row.get("split") not in {"train", "validation"}:
            raise ValueError(f"invalid split for {row.get('id')}")
        if not all(isinstance(row.get(key), str) and row[key] for key in ("instruction", "response", "track")):
            raise ValueError(f"incomplete SW-R03 record: {row.get('id')}")
        for key in ("instruction", "response"):
            if any(marker in row[key] for marker in ("<|endoftext|>", "<|pad|>", "<|unk|>", "<|bos|>")):
                raise ValueError(f"special token embedded in {row.get('id')} {key}")
    train_prompts = {" ".join(row["instruction"].casefold().split()) for row in records if row["split"] == "train"}
    validation_prompts = {" ".join(row["instruction"].casefold().split()) for row in records if row["split"] == "validation"}
    if train_prompts & validation_prompts:
        raise ValueError("train/validation prompt overlap detected")
    return records


class Swr03Dataset:
    """One complete, response-masked example per causal block."""

    def __init__(self, records: list[dict[str, Any]], tokenizer: TokenizerV2, block_size: int, split: str) -> None:
        if split not in {"train", "validation"}:
            raise ValueError("split must be train or validation")
        self.block_size = block_size
        self.records = [row for row in records if row["split"] == split]
        self.n_examples = len(self.records)
        self.n_documents = self.n_examples
        self.n_blocks = self.n_examples
        self.track_counts: dict[str, int] = {}
        self._blocks: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.supervised_tokens = 0
        self.tokens_in_corpus = 0
        pad = tokenizer.special_ids["<|pad|>"]
        eos = tokenizer.special_ids["<|endoftext|>"]
        for row in self.records:
            self.track_counts[row["track"]] = self.track_counts.get(row["track"], 0) + 1
            example = SftExample(str(row["id"]), row["instruction"], row["response"])
            example_tokens, response_mask = _tokenize_example(example, tokenizer)
            if not any(response_mask):
                raise ValueError(f"example {example.example_id} has no supervised response")
            tokens = example_tokens + [eos]
            supervised = response_mask + [True]
            if len(tokens) > block_size:
                raise ValueError(
                    f"example {example.example_id} needs {len(tokens)} tokens, "
                    f"exceeding block_size {block_size}"
                )
            self.tokens_in_corpus += len(tokens)
            self.supervised_tokens += sum(supervised)
            xs = tokens + [pad] * (block_size - len(tokens))
            ys = [
                tokens[index + 1]
                if index + 1 < len(tokens) and supervised[index + 1]
                else IGNORE_INDEX
                for index in range(block_size)
            ]
            self._blocks.append((
                torch.tensor(xs, dtype=torch.long),
                torch.tensor(ys, dtype=torch.long),
            ))
        if self.n_examples and not self._blocks:
            raise ValueError(f"{split} split has no examples")

    def block(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= self.n_blocks:
            raise IndexError(index)
        return self._blocks[index]

    def batch(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        if not indices:
            raise ValueError("empty batch")
        rows = [self.block(index) for index in indices]
        return torch.stack([row[0] for row in rows]), torch.stack([row[1] for row in rows])

    def ordered_blocks(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        if n <= 0:
            raise ValueError("n must be positive")
        if not self.n_blocks:
            raise ValueError("cannot build a batch from an empty dataset")
        return self.batch(list(range(min(n, self.n_blocks))))

    def ordered_batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self.ordered_blocks(n) if self.n_blocks else None

    def shuffled_indices(self, rng) -> list[int]:
        indices = list(range(self.n_blocks))
        rng.shuffle(indices)
        return indices

    def num_tokens(self) -> int:
        return self.tokens_in_corpus


def _masked_loss(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor | None, int]:
    count = int((targets != IGNORE_INDEX).sum().item())
    if count == 0:
        return None, 0
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    return loss, count


def _evaluate(model, data: Swr03Dataset, n_blocks: int, device: str) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    blocks = 0
    with torch.no_grad():
        for index in range(min(n_blocks, data.n_blocks)):
            x, y = data.batch([index])
            logits = model(x.to(device))
            y = y.to(device)
            count = int((y != IGNORE_INDEX).sum().item())
            if count == 0:
                continue
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            total_loss += float(loss.item())
            total_targets += count
            blocks += 1
    model.train()
    if not total_targets:
        raise ValueError("validation has no supervised targets")
    mean = total_loss / total_targets
    try:
        perplexity = math.exp(mean)
    except OverflowError:
        perplexity = float("inf")
    return {"loss": mean, "perplexity": perplexity, "targets": total_targets, "blocks": blocks}


def _gradient_norm(model: torch.nn.Module) -> float:
    return math.sqrt(sum(float((p.grad ** 2).sum()) for p in model.parameters() if p.grad is not None))


def train_swr03(cfg: Swr03TrainingConfig, log: Callable[[str], None] = print) -> dict[str, Any]:
    commit = require_clean_repo() if cfg.require_clean_repo else git_commit()
    model_cfg = ModelConfig.from_yaml(cfg.model_config_path)
    source_cfg = ModelConfig.from_yaml(cfg.source_model_config_path)
    if cfg.block_size > model_cfg.block_size:
        raise ValueError("training block_size exceeds model block_size")
    tokenizer = TokenizerV2.load(cfg.tokenizer_dir)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError("tokenizer/model vocabulary mismatch")
    records = load_records(cfg.dataset_path)
    dataset_hash = hashlib.sha256(Path(cfg.dataset_path).read_bytes()).hexdigest()
    if cfg.expected_dataset_hash is not None and dataset_hash != cfg.expected_dataset_hash:
        raise ValueError("SW-R03 dataset hash mismatch")
    data_train = Swr03Dataset(records, tokenizer, cfg.block_size, "train")
    data_val = Swr03Dataset(records, tokenizer, cfg.block_size, "validation")
    if data_train.n_blocks == 0 or data_val.n_blocks == 0:
        raise ValueError("train and validation splits must both contain examples")

    torch.manual_seed(cfg.seed)
    model = build_model(model_cfg).to(cfg.device)
    init_hash = checkpoint_sha256(cfg.init_from)
    if cfg.expected_init_checkpoint_sha256 is not None and init_hash != cfg.expected_init_checkpoint_sha256:
        raise ValueError("initialization checkpoint SHA-256 mismatch")
    init_metadata = None
    if not cfg.resume_from:
        source_values = source_cfg.to_dict()
        target_values = model_cfg.to_dict()
        source_values.pop("model_name", None)
        target_values.pop("model_name", None)
        if source_values != target_values:
            raise ValueError("source/target architectures differ beyond model_name")
        init_metadata = load_checkpoint(
            cfg.init_from,
            model,
            None,
            cfg.device,
            expected_model_config_digest=source_cfg.digest(),
            expected_tokenizer_hash=tokenizer.digest(),
            expected_dataset_hash=cfg.init_dataset_hash,
            expected_checkpoint_sha256=init_hash,
            require_provenance=True,
        )
    optimizer, opt_report = build_optimizer(model, cfg.lr, cfg.weight_decay, cfg.betas, cfg.eps)
    stream = ShuffledBatchStream(data_train, cfg.batch_size, cfg.seed)
    start_step = 1
    best_eval = float("inf")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if cfg.resume_from:
        resume_hash = checkpoint_sha256(cfg.resume_from)
        checkpoint = load_checkpoint(
            cfg.resume_from,
            model,
            optimizer,
            cfg.device,
            expected_model_config_digest=model_cfg.digest(),
            expected_tokenizer_hash=tokenizer.digest(),
            expected_dataset_hash=dataset_hash,
            expected_checkpoint_sha256=resume_hash,
            require_provenance=True,
        )
        if checkpoint.get("resume_config_digest") != cfg.resume_digest():
            raise ValueError("resume configuration digest mismatch")
        if checkpoint.get("data_state") is None or checkpoint.get("rng_state") is None:
            raise ValueError("resume checkpoint lacks data/RNG state")
        stream.load_state_dict(checkpoint["data_state"])
        restore_rng_state(checkpoint["rng_state"])
        start_step = int(checkpoint["step"]) + 1
        saved_best = checkpoint.get("best_eval_loss")
        best_eval = float(saved_best) if saved_best is not None else float("inf")
        run_id = str(checkpoint.get("run_id", run_id))

    checkpoint_dir = Path(cfg.checkpoint_dir)
    if not cfg.resume_from and checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing SW-R03 artifacts in {checkpoint_dir}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = checkpoint_dir / "telemetry.jsonl"
    if cfg.resume_from and not telemetry_path.exists():
        raise FileNotFoundError(f"resume telemetry is missing: {telemetry_path}")
    telemetry_handle = telemetry_path.open("a" if cfg.resume_from else "w", encoding="utf-8")
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    best_path = checkpoint_dir / "best.pt" if (checkpoint_dir / "best.pt").exists() else None
    bad_evals = 0
    stopped_early = False
    last_step = start_step - 1
    last_train_loss = float("nan")
    last_grad_pre = None
    last_grad_post = None
    validation_history: list[dict[str, Any]] = []

    def telemetry(event: dict[str, Any]) -> None:
        telemetry_handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        telemetry_handle.flush()

    def persist(step: int, *, eval_loss: float | None = None, filename: str | None = None) -> Path:
        filename = filename or f"step-{step:08d}.pt"
        destination = checkpoint_dir / filename
        if destination.exists():
            if not cfg.resume_from:
                # A fresh run may replace its own earlier best checkpoint when
                # validation improves.  Other existing files are still refused;
                # resume writes alternate names to preserve prior artifacts.
                if filename != "best.pt":
                    raise FileExistsError(destination)
            else:
                destination = checkpoint_dir / f"{destination.stem}-resume-{step}{destination.suffix}"
        return save_checkpoint(
            checkpoint_dir,
            step=step,
            model=model,
            optimizer=optimizer,
            run_id=run_id,
            config_digest=cfg.digest(),
            tokenizer_hash=tokenizer.digest(),
            dataset_hash=dataset_hash,
            git_commit=commit,
            model_config_digest=model_cfg.digest(),
            resume_config_digest=cfg.resume_digest(),
            data_state=stream.state_dict(),
            rng_state=capture_rng_state(),
            best_eval_loss=best_eval if math.isfinite(best_eval) else None,
            eval_loss=eval_loss,
            filename=destination.name,
        )

    end_step = min(cfg.max_steps, cfg.stop_after_steps or cfg.max_steps)
    if end_step < start_step:
        telemetry_handle.close()
        raise ValueError(f"resume start step {start_step} is beyond requested end step {end_step}")
    try:
        for step in range(start_step, end_step + 1):
            optimizer.zero_grad(set_to_none=True)
            weighted_loss = 0.0
            target_count = 0
            for _ in range(cfg.grad_accum_steps):
                x, y = next(stream)
                logits = model(x.to(cfg.device))
                loss, count = _masked_loss(logits, y.to(cfg.device))
                if loss is None:
                    continue
                (loss / cfg.grad_accum_steps).backward()
                weighted_loss += float(loss.item()) * count
                target_count += count
            if target_count == 0:
                raise RuntimeError(f"no supervised targets at step {step}")
            last_train_loss = weighted_loss / target_count
            if cfg.grad_clip is not None:
                last_grad_pre = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
                last_grad_post = _gradient_norm(model)
            else:
                last_grad_pre = last_grad_post = _gradient_norm(model)
            lr = schedule_lr(step - 1, cfg.lr, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            last_step = step
            elapsed = time.perf_counter() - started
            telemetry({
                "kind": "step", "step": step, "train_loss": last_train_loss,
                "lr": lr, "grad_norm_pre_clip": last_grad_pre,
                "grad_norm_post_clip": last_grad_post, "elapsed_seconds": elapsed,
                "tokens_seen": step * cfg.batch_size * cfg.block_size * cfg.grad_accum_steps,
            })
            if cfg.log_steps and step % cfg.log_steps == 0:
                log(f"step {step}/{end_step} loss {last_train_loss:.4f} lr {lr:.2e} grad {last_grad_pre}")
            should_eval = cfg.eval_steps and (step % cfg.eval_steps == 0 or step == end_step)
            if should_eval:
                result = _evaluate(model, data_val, cfg.eval_sequences, cfg.device)
                validation_history.append({"step": step, **result})
                telemetry({"kind": "validation", "step": step, **result})
                log(f"step {step} validation loss {result['loss']:.4f}")
                if result["loss"] < best_eval - cfg.min_delta:
                    best_eval = result["loss"]
                    bad_evals = 0
                    best_path = persist(step, eval_loss=result["loss"], filename="best.pt")
                else:
                    bad_evals += 1
                if cfg.early_stopping_patience and bad_evals >= cfg.early_stopping_patience:
                    stopped_early = True
                    break
            if cfg.save_steps and step % cfg.save_steps == 0:
                persist(step)
    finally:
        telemetry_handle.close()

    final_eval = _evaluate(model, data_val, cfg.eval_sequences, cfg.device)
    final_path = persist(last_step, eval_loss=final_eval["loss"], filename="final.pt")
    elapsed = time.perf_counter() - started
    tokens_per_step = cfg.batch_size * cfg.block_size * cfg.grad_accum_steps
    run_tokens = (last_step - start_step + 1) * tokens_per_step
    final_hash = checkpoint_sha256(final_path)
    report = {
        "schema_version": "swr03-training-report-v1",
        "run_id": run_id,
        "model_name": model_cfg.model_name,
        "num_parameters": model.num_parameters(),
        "git_commit": commit,
        "require_clean_repo": cfg.require_clean_repo,
        "config_path": cfg.config_path,
        "config_digest": cfg.digest(),
        "resume_config_digest": cfg.resume_digest(),
        "config": cfg.to_dict(),
        "model_config_path": cfg.model_config_path,
        "model_config_digest": model_cfg.digest(),
        "source_model_config_path": cfg.source_model_config_path,
        "source_model_config_digest": source_cfg.digest(),
        "tokenizer_hash": tokenizer.digest(),
        "dataset_path": cfg.dataset_path,
        "dataset_hash": dataset_hash,
        "dataset_records": len(records),
        "train_examples": data_train.n_examples,
        "validation_examples": data_val.n_examples,
        "train_track_counts": data_train.track_counts,
        "validation_track_counts": data_val.track_counts,
        "train_blocks": data_train.n_blocks,
        "validation_blocks": data_val.n_blocks,
        "train_tokens_in_corpus": data_train.num_tokens(),
        "validation_tokens_in_corpus": data_val.num_tokens(),
        "supervised_tokens_train": data_train.supervised_tokens,
        "supervised_tokens_validation": data_val.supervised_tokens,
        "init_from": cfg.init_from,
        "init_checkpoint_sha256": init_hash,
        "init_checkpoint_provenance": {
            key: init_metadata.get(key)
            for key in ("run_id", "step", "model_config_digest", "tokenizer_hash", "dataset_hash", "git_commit")
        } if init_metadata else None,
        "resumed_from": cfg.resume_from,
        "start_step": start_step,
        "steps_done": last_step,
        "stopped_early": stopped_early,
        "max_steps": cfg.max_steps,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": last_step * tokens_per_step,
        "tokens_in_this_run": run_tokens,
        "final_train_loss": last_train_loss,
        "final_grad_norm_pre_clip": last_grad_pre,
        "final_grad_norm_post_clip": last_grad_post,
        "final_eval": final_eval,
        "final_eval_loss": final_eval["loss"],
        "final_perplexity": final_eval["perplexity"],
        "best_eval_loss": best_eval if math.isfinite(best_eval) else None,
        "best_checkpoint": str(best_path) if best_path else None,
        "best_checkpoint_sha256": checkpoint_sha256(best_path) if best_path else None,
        "final_checkpoint": str(final_path),
        "final_checkpoint_sha256": final_hash,
        "validation_history": validation_history,
        "optimizer": opt_report,
        "telemetry_path": str(telemetry_path),
        "telemetry_sha256": checkpoint_sha256(telemetry_path),
        "device": cfg.device,
        "elapsed_seconds": round(elapsed, 3),
        "throughput_tokens_per_sec": round(run_tokens / elapsed, 2) if elapsed > 0 and run_tokens else 0.0,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "native_tools_used": False,
        "production_ready": False,
        "native_capability_qualified": False,
        "limitations": [
            "Bounded synthetic adaptation is not evidence of general intelligence.",
            "Validation loss is not a native capability qualification.",
        ],
    }
    report_path = checkpoint_dir / "training_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


__all__ = ["Swr03TrainingConfig", "Swr03Dataset", "load_records", "train_swr03"]
