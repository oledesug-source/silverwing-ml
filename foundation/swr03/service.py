"""Inference service with model switching, health, errors, and streaming."""

from __future__ import annotations

import gc
from typing import Any, Iterator

from .abstractions import NativeAdapter
from .benchmark import NativeBenchmarkRunner
from .registry import ModelRegistry


class ServiceError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class InferenceService:
    def __init__(self, registry: ModelRegistry, environment: str = "development") -> None:
        if environment not in {"development", "production"}:
            raise ValueError("invalid service environment")
        self.registry = registry
        self.environment = environment
        self._adapter: NativeAdapter | None = None
        self._model_id: str | None = None

    @property
    def active_model_id(self) -> str | None:
        return self._model_id

    def available_models(self) -> dict[str, Any]:
        return self.registry.models(self.environment)

    def switch_model(self, model_id: str) -> dict[str, Any]:
        entry = self.registry.get(model_id, self.environment)
        if self._model_id == model_id and self._adapter is not None:
            return self._adapter.metadata()
        # Release the old compact model before loading a replacement.  Large
        # historical models must never be loaded implicitly by a switch.
        self.unload()
        try:
            self._adapter = NativeAdapter(
                entry["checkpoint_path"],
                entry["model_config_path"],
                entry["tokenizer_dir"],
                entry.get("device", "cpu"),
                expected_dataset_hash=entry.get("dataset_hash"),
                expected_checkpoint_sha256=entry["checkpoint_sha256"],
                require_provenance=True,
                model_id=model_id,
                prompt_template=entry.get("prompt_template"),
                temperature=float(entry.get("temperature", 0.0)),
                top_k=int(entry.get("top_k", 0)),
                top_p=float(entry.get("top_p", 1.0)),
                stop_on_eos=bool(entry.get("stop_on_eos", True)),
            )
            self._model_id = model_id
            return self._adapter.metadata()
        except Exception as exc:
            self._adapter = None
            self._model_id = None
            raise ServiceError("model_load_failed", f"{type(exc).__name__}: {exc}", 503) from exc

    def unload(self) -> None:
        self._adapter = None
        self._model_id = None
        gc.collect()

    def _ready(self) -> NativeAdapter:
        if self._adapter is None or self._model_id is None:
            raise ServiceError("no_model", f"No {self.environment} model is active; call /models/switch first", 503)
        return self._adapter

    def generate(self, prompt: str, max_new_tokens: int = 16, model_id: str | None = None) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ServiceError("invalid_prompt", "prompt must be a non-empty string")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 0 <= max_new_tokens <= 256:
            raise ServiceError("invalid_generation_budget", "max_new_tokens must be between 0 and 256")
        if model_id is not None and model_id != self._model_id:
            self.switch_model(model_id)
        adapter = self._ready()
        try:
            result = adapter.generate(prompt, max_new_tokens=max_new_tokens)
            result["model_id"] = self._model_id
            return result
        except ValueError as exc:
            raise ServiceError("context_or_generation_error", str(exc), 400) from exc
        except Exception as exc:
            raise ServiceError("generation_failed", f"{type(exc).__name__}: {exc}", 500) from exc

    def stream(self, prompt: str, max_new_tokens: int = 16, model_id: str | None = None) -> Iterator[dict[str, Any]]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ServiceError("invalid_prompt", "prompt must be a non-empty string")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 0 <= max_new_tokens <= 256:
            raise ServiceError("invalid_generation_budget", "max_new_tokens must be between 0 and 256")
        if model_id is not None and model_id != self._model_id:
            self.switch_model(model_id)
        adapter = self._ready()
        try:
            for event in adapter.stream(prompt, max_new_tokens=max_new_tokens):
                yield event
            yield {"done": True, "model_id": self._model_id, "checkpoint_sha256": adapter.checkpoint_sha256}
        except ValueError as exc:
            raise ServiceError("context_or_generation_error", str(exc), 400) from exc
        except Exception as exc:
            raise ServiceError("generation_failed", f"{type(exc).__name__}: {exc}", 500) from exc

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self._adapter is not None else "no_model",
            "loaded": self._adapter is not None,
            "active_model_id": self._model_id,
            "environment": self.environment,
            "available_models": sorted(self.available_models()),
            "production_ready": False,
            "native_tools_used": False,
        }

    def evaluate(self, benchmark_path: str, max_new_tokens: int = 12, limit: int | None = None) -> dict[str, Any]:
        adapter = self._ready()
        return NativeBenchmarkRunner(adapter).run(benchmark_path, max_new_tokens=max_new_tokens, limit=limit)


__all__ = ["InferenceService", "ServiceError"]
