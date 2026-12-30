"""Versioned model registry with separate development and production namespaces."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any


_ENVIRONMENTS = ("development", "production")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    """A small persistent registry; promotion never changes checkpoint bytes.

    Model IDs are unique within an environment, not globally.  This permits an
    explicit development-to-production promotion while keeping the two views
    independent.  Registration only records metadata; it does not qualify a
    model for production use.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        if self.data.get("schema_version") != "swr03-model-registry-v1":
            raise ValueError("unsupported model registry schema")
        for environment in _ENVIRONMENTS:
            if not isinstance(self.data.get(environment), dict):
                raise ValueError(f"registry must contain a {environment} object")
            self._models(self.data[environment])

    @staticmethod
    def _models(section: dict[str, Any]) -> dict[str, Any]:
        models = section.get("models", {})
        if not isinstance(models, dict):
            raise ValueError("registry models must be an object")
        return models

    @staticmethod
    def _environment(environment: str) -> str:
        if environment not in _ENVIRONMENTS:
            raise ValueError("environment must be development or production")
        return environment

    def models(self, environment: str = "development") -> dict[str, Any]:
        self._environment(environment)
        return copy.deepcopy(self._models(self.data[environment]))

    def get(self, model_id: str, environment: str = "development") -> dict[str, Any]:
        self._environment(environment)
        models = self._models(self.data[environment])
        if model_id not in models:
            raise KeyError(f"unknown {environment} model: {model_id}")
        return copy.deepcopy(models[model_id])

    def register(self, model_id: str, entry: dict[str, Any], environment: str = "development") -> None:
        self._environment(environment)
        if not isinstance(model_id, str) or not model_id or not isinstance(entry, dict):
            raise ValueError("model ID and entry are required")
        target_models = self._models(self.data[environment])
        if model_id in target_models:
            raise ValueError(f"model ID already registered in {environment}: {model_id}")
        required = {"checkpoint_path", "model_config_path", "tokenizer_dir", "checkpoint_sha256"}
        missing = required - set(entry)
        if missing:
            raise ValueError(f"registry entry missing: {sorted(missing)}")
        for key in required:
            if not isinstance(entry[key], str) or not entry[key]:
                raise ValueError(f"registry field {key} must be a non-empty string")
        checkpoint = Path(entry["checkpoint_path"])
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not Path(entry["model_config_path"]).is_file():
            raise FileNotFoundError(entry["model_config_path"])
        if not Path(entry["tokenizer_dir"]).is_dir():
            raise FileNotFoundError(entry["tokenizer_dir"])
        if _sha256(checkpoint) != entry["checkpoint_sha256"]:
            raise ValueError("registered checkpoint SHA-256 does not match")
        entry = copy.deepcopy(entry)
        entry["environment"] = environment
        entry.setdefault("production_ready", False)
        if entry["production_ready"] is not False:
            raise ValueError("registry registration cannot declare production readiness")
        target_models[model_id] = entry
        self.save()

    def promote(self, model_id: str, source: str = "development", target: str = "production") -> dict[str, Any]:
        self._environment(source)
        self._environment(target)
        if source == target:
            raise ValueError("source and target environments must differ")
        entry = self.get(model_id, source)
        entry["promoted_from"] = {"environment": source, "model_id": model_id}
        entry["environment"] = target
        entry["production_ready"] = False
        self.register(model_id, entry, target)
        return self.get(model_id, target)

    def save(self) -> None:
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)


__all__ = ["ModelRegistry"]
