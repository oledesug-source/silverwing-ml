"""Strict native Silverwing adapter for SW-R04 evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from foundation.swr03.abstractions import NativeAdapter


class Swr04NativeAdapter:
    """Wrap the preserved native adapter without executing any external tool.

    NativeAdapter performs weights_only loading, strict state-dict loading, and
    provenance checks.  After construction, heavy model/optimizer/data state is
    dropped from the adapter's metadata dictionary; the loaded model remains in
    its generator.  This reduces steady-state RSS without changing weights.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_config_path: str | Path,
        tokenizer_dir: str | Path,
        *,
        device: str = "cpu",
        expected_dataset_hash: str | None = None,
        expected_checkpoint_sha256: str | None = None,
        require_provenance: bool = True,
        model_id: str | None = None,
    ) -> None:
        self._adapter = NativeAdapter(
            checkpoint_path,
            model_config_path,
            tokenizer_dir,
            device=device,
            expected_dataset_hash=expected_dataset_hash,
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            require_provenance=require_provenance,
            model_id=model_id,
            prompt_template=None,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            stop_on_eos=True,
        )
        checkpoint = self._adapter.checkpoint
        # Keep only primitive provenance metadata.  In particular, do not keep
        # optimizer_state or the duplicate model_state after strict loading.
        self._adapter.checkpoint = {
            key: value for key, value in checkpoint.items()
            if key not in {"model_state", "optimizer_state", "data_state", "rng_state"}
        }
        self.checkpoint_sha256 = self._adapter.checkpoint_sha256
        self.model_id = self._adapter.model_id
        self._metadata = self._adapter.metadata()
        self._metadata.update({
            "checkpoint_bytes": Path(checkpoint_path).stat().st_size,
            "native_tools_used": False,
            "production_ready": False,
        })

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 48,
        *,
        messages: list[dict[str, str]] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # messages/tools are accepted only to satisfy the shared runner API.
        # They are not interpreted or executed by this native adapter.
        del messages, tools
        return self._adapter.generate(prompt, max_new_tokens=max_new_tokens)


__all__ = ["Swr04NativeAdapter"]
