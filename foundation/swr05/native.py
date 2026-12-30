"""Strict native Silverwing adapter for SW-R05 evaluation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from foundation.swr03.abstractions import NativeAdapter

DEFAULT_PROMPT_TEMPLATE = "Question: {prompt}\nAnswer: "


class Swr05NativeAdapter:
    """Load exactly one native checkpoint and expose raw generation evidence.

    No tool registry or executor is imported here.  The optional messages and
    tools arguments exist only for a shared runner API and are never executed.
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
        prompt_template: str | None = DEFAULT_PROMPT_TEMPLATE,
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
            prompt_template=prompt_template,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            stop_on_eos=True,
        )
        checkpoint = self._adapter.checkpoint
        self._adapter.checkpoint = {
            key: value for key, value in checkpoint.items()
            if key not in {"model_state", "optimizer_state", "data_state", "rng_state"}
        }
        self.checkpoint_sha256 = self._adapter.checkpoint_sha256
        self.model_id = self._adapter.model_id
        self.tokenizer = self._adapter.tokenizer
        self.model_config = self._adapter.model_cfg
        self._metadata = self._adapter.metadata()
        self._metadata.update({
            "checkpoint_bytes": Path(checkpoint_path).stat().st_size,
            "native_tools_used": False,
            "production_ready": False,
            "capability_qualified": False,
        })

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def render_prompt(self, prompt: str) -> str:
        return self._adapter.generator._render_prompt(prompt)

    def encode(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(self.render_prompt(prompt))

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        *,
        messages: list[dict[str, str]] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        del messages, tools
        return self._adapter.generate(prompt, max_new_tokens=max_new_tokens)


__all__ = ["Swr05NativeAdapter", "DEFAULT_PROMPT_TEMPLATE"]
