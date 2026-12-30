"""Replaceable model/tokenizer adapters with raw-ID and streaming evidence."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Protocol

import torch

from foundation.inference import Generator
from foundation.inference.generator import _apply_repetition_penalty, _sample_token
from foundation.model import ModelConfig, build_model
from foundation.tokenizer import TokenizerV2
from foundation.training import checkpoint_sha256, load_checkpoint


class TokenizerAdapter(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Iterable[int]) -> str: ...
    def digest(self) -> str: ...


class ModelAdapter(Protocol):
    checkpoint_sha256: str
    model_id: str

    def generate(self, prompt: str, max_new_tokens: int = 16) -> dict[str, Any]: ...
    def stream(self, prompt: str, max_new_tokens: int = 16): ...
    def metadata(self) -> dict[str, Any]: ...


class NativeAdapter:
    """Load one checkpoint strictly and expose generation plus token streaming.

    No tool registry is imported or called. ``raw_output`` is decoded directly
    from generated IDs (including special tokens), while ``generated_text`` is
    the generator's visible text with special tokens removed. The optional
    prompt template is the same canonical SFT boundary used by training.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_config_path: str | Path,
        tokenizer_dir: str | Path,
        device: str = "cpu",
        *,
        expected_dataset_hash: str | None = None,
        expected_checkpoint_sha256: str | None = None,
        require_provenance: bool = True,
        model_id: str | None = None,
        prompt_template: str | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.model_config_path = Path(model_config_path)
        self.tokenizer_dir = Path(tokenizer_dir)
        self.device = device
        self.model_id = model_id or f"native:{self.checkpoint_path}"
        self.prompt_template = prompt_template
        self.model_cfg = ModelConfig.from_yaml(self.model_config_path)
        self.tokenizer = TokenizerV2.load(self.tokenizer_dir)
        if self.tokenizer.vocab_size != self.model_cfg.vocab_size:
            raise ValueError("tokenizer and model vocabulary sizes differ")
        self.model = build_model(self.model_cfg).to(device)
        self.checkpoint_sha256 = expected_checkpoint_sha256 or checkpoint_sha256(self.checkpoint_path)
        self.checkpoint = load_checkpoint(
            self.checkpoint_path,
            self.model,
            None,
            device,
            expected_model_config_digest=self.model_cfg.digest(),
            expected_tokenizer_hash=self.tokenizer.digest(),
            expected_dataset_hash=expected_dataset_hash,
            expected_checkpoint_sha256=self.checkpoint_sha256,
            require_provenance=require_provenance,
        )
        self.generator = Generator(
            self.model,
            self.tokenizer,
            device=device,
            max_new_tokens=16,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_on_eos=stop_on_eos,
            prompt_template=prompt_template,
        )
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.stop_on_eos = stop_on_eos

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "model_config_path": str(self.model_config_path),
            "model_config_digest": self.model_cfg.digest(),
            "tokenizer_dir": str(self.tokenizer_dir),
            "tokenizer_hash": self.tokenizer.digest(),
            "dataset_hash": self.checkpoint.get("dataset_hash"),
            "run_id": self.checkpoint.get("run_id"),
            "step": self.checkpoint.get("step"),
            "git_commit": self.checkpoint.get("git_commit"),
            "num_parameters": self.model.num_parameters(),
            "device": self.device,
            "prompt_template": self.prompt_template,
            "native_tools_used": False,
            "production_ready": False,
        }

    def _rendered_prompt_ids(self, prompt: str) -> tuple[str, list[int]]:
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        rendered = self.generator._render_prompt(prompt)
        ids = self.tokenizer.encode(rendered)
        if not ids:
            ids = [self.tokenizer.special_ids["<|endoftext|>"]]
        return rendered, ids

    def generate(self, prompt: str, max_new_tokens: int = 16) -> dict[str, Any]:
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        rendered, prompt_ids = self._rendered_prompt_ids(prompt)
        started = time.perf_counter()
        result = self.generator.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        ids = list(result.token_ids)
        raw_text = self.tokenizer.decode(ids)
        return {
            "raw_output": raw_text,
            "raw_text": raw_text,
            "generated_text": result.text,
            "text": result.text,
            "token_ids": ids,
            "generated_token_ids": ids,
            "input_prompt": prompt,
            "prompt_text": rendered,
            "prompt_token_ids": prompt_ids,
            "elapsed_seconds": time.perf_counter() - started,
            "decoding": {
                "temperature": self.temperature,
                "top_k": self.top_k,
                "top_p": self.top_p,
                "max_new_tokens": max_new_tokens,
                "stop_on_eos": self.stop_on_eos,
            },
            "checkpoint_sha256": self.checkpoint_sha256,
            "model_id": self.model_id,
        }

    def stream(self, prompt: str, max_new_tokens: int = 16):
        """Yield raw token events without hiding special-token IDs."""
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        rendered, prompt_ids = self._rendered_prompt_ids(prompt)
        self.generator._check_context(prompt_ids, max_new_tokens)
        started = time.perf_counter()
        tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.generator._device)
        with torch.no_grad():
            logits, cache = self.model(tensor, use_cache=True)
        next_logits = logits[0, -1, :]
        generated: list[int] = []
        for _ in range(max_new_tokens):
            gen_tensor = (
                torch.tensor(generated, dtype=torch.long, device=self.generator._device)
                if generated
                else torch.zeros(0, dtype=torch.long, device=self.generator._device)
            )
            penalized = _apply_repetition_penalty(next_logits, gen_tensor, self.generator._repetition_penalty)
            token_id = _sample_token(penalized, self.temperature, self.top_k, self.top_p)
            if token_id == self.tokenizer.special_ids["<|endoftext|>"] and self.stop_on_eos:
                break
            generated.append(token_id)
            yield {
                "token_id": token_id,
                "token_ids": list(generated),
                "raw_text": self.tokenizer.decode(generated),
                "raw_output": self.tokenizer.decode(generated),
                "elapsed_seconds": time.perf_counter() - started,
                "input_prompt": prompt,
                "prompt_text": rendered,
                "prompt_token_ids": prompt_ids,
                "checkpoint_sha256": self.checkpoint_sha256,
                "model_id": self.model_id,
            }
            with torch.no_grad():
                step_logits, cache = self.model(
                    torch.tensor([[token_id]], dtype=torch.long, device=self.generator._device),
                    use_cache=True,
                    past_key_values=cache,
                )
            next_logits = step_logits[0, -1, :]


__all__ = ["NativeAdapter", "ModelAdapter", "TokenizerAdapter"]
