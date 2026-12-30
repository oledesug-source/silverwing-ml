"""Local inference adapters for the SW-R06 pretrained foundation.

Two execution paths are retained deliberately:
* GGUFAdapter calls llama.cpp directly and is the acquisition/runtime baseline.
* HFAdapter uses Transformers' native GGUF loader (including its Q/K head
  permutation) for identical deterministic evaluation of a base or LoRA model.

No adapter supplies reference answers, constructs tool calls, or performs
remote inference.
"""
from __future__ import annotations

import json
import re
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import gguf
import jinja2
from llama_cpp import Llama

from .lora import file_sha256, load_adapter

SPECIAL_TOKEN = re.compile(r"<\|[^|]*\|>")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def memory_usage() -> dict[str, int]:
    rss = 0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    return {"rss_bytes": rss, "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def _json_value(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    reader = gguf.GGUFReader(str(path))
    fields: dict[str, Any] = {}
    for name, field in reader.fields.items():
        # GGUF stores strings as uint8 arrays.  Array fields use their final
        # type as the element type; scalar fields use their only type.
        element_type = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else field.types[0]
        if name in {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"}:
            # The full tokenizer arrays are large and are not needed by either
            # runtime.  Retain their exact cardinality without duplicating it
            # into every evaluation artifact.
            fields[name] = {"array_length": len(field.data)}
            continue
        values = []
        for index in field.data:
            part = field.parts[index]
            if hasattr(part, "size") and part.size == 1:
                part = part.reshape(-1)[0]
            if element_type == gguf.GGUFValueType.STRING:
                values.append(bytes(part).decode("utf-8", errors="replace"))
            else:
                values.append(_json_value(part))
        fields[name] = values[0] if len(values) == 1 else values
    return fields


def render_template(template: str, messages: list[dict[str, Any]], **kwargs: Any) -> str:
    """Render the model's own Jinja chat template, not a hand-written prompt."""
    environment = jinja2.Environment(autoescape=False, keep_trailing_newline=True)
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    return environment.from_string(template).render(
        messages=messages, add_generation_prompt=True, **kwargs
    )


def visible_text(text: str) -> str:
    return SPECIAL_TOKEN.sub("", str(text or "")).strip()


def _canonical_generation(ids: list[int], stop_ids: set[int]) -> tuple[list[int], bool]:
    """Match llama.cpp's high-level stop-marker and completion-count semantics."""
    cut = next((index for index, token_id in enumerate(ids) if token_id in stop_ids), len(ids))
    return ids[:cut], cut < len(ids)


def _decoding(temperature: float, top_k: int, top_p: float, repeat_penalty: float, seed: int) -> dict[str, Any]:
    return {
        "temperature": float(temperature), "top_k": int(top_k), "top_p": float(top_p),
        "min_p": 0.0, "typical_p": 1.0, "repeat_penalty": float(repeat_penalty),
        "frequency_penalty": 0.0, "presence_penalty": 0.0, "seed": int(seed),
        "num_beams": 1, "do_sample": bool(temperature > 0),
    }


class GGUFAdapter:
    """Direct llama.cpp execution of a verified local GGUF file."""

    def __init__(self, model_path: str | Path, *, n_ctx: int = 2048, n_threads: int = 2) -> None:
        self.model_path = Path(model_path)
        self.sha256 = file_sha256(self.model_path)
        self.fields = read_gguf_metadata(self.model_path)
        self.chat_template = str(self.fields.get("tokenizer.chat_template", ""))
        if not self.chat_template:
            raise ValueError("GGUF has no chat template")
        self.model = Llama(
            model_path=str(self.model_path), n_ctx=int(n_ctx), n_threads=int(n_threads),
            n_batch=512, verbose=False, use_mmap=True, use_mlock=False,
        )
        self.n_ctx = int(n_ctx)
        self.n_threads = int(n_threads)
        self.loaded_at = now()

    def encode(self, text: str) -> list[int]:
        return self.model.tokenize(str(text).encode("utf-8"), add_bos=False, special=True)

    def decode(self, ids: Iterable[int], *, special: bool = False) -> str:
        return self.model.detokenize(list(ids), special=special).decode("utf-8", errors="replace")

    def render_prompt(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return render_template(self.chat_template, messages, **kwargs)

    def generate(
        self,
        messages: list[dict[str, Any]] | str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repeat_penalty: float = 1.0,
        seed: int = 20261230,
        stream: bool = False,
        template_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if isinstance(messages, str):
            rendered = messages
        else:
            rendered = self.render_prompt(messages, **(template_kwargs or {}))
        prompt_ids = self.encode(rendered)
        if len(prompt_ids) + int(max_new_tokens) > self.n_ctx:
            raise ValueError(f"context failure: {len(prompt_ids)} prompt tokens plus {max_new_tokens} generation tokens exceeds {self.n_ctx}")
        started = time.perf_counter()
        response = self.model.create_completion(
            prompt_ids, max_tokens=int(max_new_tokens), temperature=float(temperature),
            top_k=int(top_k), top_p=float(top_p), min_p=0.0, typical_p=1.0,
            repeat_penalty=float(repeat_penalty), frequency_penalty=0.0,
            presence_penalty=0.0, seed=int(seed), stop=["<|im_end|>"], stream=stream,
        )
        elapsed = time.perf_counter() - started
        if stream:
            chunks = list(response)
            text = "".join(str(chunk["choices"][0].get("text", "")) for chunk in chunks)
            finish = chunks[-1]["choices"][0].get("finish_reason") if chunks else None
            usage = chunks[-1].get("usage", {}) if chunks else {}
            chunk_texts = [chunk["choices"][0].get("text", "") for chunk in chunks]
        else:
            text = str(response["choices"][0].get("text", ""))
            finish = response["choices"][0].get("finish_reason")
            usage = response.get("usage", {})
            chunk_texts = None
        raw = text
        return {
            "runtime": "llama-cpp-python", "model_path": str(self.model_path),
            "model_sha256": self.sha256, "prompt_text": rendered,
            "prompt_token_ids": prompt_ids, "prompt_token_count": len(prompt_ids),
            "raw_output": raw, "generated_text": visible_text(raw),
            # llama.cpp's high-level response exposes token count, not IDs.
            # Keep the count truthful and do not reconstruct IDs as if exact.
            "generated_token_count": int(usage.get("completion_tokens", 0) or 0),
            "generated_token_ids": None, "generated_token_texts": chunk_texts,
            "finish_reason": finish, "decoding": _decoding(temperature, top_k, top_p, repeat_penalty, seed),
            "timing": {"generation_seconds": elapsed}, "memory": memory_usage(),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "artifact": str(self.model_path), "sha256": self.sha256,
            "loaded": True, "loaded_at": self.loaded_at, "runtime": "llama-cpp-python",
            "n_ctx": self.n_ctx, "n_threads": self.n_threads,
            "gguf_fields": self.fields, "chat_template": self.chat_template,
        }

    def close(self) -> None:
        self.model.close()


class HFAdapter:
    """Transformers execution of the same GGUF or a hashed LoRA adapter."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        adapter_path: str | Path | None = None,
        n_ctx: int = 2048,
        n_threads: int = 2,
    ) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        self.model_path = Path(model_path)
        self.sha256 = file_sha256(self.model_path)
        self.fields = read_gguf_metadata(self.model_path)
        self.chat_template = str(self.fields.get("tokenizer.chat_template", ""))
        torch.set_num_threads(int(n_threads))
        config = LlamaConfig(
            vocab_size=int(self.fields["llama.vocab_size"]),
            hidden_size=int(self.fields["llama.embedding_length"]),
            intermediate_size=int(self.fields["llama.feed_forward_length"]),
            num_hidden_layers=int(self.fields["llama.block_count"]),
            num_attention_heads=int(self.fields["llama.attention.head_count"]),
            num_key_value_heads=int(self.fields["llama.attention.head_count_kv"]),
            rms_norm_eps=float(self.fields["llama.attention.layer_norm_rms_epsilon"]),
            rope_theta=float(self.fields["llama.rope.freq_base"]),
            max_position_embeddings=int(self.fields["llama.context_length"]),
            tie_word_embeddings=True, bos_token_id=int(self.fields["tokenizer.ggml.bos_token_id"]),
            eos_token_id=int(self.fields["tokenizer.ggml.eos_token_id"]),
            pad_token_id=int(self.fields["tokenizer.ggml.padding_token_id"]),
            rope_interleaved=False, use_cache=True,
        )
        # The local filename is deliberately not a Hub identifier.  The native
        # loader reads only this local GGUF and applies architecture-specific
        # tensor transforms (notably the Q/K RoPE head permutation).
        self.model = LlamaForCausalLM.from_pretrained(
            "swr06-local-gguf", gguf_file=str(self.model_path), config=config,
            local_files_only=True, low_cpu_mem_usage=False,
        )
        self.model.eval()
        self.adapter_path = Path(adapter_path) if adapter_path is not None else None
        self.adapter_config = None
        if self.adapter_path is not None:
            self.adapter_config = load_adapter(self.model, self.adapter_path, expected_base_sha256=self.sha256)
            self.model.eval()
        self.n_ctx = int(n_ctx)
        self.n_threads = int(n_threads)
        self.loaded_at = now()
        self._tokenizer = Llama(
            model_path=str(self.model_path), n_ctx=int(n_ctx), n_threads=int(n_threads),
            n_batch=512, verbose=False, use_mmap=True, use_mlock=False,
        )

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.tokenize(str(text).encode("utf-8"), add_bos=False, special=True)

    def decode(self, ids: Iterable[int], *, special: bool = False) -> str:
        return self._tokenizer.detokenize(list(ids), special=special).decode("utf-8", errors="replace")

    def render_prompt(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return render_template(self.chat_template, messages, **kwargs)

    def generate(
        self,
        messages: list[dict[str, Any]] | str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repeat_penalty: float = 1.0,
        seed: int = 20261230,
        stream: bool = False,
        template_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import torch

        if stream:
            raise NotImplementedError("HFAdapter streaming is covered by the direct GGUF protocol probe")
        if isinstance(messages, str):
            rendered = messages
        else:
            rendered = self.render_prompt(messages, **(template_kwargs or {}))
        prompt_ids = self.encode(rendered)
        if len(prompt_ids) + int(max_new_tokens) > self.n_ctx:
            raise ValueError(f"context failure: {len(prompt_ids)} prompt tokens plus {max_new_tokens} generation tokens exceeds {self.n_ctx}")
        import torch as _torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        _torch.manual_seed(int(seed))
        started = time.perf_counter()
        eos = int(self.fields["tokenizer.ggml.eos_token_id"])
        chat_stop_ids = self.encode("<|im_end|>")
        if len(chat_stop_ids) != 1:
            raise ValueError(f"expected one chat stop token, got {chat_stop_ids}")
        chat_stop_id = chat_stop_ids[0]

        class ChatStop(StoppingCriteria):
            def __call__(self, input_ids: _torch.Tensor, scores: _torch.Tensor, **kwargs: Any) -> bool:
                return bool((input_ids[:, -1] == chat_stop_id).any())

        generate_kwargs = {
            "input_ids": _torch.tensor([prompt_ids], dtype=_torch.long),
            "attention_mask": _torch.ones((1, len(prompt_ids)), dtype=_torch.long),
            "max_new_tokens": int(max_new_tokens), "do_sample": bool(temperature > 0),
            "num_beams": 1, "repetition_penalty": float(repeat_penalty),
            "eos_token_id": eos,
            "pad_token_id": int(self.fields["tokenizer.ggml.padding_token_id"]), "use_cache": True,
            "stopping_criteria": StoppingCriteriaList([ChatStop()]),
        }
        if temperature > 0:
            generate_kwargs.update({"top_k": int(top_k), "top_p": float(top_p)})
        with _torch.inference_mode():
            output = self.model.generate(**generate_kwargs)
        elapsed = time.perf_counter() - started
        generated_ids = output[0][len(prompt_ids):].detach().cpu().tolist()
        canonical_ids, stopped = _canonical_generation(generated_ids, {eos, chat_stop_id})
        raw = self.decode(canonical_ids, special=False)
        finish = "stop" if stopped else "length"
        return {
            "runtime": "transformers-native-gguf", "model_path": str(self.model_path),
            "model_sha256": self.sha256, "adapter_path": str(self.adapter_path) if self.adapter_path else None,
            "adapter_sha256": file_sha256(self.adapter_path) if self.adapter_path else None,
            "prompt_text": rendered, "prompt_token_ids": prompt_ids, "prompt_token_count": len(prompt_ids),
            "raw_output": raw, "generated_text": visible_text(raw),
            "generated_token_count": len(canonical_ids), "generated_token_ids": canonical_ids,
            "generated_token_texts": None, "finish_reason": finish,
            "decoding": _decoding(temperature, top_k, top_p, repeat_penalty, seed),
            "timing": {"generation_seconds": elapsed}, "memory": memory_usage(),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "artifact": str(self.model_path), "sha256": self.sha256,
            "adapter_path": str(self.adapter_path) if self.adapter_path else None,
            "adapter_sha256": file_sha256(self.adapter_path) if self.adapter_path else None,
            "adapter_config": self.adapter_config, "loaded": True, "loaded_at": self.loaded_at,
            "runtime": "transformers-native-gguf", "n_ctx": self.n_ctx, "n_threads": self.n_threads,
            "gguf_fields": self.fields, "chat_template": self.chat_template,
        }

    def close(self) -> None:
        self._tokenizer.close()


__all__ = [
    "GGUFAdapter", "HFAdapter", "file_sha256", "memory_usage", "now",
    "read_gguf_metadata", "render_template", "visible_text",
]
