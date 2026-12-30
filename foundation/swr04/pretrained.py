"""External pretrained adapters used by the SW-R04 evaluation CLI.

No pretrained model is loaded at import time.  Remote-code execution is refused
unless an explicit reviewed-code manifest is supplied; this is an audit gate,
not a substitute for a human review of the model's Python files.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any


class PretrainedAdapter:
    def __init__(
        self,
        model: str,
        *,
        backend: str = "transformers",
        device: str = "cpu",
        revision: str | None = None,
        checkpoint_sha256: str | None = None,
        quantization: str | None = None,
        local_files_only: bool = True,
        trust_remote_code: bool = False,
        review_manifest: str | Path | None = None,
        endpoint: str | None = None,
        local_snapshot: str | Path | None = None,
        artifact_verification: dict[str, Any] | None = None,
        model_id: str | None = None,
        candidate_key: str | None = None,
        tool_format: str = "auto",
        model_type: str | None = None,
    ) -> None:
        if backend not in {"transformers", "http"}:
            raise ValueError("backend must be transformers or http")
        if backend == "http" and not endpoint:
            raise ValueError("http backend requires --endpoint")
        if backend == "transformers" and quantization not in {None, "none", "4bit"}:
            raise ValueError("Transformers backend supports quantization none or 4bit; use an HTTP llama.cpp server for GGUF")
        self.model_name = model
        self.backend = backend
        self.device = device
        self.revision = revision
        self.checkpoint_sha256 = checkpoint_sha256
        self.quantization = quantization or "none"
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code
        self.review_manifest = str(review_manifest) if review_manifest else None
        self.endpoint = endpoint.rstrip("/") if endpoint else None
        self.local_snapshot = str(local_snapshot) if local_snapshot else None
        self.artifact_verification = artifact_verification
        if artifact_verification is None or artifact_verification.get("provenance_verified") is not True:
            raise ValueError("pretrained evaluation requires verified artifact provenance")
        if self.revision and artifact_verification.get("revision") != self.revision:
            raise ValueError("artifact verification revision does not match the requested revision")
        if self.local_snapshot and artifact_verification.get("snapshot_dir") and Path(self.local_snapshot).resolve() != Path(artifact_verification["snapshot_dir"]).resolve():
            raise ValueError("artifact verification snapshot does not match the requested local snapshot")
        if backend == "transformers" and self.local_snapshot is None:
            raise ValueError("Transformers evaluation requires a verified local snapshot")
        if backend == "http" and artifact_verification.get("endpoint_attestation_verified") is not True:
            raise ValueError("HTTP evaluation requires endpoint artifact attestation")
        self.model_id = model_id or model
        self.candidate_key = candidate_key or model_id
        self.tool_format = tool_format
        self.requested_model_type = model_type
        self._review = self._load_review(review_manifest) if trust_remote_code else None
        if backend == "http":
            self.tokenizer = None
            self.model = None
            self.model_type = model_type or "unknown"
        else:
            self._load_transformers()
        self._metadata = {
            "model_id": self.model_id,
            "candidate_key": self.candidate_key,
            "model": model,
            "backend": backend,
            "revision": revision,
            "checkpoint_sha256": checkpoint_sha256,
            "quantization": self.quantization,
            "device": device,
            "local_files_only": local_files_only,
            "local_snapshot": self.local_snapshot,
            "artifact_verification": self.artifact_verification,
            "provenance_verified": True,
            "trust_remote_code": trust_remote_code,
            "custom_code_review_manifest": self.review_manifest,
            "custom_code_review": self._review,
            "endpoint": self.endpoint,
            "tool_format": tool_format,
            "model_type": self.model_type,
            "requested_model_type": self.requested_model_type,
            "production_ready": False,
        }

    def _load_review(self, path: str | Path | None) -> dict[str, Any]:
        if path is None:
            raise ValueError("trust_remote_code requires --reviewed-custom-code-manifest")
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        required = {"reviewed", "custom_code_reviewed", "files_sha256", "reviewed_by"}
        missing = {key for key in required if key not in manifest}
        if missing or manifest.get("reviewed") is not True or manifest.get("custom_code_reviewed") is not True:
            raise ValueError(f"custom-code review manifest is incomplete: {sorted(missing)}")
        if not isinstance(manifest["files_sha256"], dict) or not manifest["files_sha256"]:
            raise ValueError("review manifest must list custom-code file hashes")
        return manifest

    def _load_transformers(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Transformers backend requires torch and transformers; install them on the external qualification host") from exc
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")
        if self.trust_remote_code and not self._review:
            raise ValueError("remote code was not reviewed")
        source = self.local_snapshot or self.model_name
        kwargs: dict[str, Any] = {
            "local_files_only": True if self.local_snapshot else self.local_files_only,
            "trust_remote_code": self.trust_remote_code,
        }
        if not self.local_snapshot:
            kwargs["revision"] = self.revision
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        load_kwargs = dict(kwargs)
        load_kwargs["torch_dtype"] = "auto"
        if self.quantization == "4bit":
            try:
                import bitsandbytes  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("4bit loading requires bitsandbytes and a supported GPU") from exc
            if self.device != "cuda":
                raise RuntimeError("4bit bitsandbytes loading requires --device cuda")
            load_kwargs["load_in_4bit"] = True
            load_kwargs["device_map"] = "cuda"
        self.model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)
        if self.quantization != "4bit":
            self.model.to(self.device)
        self.model.eval()
        self.model_type = str(getattr(self.model.config, "model_type", self.requested_model_type or "unknown"))
        if self.requested_model_type and self.model_type != self.requested_model_type:
            raise ValueError(f"loaded model_type {self.model_type!r} does not match requested {self.requested_model_type!r}")
        self._metadata.update({"model_type": self.model_type, "requested_model_type": self.requested_model_type})

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def _chat_kwargs(self, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"add_generation_prompt": True}
        if self.model_type in {"qwen3", "smollm3"}:
            kwargs["enable_thinking"] = False
        if self.model_type == "olala":
            kwargs["reasoning_effort"] = "disabled"
        if not tools:
            return kwargs
        if (self.tool_format == "xml" and self.model_type != "olala") or (self.tool_format == "auto" and self.model_type == "smollm3"):
            kwargs["xml_tools"] = tools
        else:
            # Olala consumes tools declarations and emits its XML channel form.
            kwargs["tools"] = tools
        return kwargs

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 48,
        *,
        messages: list[dict[str, str]] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.backend == "http":
            return self._generate_http(prompt, max_new_tokens, messages, tools)
        if messages is None:
            messages = [{"role": "user", "content": prompt}]
        chat_kwargs = self._chat_kwargs(tools)
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, **chat_kwargs)
        inputs = self.tokenizer(rendered, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        prompt_ids = inputs["input_ids"][0].detach().cpu().tolist()
        started = time.perf_counter()
        with __import__("torch").no_grad():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                use_cache=True, pad_token_id=self.tokenizer.eos_token_id,
            )
        new_ids = output[0, inputs["input_ids"].shape[1]:].detach().cpu().tolist()
        return {
            "raw_output": self.tokenizer.decode(new_ids, skip_special_tokens=False),
            "generated_text": self.tokenizer.decode(new_ids, skip_special_tokens=True),
            "text": self.tokenizer.decode(new_ids, skip_special_tokens=True),
            "token_ids": new_ids,
            "generated_token_ids": new_ids,
            "prompt_text": rendered,
            "prompt_token_ids": prompt_ids,
            "elapsed_seconds": time.perf_counter() - started,
            "decoding": {"max_new_tokens": max_new_tokens, "temperature": 0.0, "do_sample": False},
            "model_id": self.model_id,
            "checkpoint_sha256": self.checkpoint_sha256,
        }

    def _generate_http(
        self,
        prompt: str,
        max_new_tokens: int,
        messages: list[dict[str, str]] | None,
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        if messages is None:
            messages = [{"role": "user", "content": prompt}]
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        if self.model_type in {"qwen3", "smollm3"} or self.tool_format == "auto":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self.model_type == "olala":
            payload["chat_template_kwargs"] = {"reasoning_effort": "disabled"}
        if tools:
            if self.artifact_verification.get("tool_format_verified") is not True:
                raise ValueError("HTTP tool calls require endpoint tool-format attestation")
            if self.tool_format == "xml" and self.model_type == "smollm3":
                payload.setdefault("chat_template_kwargs", {})["xml_tools"] = tools
            elif self.tool_format == "xml" and self.model_type == "olala":
                payload["tools"] = tools
            elif self.tool_format == "xml":
                raise ValueError("HTTP XML tool format is not supported for this model type")
            else:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
        request = urllib.request.Request(
            self.endpoint + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=300) as response:
            raw_response = response.read().decode("utf-8")
        decoded = json.loads(raw_response)
        returned_model = decoded.get("model")
        if returned_model is not None and returned_model != self.model_name:
            raise ValueError(f"HTTP server returned model {returned_model!r}, expected {self.model_name!r}")
        choice = decoded["choices"][0]["message"]
        content = choice.get("content") or ""
        calls = choice.get("tool_calls") or []
        # Keep structured calls visible to the common parser as well as in the
        # original HTTP response.  Token IDs are unavailable through this API.
        call_text = "\n".join(json.dumps(call, ensure_ascii=False) for call in calls)
        raw_output = "\n".join(part for part in (content, call_text) if part)
        return {
            "raw_output": raw_output,
            "generated_text": content,
            "text": content,
            "token_ids": None,
            "generated_token_ids": None,
            "prompt_text": json.dumps(messages, ensure_ascii=False),
            "prompt_token_ids": None,
            "raw_response": decoded,
            "usage": decoded.get("usage"),
            "elapsed_seconds": time.perf_counter() - started,
            "decoding": {"max_new_tokens": max_new_tokens, "temperature": 0.0, "api": "openai-compatible"},
            "model_id": self.model_id,
            "checkpoint_sha256": self.checkpoint_sha256,
        }


__all__ = ["PretrainedAdapter"]
