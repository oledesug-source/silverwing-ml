#!/usr/bin/env python3
"""Generate dedicated SW-R03 masking and generator regression evidence."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path

from foundation.reasoning.dataset import (
    PROBLEM_HEADER,
    REASONING_HEADER,
    ReasoningExample,
    _tokenize_example as reasoning_tokenize,
)
from foundation.sft.dataset import SftExample, _tokenize_example as sft_tokenize
from foundation.swr03 import NativeAdapter
from foundation.tokenizer import TokenizerV2


def _masked_ids(tokens: list[int], mask: list[bool]) -> list[int]:
    return [token for token, supervised in zip(tokens, mask) if supervised]


def _sft_probe(tokenizer: TokenizerV2) -> list[dict]:
    examples = [
        SftExample("boundary", "Solve x^2 + 7x + 12 = 0.", "x = -3 or x = -4"),
        SftExample("arithmetic", "Compute 123 + 456.", "579"),
        SftExample("percentage", "What is 37% of 200?", "74"),
        SftExample("text", "Classify this sentence.", "positive"),
    ]
    rows = []
    for example in examples:
        full_tokens = tokenizer.encode(example.format_text())
        prompt = f"Question: {example.instruction}\nAnswer: "
        old_offset = len(tokenizer.encode(prompt))
        old_mask = [False] * len(full_tokens)
        for index in range(max(old_offset, 0), len(full_tokens)):
            old_mask[index] = True
        after_tokens, after_mask = sft_tokenize(example, tokenizer)
        prompt_ids = tokenizer.encode(prompt)
        response_ids = tokenizer.encode(example.response)
        rows.append({
            "id": example.example_id,
            "instruction": example.instruction,
            "response": example.response,
            "before": {
                "method": "full-text tokenization plus separately encoded prefix length",
                "token_ids": full_tokens,
                "supervised_token_ids": _masked_ids(full_tokens, old_mask),
            },
            "after": {
                "method": "separate canonical prompt and response tokenization",
                "token_ids": after_tokens,
                "supervised_token_ids": _masked_ids(after_tokens, after_mask),
                "prompt_token_ids": prompt_ids,
                "response_token_ids": response_ids,
                "mask_exact": after_mask == [False] * len(prompt_ids) + [True] * len(response_ids),
                "decode_roundtrip": tokenizer.decode(after_tokens) == example.format_text(),
            },
            "tokenization_changed": full_tokens != after_tokens,
            "supervised_ids_changed": _masked_ids(full_tokens, old_mask) != _masked_ids(after_tokens, after_mask),
        })
    return rows


def _reasoning_probe(tokenizer: TokenizerV2) -> list[dict]:
    examples = [
        ReasoningExample("boundary", "Compute 2 + 3.", ["Add them."], "5"),
        ReasoningExample("algebra", "Solve x + 2 = 5.", ["Subtract 2.", "The result is 3."], "3"),
    ]
    rows = []
    for example in examples:
        full_text = example.format_text()
        full_tokens = tokenizer.encode(full_text)
        prompt = f"{PROBLEM_HEADER}{example.problem}\n\n{REASONING_HEADER}"
        old_offset = len(tokenizer.encode(prompt))
        old_mask = [False] * len(full_tokens)
        for index in range(max(old_offset, 0), len(full_tokens)):
            old_mask[index] = True
        after_tokens, after_mask = reasoning_tokenize(example, tokenizer)
        prompt_ids = tokenizer.encode(prompt)
        suffix_ids = tokenizer.encode(full_text[len(prompt) :])
        rows.append({
            "id": example.example_id,
            "before": {
                "method": "full-text tokenization plus separately encoded prefix length",
                "token_ids": full_tokens,
                "supervised_token_ids": _masked_ids(full_tokens, old_mask),
            },
            "after": {
                "method": "separate canonical prompt and suffix tokenization",
                "token_ids": after_tokens,
                "supervised_token_ids": _masked_ids(after_tokens, after_mask),
                "mask_exact": after_mask == [False] * len(prompt_ids) + [True] * len(suffix_ids),
                "decode_roundtrip": tokenizer.decode(after_tokens) == full_text,
            },
            "tokenization_changed": full_tokens != after_tokens,
            "supervised_ids_changed": _masked_ids(full_tokens, old_mask) != _masked_ids(after_tokens, after_mask),
        })
    return rows


def _generator_probe(tokenizer: TokenizerV2) -> dict:
    adapter = NativeAdapter(
        "experiments/checkpoints/swr02-native/final.pt",
        "configs/swr02_model.yaml",
        "experiments/tokenizer",
        expected_dataset_hash="f9ea5c5f85510d46233ea617726311e793ddb3694bc03c2d99e2200d378cdfb6",
        expected_checkpoint_sha256="ea447c5890a74e176c0f3c0fafc2c31a1c0fbb44105734f04bea20056c9a21d6",
        require_provenance=True,
        model_id="swr03-generator-probe",
    )
    try:
        unequal = None
        for prompts in (["a", "abcd"], ["hi", "goodbye"], ["x", "x y z"]):
            if len({len(tokenizer.encode(prompt)) for prompt in prompts}) > 1:
                unequal = prompts
                break
        if unequal is None:
            raise RuntimeError("could not construct unequal-length prompts")
        singles = [adapter.generate(prompt, max_new_tokens=4) for prompt in unequal]
        batch = adapter.generator.generate(unequal, max_new_tokens=4)
        unequal_result = {
            "prompts": unequal,
            "prompt_lengths": [len(tokenizer.encode(prompt)) for prompt in unequal],
            "single_token_ids": [result["token_ids"] for result in singles],
            "batch_token_ids": [result.token_ids for result in batch],
            "equal": [result["token_ids"] for result in singles] == [result.token_ids for result in batch],
            "path": "sequential_single_sequence_fallback",
        }

        pad_prompts = ["<|pad|>", "a"]
        pad_singles = [adapter.generate(prompt, max_new_tokens=4) for prompt in pad_prompts]
        pad_batch = adapter.generator.generate(pad_prompts, max_new_tokens=4)
        pad_result = {
            "prompts": pad_prompts,
            "prompt_lengths": [len(tokenizer.encode(prompt)) for prompt in pad_prompts],
            "pad_id": tokenizer.special_ids["<|pad|>"],
            "single_token_ids": [result["token_ids"] for result in pad_singles],
            "batch_token_ids": [result.token_ids for result in pad_batch],
            "equal": [result["token_ids"] for result in pad_singles] == [result.token_ids for result in pad_batch],
            "path": "sequential_single_sequence_fallback_for_real_pad_id",
        }

        overflow_prompt = "<|bos|>" * adapter.model.cfg.block_size
        try:
            adapter.generate(overflow_prompt, max_new_tokens=1)
            overflow_error = None
        except ValueError as exc:
            overflow_error = str(exc)
        overflow = {
            "prompt_tokens": len(tokenizer.encode(overflow_prompt)),
            "block_size": adapter.model.cfg.block_size,
            "max_new_tokens": 1,
            "rejected": overflow_error is not None,
            "error": overflow_error,
        }

        prompt = "Compute 123 + 456."
        generated = adapter.generate(prompt, max_new_tokens=3)
        events = list(adapter.stream(prompt, max_new_tokens=3))
        streamed_ids = next((event["token_ids"] for event in reversed(events) if "token_ids" in event), [])
        streaming = {
            "prompt": prompt,
            "generate_token_ids": generated["token_ids"],
            "stream_token_ids": streamed_ids,
            "equal": generated["token_ids"] == streamed_ids,
            "event_count": len(events),
        }
        return {
            "checkpoint": "experiments/checkpoints/swr02-native/final.pt",
            "checkpoint_sha256": adapter.checkpoint_sha256,
            "unequal_length_batch": unequal_result,
            "pad_id_batch": pad_result,
            "context_overflow": overflow,
            "streaming_conformance": streaming,
        }
    finally:
        del adapter
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="experiments/eval")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = TokenizerV2.load("experiments/tokenizer")
    sft = _sft_probe(tokenizer)
    reasoning = _reasoning_probe(tokenizer)
    masking = {
        "schema_version": "swr03-masking-validation-v1",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer_hash": tokenizer.digest(),
        "sft": sft,
        "reasoning": reasoning,
        "summary": {
            "sft_examples": len(sft),
            "reasoning_examples": len(reasoning),
            "sft_tokenization_changed": sum(row["tokenization_changed"] for row in sft),
            "reasoning_tokenization_changed": sum(row["tokenization_changed"] for row in reasoning),
            "sft_supervised_ids_changed": sum(row["supervised_ids_changed"] for row in sft),
            "reasoning_supervised_ids_changed": sum(row["supervised_ids_changed"] for row in reasoning),
            "all_after_masks_exact": all(row["after"]["mask_exact"] for row in sft + reasoning),
            "all_after_decode_roundtrips": all(row["after"]["decode_roundtrip"] for row in sft + reasoning),
        },
        "interpretation": "Before/after rows compare the legacy full-text/prefix-offset approach with explicit segment tokenization; no model quality claim.",
    }
    (output_dir / "swr03-masking-validation.json").write_text(json.dumps(masking, ensure_ascii=False, indent=2), encoding="utf-8")
    generator = {
        "schema_version": "swr03-generator-validation-v1",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        **_generator_probe(tokenizer),
    }
    (output_dir / "swr03-generator-validation.json").write_text(json.dumps(generator, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"masking": masking["summary"], "generator": generator}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
