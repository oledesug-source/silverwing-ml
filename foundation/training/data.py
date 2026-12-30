"""Tokenized, packed, causal sequence data for pretraining.

Reads the sharded corpus (train.*.jsonl / validation.*.jsonl) produced by the
M02/M03 pipeline, tokenizes documents with Tokenizer V2, appends the
<|endoftext|> separator after every document and packs the token stream into
contiguous block_size windows. Targets are the input shifted by one position,
so each block models the exact token stream seen by the decoder.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch

from ..tokenizer import TokenizerV2


class ShuffledBatchStream:
    """Infinite deterministic stream with serializable shuffle progress.

    Saving this state immediately after a training step lets a resumed run use
    the exact next batch rather than merely restarting a seeded shuffle.
    """

    def __init__(self, data: "PretrainingData", batch_size: int, seed: int) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.data = data
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.indices: list[int] = []
        self.position = 0

    def __iter__(self) -> "ShuffledBatchStream":
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.data.n_blocks == 0:
            raise ValueError("cannot stream batches from empty training data")
        if self.position >= len(self.indices):
            self.indices = self.data.shuffled_indices(self.rng)
            self.position = 0
        batch_indices = self.indices[self.position : self.position + self.batch_size]
        self.position += len(batch_indices)
        return self.data.batch(batch_indices)

    def state_dict(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "rng_state": self.rng.getstate(),
            "indices": list(self.indices),
            "position": self.position,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state.get("batch_size", self.batch_size)) != self.batch_size:
            raise ValueError("checkpoint batch_size does not match the configured batch_size")
        indices = [int(index) for index in state.get("indices", [])]
        position = int(state.get("position", 0))
        if any(index < 0 or index >= self.data.n_blocks for index in indices):
            raise ValueError("checkpoint data stream contains an invalid block index")
        if position < 0 or position > len(indices):
            raise ValueError("checkpoint data stream has an invalid position")
        if "rng_state" not in state:
            raise ValueError("checkpoint data stream is missing rng_state")
        self.rng.setstate(state["rng_state"])
        self.indices = indices
        self.position = position


class PretrainingData:
    def __init__(
        self,
        corpus_dir: str | Path,
        tokenizer: TokenizerV2,
        split: str = "train",
        block_size: int = 512,
        max_tokens: int | None = None,
        strict: bool = False,
        verify_content: bool = False,
    ) -> None:
        if block_size <= 0 or (max_tokens is not None and max_tokens <= 0):
            raise ValueError("block_size and max_tokens must be positive")
        self.block_size = block_size
        self.strict = strict
        self.verify_content = verify_content
        self.requested_max_tokens = max_tokens
        self.truncated = False
        self.eos_id = tokenizer.special_ids["<|endoftext|>"]
        corpus_dir = Path(corpus_dir)
        tokens: list[int] = []
        n_documents = 0
        seen_ids: set[str] = set()
        for shard in sorted(corpus_dir.glob(f"{split}.*.jsonl")):
            for line_number, line in enumerate(shard.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    if strict:
                        raise ValueError(f"invalid corpus JSON at {shard}:{line_number}") from exc
                    continue
                if not isinstance(record, dict):
                    if strict:
                        raise ValueError(f"corpus record is not an object at {shard}:{line_number}")
                    continue
                text = record.get("text", "")
                if not isinstance(text, str):
                    if strict:
                        raise ValueError(f"corpus text is not a string at {shard}:{line_number}")
                    continue
                if not text:
                    continue
                document_id = record.get("document_id")
                if strict and document_id in seen_ids:
                    raise ValueError(f"duplicate document_id in training data: {document_id}")
                if document_id:
                    seen_ids.add(document_id)
                if record.get("split") is not None and record.get("split") != split:
                    if strict:
                        raise ValueError(f"corpus split mismatch at {shard}:{line_number}")
                    continue
                if verify_content and record.get("content_hash") != hashlib.sha256(text.strip().encode("utf-8")).hexdigest():
                    raise ValueError(f"corpus content_hash mismatch at {shard}:{line_number}")
                tokens.extend(tokenizer.encode(text))
                tokens.append(self.eos_id)
                n_documents += 1
                if max_tokens is not None and len(tokens) >= max_tokens:
                    self.truncated = True
                    break
            if max_tokens is not None and len(tokens) >= max_tokens:
                break
        self.tokens = tokens
        self.n_documents = n_documents
        self.n_blocks = max(0, (len(tokens) - 1) // block_size)

    def __len__(self) -> int:
        return self.n_blocks

    def num_tokens(self) -> int:
        return len(self.tokens)

    def _block(self, index: int) -> list[int]:
        start = index * self.block_size
        return self.tokens[start : start + self.block_size + 1]

    def batch(self, block_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        if not block_indices:
            raise ValueError("cannot build a batch from empty block indices")
        if any(index < 0 or index >= self.n_blocks for index in block_indices):
            raise ValueError("batch contains an out-of-range block index")
        xs: list[list[int]] = []
        ys: list[list[int]] = []
        for i in block_indices:
            block = self._block(i)
            xs.append(block[: self.block_size])
            ys.append(block[1:])
        return (
            torch.tensor(xs, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
        )

    def shuffled_indices(self, rng: random.Random) -> list[int]:
        indices = list(range(self.n_blocks))
        rng.shuffle(indices)
        return indices

    def batches(self, batch_size: int, seed: int):
        """Infinite shuffled stream of (input_ids, targets) batches."""
        yield from ShuffledBatchStream(self, batch_size, seed)

    def batch_stream(self, batch_size: int, seed: int) -> ShuffledBatchStream:
        return ShuffledBatchStream(self, batch_size, seed)

    def ordered_batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.n_blocks == 0:
            return None
        return self.batch(list(range(min(n, self.n_blocks))))
