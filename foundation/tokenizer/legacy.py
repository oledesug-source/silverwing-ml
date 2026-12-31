"""FROZEN historical encoder: tokenizer encoding ``legacy-boundary-v1`` (SW-R09C).

This is ``encode_with_merges`` exactly as it existed at commit 99469171, before
the SW-R08 correction. It is kept verbatim so that checkpoints trained with
the historical token stream (for example the 102M-architecture runs recorded
with ``tokenizer_hash 22398c05...``) can reproduce their training inputs and be
evaluated with the same tokenization. Do not modify this file. The defect: a
merge at the start or end of a symbol sequence did not create the neighbouring
candidate pair, so the historical encoder under-merges (about 2x the tokens of
the reference greedy algorithm).

New tokenizers use ``corrected-v2`` (``encode_with_merges`` in ``bpe.py``).
"""

from __future__ import annotations

import heapq

from .bpe import MERGE_BASE, NUM_SPECIALS


def encode_with_merges_legacy_v1(text: str, pair_rank: dict[tuple[str, str], int], token_rank: dict[str, int]) -> list[int]:
    """Encode text to ids applying all available merges.

    Greedily merges the lowest-rank adjacent pair until none remain. Uses a
    min-heap over adjacent pairs with lazy invalidation over a linked list of
    live elements, so each merge costs O(log n) instead of an O(n) rescan of
    every adjacent pair (the reference GPT-2 encoder is O(n^2)). Produces the
    same token ids as the reference greedy algorithm.
    """
    raw = [chr(b) for b in text.encode("utf-8")]
    n = len(raw)
    if n < 2:
        return [ord(t) + NUM_SPECIALS if len(t) == 1 else MERGE_BASE + token_rank[t] for t in raw]

    nxt = list(range(1, n)) + [-1]
    prv = [-1] + list(range(0, n - 1))
    heap = []
    for i in range(n - 1):
        rank = pair_rank.get((raw[i], raw[i + 1]))
        if rank is not None:
            heapq.heappush(heap, (rank, i))

    while heap:
        rank, i = heapq.heappop(heap)
        j = nxt[i]
        if j == -1:
            continue
        if pair_rank.get((raw[i], raw[j])) != rank:
            continue
        merged = raw[i] + raw[j]
        k = nxt[j]
        h = prv[i]
        raw[i] = merged
        nxt[i] = k
        if k != -1:
            prv[k] = i
        if h != -1 and k != -1:
            left_rank = pair_rank.get((raw[h], merged))
            if left_rank is not None:
                heapq.heappush(heap, (left_rank, h))
            right_rank = pair_rank.get((merged, raw[k]))
            if right_rank is not None:
                heapq.heappush(heap, (right_rank, i))

    ids: list[int] = []
    i = 0
    while i != -1:
        token = raw[i]
        if len(token) == 1:
            ids.append(ord(token) + NUM_SPECIALS)
        else:
            ids.append(MERGE_BASE + token_rank[token])
        i = nxt[i]
    return ids
