"""Numerically safe metric helpers (SW-R08K).

Overflow policy: perplexity is ``exp(loss)``. When the loss is larger than the
largest value whose exponential is representable as a float64, the perplexity
is reported as ``+inf`` (documented, deterministic, JSON-representable as
``Infinity`` by Python's json module). Invalid inputs are never silently
replaced:

* NaN loss        -> NaN is returned (the report shows the invalid run).
* +inf loss       -> +inf.
* negative loss   -> ValueError (cross-entropy and NLL are non-negative).
* empty batches   -> callers must check for zero supervised tokens first.
"""

from __future__ import annotations

import math
import sys

_LOG_MAX_FLOAT = math.log(sys.float_info.max)


def perplexity_from_loss(loss: float) -> float:
    """Return ``exp(loss)`` with the documented overflow and NaN policy."""
    value = float(loss)
    if math.isnan(value):
        return float("nan")
    if value < 0.0:
        raise ValueError(f"negative loss {value!r} is not a valid cross-entropy")
    if math.isinf(value) or value > _LOG_MAX_FLOAT:
        return float("inf")
    return math.exp(value)
