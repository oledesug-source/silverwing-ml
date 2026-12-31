"""SW-R08 B6: perplexity_from_loss overflow and NaN behaviour."""

from __future__ import annotations

import math

import pytest

from foundation.training.metrics import perplexity_from_loss


def test_normal_loss_matches_exp() -> None:
    assert perplexity_from_loss(1.0) == pytest.approx(math.e)


def test_large_loss_does_not_raise_overflow() -> None:
    value = perplexity_from_loss(800.0)
    assert value == math.inf or value > 1e300


def test_nan_loss_propagates_nan() -> None:
    assert math.isnan(perplexity_from_loss(float("nan")))


def test_negative_loss_rejected() -> None:
    with pytest.raises(ValueError):
        perplexity_from_loss(-0.1)
