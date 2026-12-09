"""Regression tests for Ticket T-09 (FEY-05 Category A): _spearman_rank_corr guards for n<2 and non-finite inputs."""

from __future__ import annotations

import math

import pytest

from milcy.cfd.calibration import _spearman_rank_corr


def test_t09_spearman_returns_nan_for_insufficient_samples() -> None:
    """_spearman_rank_corr must return NaN (not fabricated 1.0) when n < 2 or lengths differ."""
    assert math.isnan(_spearman_rank_corr([], []))
    assert math.isnan(_spearman_rank_corr([1.0], [1.0]))
    assert math.isnan(_spearman_rank_corr([1.0, 2.0], [1.0]))


def test_t09_spearman_returns_nan_for_nan_or_inf_inputs() -> None:
    """_spearman_rank_corr must return NaN (not fabricated 0.5) when NaN or Inf is present."""
    assert math.isnan(_spearman_rank_corr([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0]))
    assert math.isnan(_spearman_rank_corr([1.0, 2.0, 3.0], [1.0, float("nan"), 3.0]))
    assert math.isnan(_spearman_rank_corr([1.0, float("inf"), 3.0], [1.0, 2.0, 3.0]))
    assert math.isnan(_spearman_rank_corr([1.0, 2.0, 3.0], [float("-inf"), 2.0, 3.0]))


def test_t09_spearman_preserves_valid_finite_pairs_and_ties() -> None:
    """Valid finite pairs (n >= 2), ties, and constant arrays must keep exact existing values."""
    assert _spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) == pytest.approx(1.0)
    assert _spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]) == pytest.approx(-1.0)
    assert _spearman_rank_corr([1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert _spearman_rank_corr([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]) == pytest.approx(0.5)
    assert _spearman_rank_corr([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)
