"""Regression tests for Ticket T-10 (FEY-06): EvaluationMetric.deterministic_score guards."""

from __future__ import annotations

from dataclasses import replace

import pytest

from milcy.interfaces import EvaluationMetric


def _valid_metric() -> EvaluationMetric:
    return EvaluationMetric(
        speed_mps=8.0,
        flight_time_s=2.5,
        max_ld_ratio=10.0,
        steady_glide_fraction=0.8,
        stability=0.9,
        distance_m=15.0,
        max_altitude_m=1.5,
        landed=True,
        crashed=False,
        diverged=False,
        status="ok",
        launch_altitude_m=1.5,
    )


@pytest.mark.parametrize("bad_alt", [float("nan"), float("inf"), float("-inf")])
def test_t10_deterministic_score_rejects_nonfinite_max_altitude(bad_alt: float) -> None:
    base = _valid_metric()
    assert base.deterministic_score > 0.0
    bad = replace(base, max_altitude_m=bad_alt)
    assert bad.deterministic_score == 0.0


@pytest.mark.parametrize("bad_launch_alt", [0.0, -0.01, -1.5])
def test_t10_deterministic_score_rejects_nonpositive_launch_altitude(bad_launch_alt: float) -> None:
    base = _valid_metric()
    assert base.deterministic_score > 0.0
    bad = replace(base, launch_altitude_m=bad_launch_alt)
    assert bad.deterministic_score == 0.0


def test_t10_deterministic_score_preserves_positive_launch_altitude_behavior() -> None:
    normal = _valid_metric()
    low_positive = replace(normal, launch_altitude_m=0.10)
    assert normal.deterministic_score > 0.0
    assert low_positive.deterministic_score > 0.0
