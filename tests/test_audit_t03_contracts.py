"""Regression tests for Audit T-03: EvaluationMetric landed/bounce guards (F-04) & elastica EI/L guards (F-07)."""
from __future__ import annotations

import pytest

from milcy.aero.aeroelastic import elastica_cantilever_tip
from milcy.interfaces import EvaluationMetric


def test_t03_f04_evaluation_metric_landed_contradiction_and_negative_bounce():
    """F-04 [P1]: status='landed' with landed=False or negative bounce_count must score 0.0."""
    m_contradict = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=2.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.9,
        distance_m=10.0,
        max_altitude_m=1.6,
        landed=False,
        crashed=False,
        diverged=False,
        status="landed",
    )
    assert m_contradict.deterministic_score == 0.0

    m_neg_bounce = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=2.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.9,
        distance_m=10.0,
        max_altitude_m=1.6,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
        bounce_count=-1,
    )
    assert m_neg_bounce.deterministic_score == 0.0

    # Valid landed flight still scores positively
    m_ok = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=2.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.9,
        distance_m=10.0,
        max_altitude_m=1.6,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
        bounce_count=0,
    )
    assert m_ok.deterministic_score > 0.0


def test_t03_f07_elastica_rejects_nonpositive_ei_and_span():
    """F-07 [P1]: elastica_cantilever_tip must reject EI <= 0 and semispan L <= 0 instead of clamping."""
    for bad_ei in (0.0, -1.0, float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            elastica_cantilever_tip(semispan_m=0.1, uniform_line_load_npm=1.0, ei_nm2=bad_ei)
    for bad_l in (0.0, -0.05, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            elastica_cantilever_tip(semispan_m=bad_l, uniform_line_load_npm=1.0, ei_nm2=1e-3)
