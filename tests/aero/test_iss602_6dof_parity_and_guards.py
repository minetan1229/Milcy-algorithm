"""Regression tests for ISS-602: 6DoF scalar/vector parity, input guards, and negative-speed score hack."""

from __future__ import annotations

import math

import pytest

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import EvaluationMetric


def _base_polar(**overrides) -> VLMPolar:
    kwargs = dict(
        cl0=0.1,
        cl_alpha=2.5,
        cm0=0.02,
        cm_alpha=-0.3,
        cd0=0.04,
        induced_k=0.15,
        cl_max=0.9,
        stall_alpha_deg=15.0,
        panel_count=32,
        ref_area_m2=0.02,
        ref_chord_m=0.15,
        ref_span_m=0.16,
        static_margin_norm=0.4,
    )
    kwargs.update(overrides)
    return VLMPolar(**kwargs)


def test_iss602_scalar_vs_vectorized_parity_on_negative_cl_max() -> None:
    """Part 2 #3: B=1 (scalar) and B=65 (vectorized) must match even when cl_max < 0."""
    sim = LightweightFlight6DoF(device="cpu")
    p = _base_polar(cl_max=-0.5)
    s1 = sim.simulate_batch([p], [0.005], [8.0])[0]
    s65 = sim.simulate_batch([p] * 65, [0.005] * 65, [8.0] * 65)[0]
    assert math.isclose(s1.distance_m, s65.distance_m, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(s1.flight_time_s, s65.flight_time_s, rel_tol=1e-6, abs_tol=1e-6)


def test_iss602_invalid_6dof_inputs_do_not_crash_or_launch_underground() -> None:
    """Part 2 #2: non-finite/negative/extreme 6DoF inputs must safely reject without crashing."""
    sim = LightweightFlight6DoF(device="cpu")
    p_ok = _base_polar()

    with pytest.raises(ValueError, match="dt"):
        sim.simulate_batch([p_ok], [0.005], [8.0], dt=0.0)
    with pytest.raises(ValueError, match="duration_s"):
        sim.simulate_batch([p_ok], [0.005], [8.0], duration_s=float("inf"))
    with pytest.raises(ValueError, match="duration_s"):
        sim.simulate_batch([p_ok], [0.005], [8.0], duration_s=float("nan"))

    cases = [
        ([p_ok], [float("nan")], [8.0], [1.5]),
        ([p_ok], [0.005], [1e200], [1.5]),
        ([_base_polar(ref_area_m2=-0.02)], [0.005], [8.0], [1.5]),
        ([p_ok], [0.005], [8.0], [-10.0]),
        ([p_ok], [0.005], [8.0], [0.0]),
    ]
    for pols, ms, spds, alts in cases:
        res = sim.simulate_batch(pols, ms, spds, launch_altitudes_m=alts)[0]
        assert res.crashed and res.diverged
        assert res.status == "invalid_input"


def test_iss602_glitch5_negative_launch_speed_scores_zero() -> None:
    """GLITCH #5: negative or zero launch speed must not inflate deterministic_score."""
    m_pos = EvaluationMetric(
        speed_mps=10.0,
        flight_time_s=3.0,
        max_ld_ratio=12.0,
        steady_glide_fraction=0.8,
        stability=0.9,
        distance_m=20.0,
        launch_altitude_m=1.5,
        max_altitude_m=1.5,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    m_neg = EvaluationMetric(
        speed_mps=-10.0,
        flight_time_s=3.0,
        max_ld_ratio=12.0,
        steady_glide_fraction=0.8,
        stability=0.9,
        distance_m=20.0,
        launch_altitude_m=1.5,
        max_altitude_m=1.5,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    assert m_pos.deterministic_score > 0.0
    assert m_neg.deterministic_score == 0.0
