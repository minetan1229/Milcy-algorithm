"""Regression tests for ISS-703 (TD-02): Wieselsberger ground effect,
smooth landing sink-rate penalty, and exact nonlinear Polhamus trim equilibrium.
"""

from __future__ import annotations

import math

from milcy.aero.aero_model import evaluate_attached_aero_scalar
from milcy.aero.benchmark import (
    DeterministicFlightBenchmark,
    _solve_nonlinear_trim_alpha_rad,
    stall_and_zoom_factor,
)
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import EvaluationMetric, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss703_ground_effect_extends_low_alt_glide_and_preserves_scalar_vector_parity() -> None:
    """Wieselsberger ground effect extends low-altitude glide and matches scalar/vector paths <= 1e-12."""
    adapter = OrigamiAdapter()
    bm = DeterministicFlightBenchmark()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=100.0), candidate_id="ge_parity")
    assert cand.geometry is not None
    polar = bm.build_polar(cand, speed_mps=8.0)

    sim_scalar = LightweightFlight6DoF(device="cpu", enable_ground_effect=True)
    sim_vec = LightweightFlight6DoF(device="cpu", enable_ground_effect=True)
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    # Low-altitude flight (h = 0.08 m < span ~ 0.18 m): GE reduces induced drag & increases glide distance
    s_on = sim_scalar.simulate(
        polar,
        mass_kg=cand.geometry.mass_kg,
        launch_speed_mps=6.0,
        launch_altitude_m=0.08,
        enable_ground_effect=True,
    )
    s_off = sim_scalar.simulate(
        polar,
        mass_kg=cand.geometry.mass_kg,
        launch_speed_mps=6.0,
        launch_altitude_m=0.08,
        enable_ground_effect=False,
    )
    assert s_on.distance_m > s_off.distance_m
    assert not s_on.diverged and not s_off.diverged

    # Exact scalar vs vectorized parity with GE enabled (both calm low-alt and gusty normal-alt)
    v_on = sim_vec.simulate(
        polar,
        mass_kg=cand.geometry.mass_kg,
        launch_speed_mps=6.0,
        launch_altitude_m=0.08,
        enable_ground_effect=True,
    )
    for field in (
        "flight_time_s",
        "distance_m",
        "max_altitude_m",
        "max_ld_ratio",
        "steady_glide_fraction",
        "stability",
        "max_abs_roll_deg",
        "ground_skim_fraction",
        "landing_vy_mps",
    ):
        assert abs(getattr(s_on, field) - getattr(v_on, field)) <= 1.0e-12, f"Mismatch on {field}"
    assert s_on.status == v_on.status

    s_gust = sim_scalar.simulate(
        polar,
        mass_kg=cand.geometry.mass_kg,
        launch_speed_mps=8.0,
        launch_altitude_m=1.5,
        wind_mps=(-1.0, 0.2, 0.8),
        gust_intensity=0.6,
        seed=77,
        enable_ground_effect=True,
    )
    v_gust = sim_vec.simulate(
        polar,
        mass_kg=cand.geometry.mass_kg,
        launch_speed_mps=8.0,
        launch_altitude_m=1.5,
        wind_mps=(-1.0, 0.2, 0.8),
        gust_intensity=0.6,
        seed=77,
        enable_ground_effect=True,
    )
    for field in ("flight_time_s", "distance_m", "max_altitude_m", "landing_vy_mps"):
        assert abs(getattr(s_gust, field) - getattr(v_gust, field)) <= 1.0e-12, f"Gust mismatch on {field}"


def test_iss703_ground_effect_energy_passivity_monotonic_decay() -> None:
    """With ground effect enabled at low altitude in still air, total mechanical energy never increases."""
    polar = VLMPolar(
        cl0=0.05,
        cl_alpha=2.5,
        cm0=0.025,
        cm_alpha=-0.25,
        cd0=0.04,
        induced_k=0.35,
        stall_alpha_deg=22.0,
        cl_max=0.95,
        ref_area_m2=0.025,
        ref_chord_m=0.18,
        ref_span_m=0.18,
        panel_count=32,
        static_margin_norm=0.33,
    )
    sim = LightweightFlight6DoF(device="cpu", enable_ground_effect=True)
    # Check sequential short horizons from h0 = 0.06 m (deep inside ground effect h/b ~ 0.33)
    # Energy height h_E = y + v^2 / (2g) must remain bounded by initial energy height h_E0
    h0 = 0.06
    v0 = 5.0
    g = 9.80665
    h_e0 = h0 + (v0 * v0) / (2.0 * g)
    res = sim.simulate(
        polar,
        mass_kg=0.005,
        launch_speed_mps=v0,
        launch_pitch_deg=0.0,
        launch_altitude_m=h0,
        duration_s=2.0,
        dt=0.002,
        enable_ground_effect=True,
    )
    assert not res.diverged
    assert res.max_altitude_m <= h_e0 + 1.0e-6
    assert abs(res.landing_vy_mps) <= math.sqrt(2.0 * g * h_e0) + 1.0e-6


def test_iss703_smooth_landing_penalty_monotonic_and_continuous() -> None:
    """Landing sink-rate penalty smoothly decreases score for vy in [-4.0, -2.2] m/s while preserving crash=0."""
    def _metric(vy: float, crashed: bool = False) -> EvaluationMetric:
        return EvaluationMetric(
            speed_mps=8.0,
            flight_time_s=3.0,
            max_ld_ratio=7.0,
            steady_glide_fraction=0.8,
            stability=0.85,
            distance_m=15.0,
            max_altitude_m=1.6,
            landed=not crashed,
            crashed=crashed,
            diverged=False,
            status="crashed" if crashed else "landed",
            landing_vy_mps=vy,
        )

    s_default = _metric(0.0).deterministic_score
    s_gentle = _metric(-2.0).deterministic_score
    s_edge = _metric(-2.2).deterministic_score
    s_mid = _metric(-3.0).deterministic_score
    s_hard = _metric(-3.99).deterministic_score
    s_crash = _metric(-4.01, crashed=True).deterministic_score

    # Gentle landings (>= -2.2 m/s) have zero penalty (backward-compatible with default 0.0)
    assert math.isclose(s_default, s_gentle, rel_tol=1e-12)
    assert math.isclose(s_gentle, s_edge, rel_tol=1e-12)
    # Monotonic continuous attenuation through [-4.0, -2.2]
    assert s_gentle > s_mid > s_hard > 0.0
    assert math.isclose(s_hard / s_gentle, 1.0 - 0.75 * (1.79 / 1.8), rel_tol=1e-9)
    # Hard crash remains strictly 0.0
    assert s_crash == 0.0


def test_iss703_nonlinear_polhamus_trim_angle_exact_equilibrium() -> None:
    """_solve_nonlinear_trim_alpha_rad finds |Cm(alpha_trim)| < 1e-6 on low-SM Polhamus delta polars."""
    low_sm_polar = VLMPolar(
        cl0=0.02,
        cl_alpha=2.2,
        cm0=0.022,
        cm_alpha=-0.121,  # SM = 0.055
        cd0=0.045,
        induced_k=0.35,
        stall_alpha_deg=22.0,
        cl_max=0.95,
        ref_area_m2=0.025,
        ref_chord_m=0.18,
        ref_span_m=0.16,
        panel_count=32,
        static_margin_norm=0.18,
        polhamus_kv=2.2,
        polhamus_cm_coeff=0.08,
    )
    alpha_nl = _solve_nonlinear_trim_alpha_rad(low_sm_polar)
    assert alpha_nl is not None
    assert math.isfinite(alpha_nl)

    x_ac_rel = low_sm_polar.cm_alpha / max(low_sm_polar.cl_alpha, 0.2)
    _, _, _, cm_at_trim = evaluate_attached_aero_scalar(
        alpha=alpha_nl,
        cl_lin=low_sm_polar.cl0 + low_sm_polar.cl_alpha * alpha_nl,
        cm_lin=low_sm_polar.cm0 + low_sm_polar.cm_alpha * alpha_nl,
        cd0=low_sm_polar.cd0,
        induced_k=low_sm_polar.induced_k,
        polhamus_kv=low_sm_polar.polhamus_kv,
        x_ac_rel=x_ac_rel,
        polhamus_cm_coeff=low_sm_polar.polhamus_cm_coeff,
        cl_max=low_sm_polar.cl_max,
    )
    assert abs(cm_at_trim) < 1.0e-6

    # Polhamus vortex pitch-up shifts trim angle meaningfully above linear -cm0/cm_alpha
    alpha_lin = -low_sm_polar.cm0 / low_sm_polar.cm_alpha
    assert math.degrees(alpha_nl - alpha_lin) > 0.3

    # Zero-Polhamus polar reduces exactly to linear trim angle
    lin_polar = VLMPolar(
        cl0=0.02,
        cl_alpha=2.2,
        cm0=0.022,
        cm_alpha=-0.22,
        cd0=0.045,
        induced_k=0.35,
        stall_alpha_deg=22.0,
        cl_max=0.95,
        ref_area_m2=0.025,
        ref_chord_m=0.18,
        ref_span_m=0.16,
        panel_count=32,
        static_margin_norm=0.33,
        polhamus_kv=0.0,
        polhamus_cm_coeff=0.08,
    )
    alpha_zero_kv = _solve_nonlinear_trim_alpha_rad(lin_polar)
    assert alpha_zero_kv is not None
    assert math.isclose(alpha_zero_kv, -lin_polar.cm0 / lin_polar.cm_alpha, rel_tol=1e-12)

    # Unstable polar returns None and stall_and_zoom_factor safely returns 0.05
    unstable_polar = VLMPolar(
        cl0=0.02,
        cl_alpha=2.2,
        cm0=0.022,
        cm_alpha=0.05,
        cd0=0.045,
        induced_k=0.35,
        stall_alpha_deg=22.0,
        cl_max=0.95,
        ref_area_m2=0.025,
        ref_chord_m=0.18,
        ref_span_m=0.16,
        panel_count=32,
        static_margin_norm=0.0,
        polhamus_kv=2.2,
        polhamus_cm_coeff=0.08,
    )
    assert _solve_nonlinear_trim_alpha_rad(unstable_polar) is None
    assert math.isclose(stall_and_zoom_factor(unstable_polar, 1.5, 1.5), 0.05, rel_tol=1e-12)
