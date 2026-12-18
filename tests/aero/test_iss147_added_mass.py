"""Tests for Issue #147 [2-3]: 3D low-AR flat-plate added mass & inertia in 6DoF."""
from __future__ import annotations

import math

import pytest

from milcy.aero.flight_6dof import LightweightFlight6DoF, compute_low_ar_added_mass_inertia
from milcy.aero.vlm import VLMPolar
from tools.eval_added_mass_impact import evaluate_added_mass_impact


def _sample_polar(span: float = 0.14, chord: float = 0.24) -> VLMPolar:
    area = 0.5 * span * chord
    return VLMPolar(
        cl0=0.05,
        cl_alpha=2.8,
        cd0=0.045,
        induced_k=0.18,
        cm0=0.015,
        cm_alpha=-0.45,
        cl_max=0.95,
        stall_alpha_deg=24.0,
        ref_area_m2=area,
        ref_chord_m=chord,
        ref_span_m=span,
        panel_count=48,
        static_margin_norm=0.16,
    )


def test_added_mass_formula_limits_and_scaling() -> None:
    rho = 1.225
    s, c, b = 0.02, 0.22, 0.14
    m_yy, ixx_a, izz_a = compute_low_ar_added_mass_inertia(rho, s, c, b)
    assert m_yy > 0.0 and ixx_a > 0.0 and izz_a > 0.0

    m_yy2, ixx_a2, izz_a2 = compute_low_ar_added_mass_inertia(2.0 * rho, s, c, b)
    assert math.isclose(m_yy2, 2.0 * m_yy, rel_tol=1e-12)
    assert math.isclose(ixx_a2, 2.0 * ixx_a, rel_tol=1e-12)
    assert math.isclose(izz_a2, 2.0 * izz_a, rel_tol=1e-12)

    m_yy_hi, _, _ = compute_low_ar_added_mass_inertia(rho, 1.0, 0.01, 100.0)
    assert math.isclose(m_yy_hi, 0.25 * math.pi * rho * 1.0 * 0.01, rel_tol=1e-4)

    m_yy_lo, _, _ = compute_low_ar_added_mass_inertia(rho, s, c, 0.05)
    assert m_yy_lo < m_yy


def test_added_mass_default_off_is_bit_exact() -> None:
    pol = _sample_polar()
    sim_default = LightweightFlight6DoF(device="cpu")
    sim_off = LightweightFlight6DoF(device="cpu", enable_added_mass=False)
    res_def = sim_default.simulate(pol, mass_kg=0.005, launch_speed_mps=7.5, launch_pitch_deg=5.0, gust_intensity=0.3, seed=11)
    res_off = sim_off.simulate(pol, mass_kg=0.005, launch_speed_mps=7.5, launch_pitch_deg=5.0, gust_intensity=0.3, seed=11)
    assert res_def.distance_m == res_off.distance_m
    assert res_def.flight_time_s == res_off.flight_time_s
    assert res_def.max_altitude_m == res_off.max_altitude_m


@pytest.mark.parametrize("gust_intensity", [0.0, 0.35])
def test_added_mass_c99_python_scalar_and_vectorized_parity(gust_intensity: float) -> None:
    pols = [_sample_polar(0.14, 0.24), _sample_polar(0.18, 0.19)]
    masses = [0.005, 0.0048]
    inertias = [(1.2e-5, 2.0e-5, 1.8e-5), (1.6e-5, 2.2e-5, 1.5e-5)]
    kwargs = dict(
        polars=pols,
        masses_kg=masses,
        inertias_kg_m2=inertias,
        launch_speeds_mps=[7.5, 6.8],
        launch_pitches_deg=[4.0, 6.0],
        launch_altitudes_m=[1.5, 1.5],
        gust_intensities=[gust_intensity, gust_intensity],
        seeds=[17, 19],
        dt=0.005,
        duration_s=4.0,
    )

    sim_c99 = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    res_c99 = sim_c99.simulate_batch(**kwargs)  # type: ignore[arg-type]

    sim_py = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_py._USE_C99_KERNEL = False
    res_py = sim_py.simulate_batch(**kwargs)  # type: ignore[arg-type]

    sim_vec = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
    res_vec = sim_vec.simulate_batch(**kwargs)  # type: ignore[arg-type]

    sim_off = LightweightFlight6DoF(device="cpu", enable_added_mass=False)
    res_off = sim_off.simulate_batch(**kwargs)  # type: ignore[arg-type]

    for i in range(len(pols)):
        assert math.isfinite(res_c99[i].distance_m) and res_c99[i].distance_m > 0.5
        assert math.isclose(res_c99[i].distance_m, res_py[i].distance_m, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(res_c99[i].distance_m, res_vec[i].distance_m, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(res_c99[i].flight_time_s, res_vec[i].flight_time_s, rel_tol=1e-9, abs_tol=1e-9)
        assert not math.isclose(res_c99[i].distance_m, res_off[i].distance_m, rel_tol=1e-5)


def test_eval_added_mass_impact_smoke() -> None:
    summary = evaluate_added_mass_impact(n_designs=4, seed=7)
    assert summary["n_evaluated"] >= 3
    assert summary["mean_added_mass_ratio"] > 0.0
    assert -1.0 <= summary["distance_spearman_rho"] <= 1.0
    assert -1.0 <= summary["distance_kendall_tau"] <= 1.0
    assert math.isfinite(summary["mean_distance_delta_m"])


def test_eval_added_mass_impact_strict_v2_no_attr_error() -> None:
    summary = evaluate_added_mass_impact(n_designs=2, seed=7, strict_v2=True)
    assert summary["strict_v2"] is True
    assert summary["n_evaluated"] >= 1
