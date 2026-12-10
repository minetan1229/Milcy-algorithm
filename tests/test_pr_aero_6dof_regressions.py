"""Regression tests for PR aero/6DoF invariants, consistency guards, and C99 acceleration."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def _build_real_vlm_candidate():
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="pr-aero-reg", include_macro=False)
    assert cand.geometry is not None
    polar = bench.build_polar(cand, speed_mps=8.0)
    return cand, polar, bench


def test_t1a_cd0_component_consistency_guard_on_real_vlm_polar() -> None:
    """Replacing only cd0 on a 3-component VLM polar must still reduce 6DoF distance (< 0.70x)."""
    cand, pol, _ = _build_real_vlm_candidate()
    assert pol.cd0_lam is not None and pol.cd0_re_form is not None and pol.cd0_const is not None
    mass = cand.geometry.mass_kg

    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    pol_5x = replace(pol, cd0=pol.cd0 * 5.0)
    for sim in (sim_sc, sim_vec):
        base = sim.simulate(pol, mass_kg=mass, launch_speed_mps=8.0)
        high_drag = sim.simulate(pol_5x, mass_kg=mass, launch_speed_mps=8.0)
        assert base.distance_m > 1.0
        assert high_drag.distance_m < 0.70 * base.distance_m

    # Zero component sum fallback: when components sum to 0 but cd0 > 0, guard disables 3-comp path
    pol_zero_comp = replace(pol, cd0=pol.cd0 * 5.0, cd0_lam=0.0, cd0_re_form=0.0, cd0_const=0.0)
    res_zero = sim_sc.simulate(pol_zero_comp, mass_kg=mass, launch_speed_mps=8.0)
    res_base = sim_sc.simulate(pol, mass_kg=mass, launch_speed_mps=8.0)
    assert res_zero.distance_m < 0.70 * res_base.distance_m


def test_t1a_vlm_polar_cd0_invariant_methods() -> None:
    """VLMPolar cd0 helper methods keep cd0 == cd0_lam + cd0_re_form + cd0_const and floor >= 0.008."""
    _, pol, _ = _build_real_vlm_candidate()
    assert pol.cd0_lam is not None and pol.cd0_re_form is not None and pol.cd0_const is not None

    p_low = pol.with_speed_rescaled_cd0(6.0)
    assert math.isclose(p_low.ref_speed_mps, 6.0)
    assert p_low.cd0 > pol.cd0
    assert math.isclose(p_low.cd0, p_low.cd0_lam + p_low.cd0_re_form + p_low.cd0_const, rel_tol=1e-12)

    p_delta = pol.with_cd0_delta(0.005)
    assert math.isclose(p_delta.cd0, pol.cd0 + 0.005, rel_tol=1e-12)
    assert math.isclose(p_delta.cd0_const, pol.cd0_const + 0.005, rel_tol=1e-12)
    assert math.isclose(p_delta.cd0, p_delta.cd0_lam + p_delta.cd0_re_form + p_delta.cd0_const, rel_tol=1e-12)

    p_scale = pol.with_cd0_scale(1.20)
    assert math.isclose(p_scale.cd0, pol.cd0 * 1.20, rel_tol=1e-12)
    assert math.isclose(p_scale.cd0, p_scale.cd0_lam + p_scale.cd0_re_form + p_scale.cd0_const, rel_tol=1e-12)

    # Floor enforcement at 0.008
    p_tiny = pol.with_cd0_scale(0.01)
    assert math.isclose(p_tiny.cd0, 0.008, rel_tol=1e-12)
    assert math.isclose(p_tiny.cd0_lam + p_tiny.cd0_re_form + p_tiny.cd0_const, 0.008, rel_tol=1e-12)

    # Fallback when 3 components are None
    pol_no_comp = replace(pol, cd0_lam=None, cd0_re_form=None, cd0_const=None)
    p_nc_low = pol_no_comp.with_speed_rescaled_cd0(6.0)
    assert p_nc_low.cd0 > pol_no_comp.cd0
    assert p_nc_low.cd0_lam is None
    assert math.isclose(pol_no_comp.with_cd0_delta(0.005).cd0, pol_no_comp.cd0 + 0.005, rel_tol=1e-12)
    assert math.isclose(pol_no_comp.with_cd0_scale(1.20).cd0, pol_no_comp.cd0 * 1.20, rel_tol=1e-12)


def test_t1a_6dof_input_and_constructor_guards() -> None:
    """Constructor rejects non-positive/non-finite/bool rho & gravity; simulate_batch rejects invalid polars."""
    for bad_g in (-9.81, 0.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="gravity"):
            LightweightFlight6DoF(gravity=bad_g, device="cpu")
    for bad_rho in (-1.225, 0.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="rho"):
            LightweightFlight6DoF(rho=bad_rho, device="cpu")

    cand, pol, _ = _build_real_vlm_candidate()
    mass = cand.geometry.mass_kg
    sim = LightweightFlight6DoF(device="cpu")

    bad_polars = [
        replace(pol, valid=False),
        replace(pol, cl_max=0.0),
        replace(pol, cl_max=-0.5),
        replace(pol, stall_alpha_deg=0.0),
        replace(pol, stall_alpha_deg=-5.0),
        replace(pol, cd0_lam=float("nan")),
        replace(pol, cd0_lam=-0.5),
        replace(pol, cd0_re_form=-0.1),
        replace(pol, cd0_const=float("inf")),
    ]
    for bp in bad_polars:
        res = sim.simulate(bp, mass_kg=mass, launch_speed_mps=8.0)
        assert res.status == "invalid_input"
        assert res.distance_m == 0.0
        assert res.crashed and res.diverged


def test_t1b_rescaled_aeroelastic_and_perturbation_cd0_affect_6dof_distance() -> None:
    """Real VLM polar: 6 m/s cd0 > 8 m/s cd0; flex delta and +20% drag strictly cut 6DoF distance."""
    cand, pol8, _ = _build_real_vlm_candidate()
    assert pol8.cd0_lam is not None and pol8.cd0_re_form is not None and pol8.cd0_const is not None
    mass = cand.geometry.mass_kg
    sim = LightweightFlight6DoF(device="cpu")

    pol6 = pol8.with_speed_rescaled_cd0(6.0)
    assert pol6.cd0 > pol8.cd0
    assert math.isclose(pol6.cd0, pol6.cd0_lam + pol6.cd0_re_form + pol6.cd0_const, rel_tol=1e-12)

    base = sim.simulate(pol8, mass_kg=mass, launch_speed_mps=8.0)
    flex = sim.simulate(pol8.with_cd0_delta(0.002), mass_kg=mass, launch_speed_mps=8.0)
    pert = sim.simulate(pol8.with_cd0_scale(1.20), mass_kg=mass, launch_speed_mps=8.0)

    assert base.distance_m > 1.0
    assert flex.distance_m < base.distance_m
    assert pert.distance_m < base.distance_m


def test_t2_c99_matches_python_scalar_and_vectorized_all_modes() -> None:
    """C99 kernel must match Python scalar and vectorized paths across nominal, VLM+pert, flex, Dryden gust, and n_sub>1."""
    from milcy.aero._flight_6dof_c99 import is_c99_available

    assert is_c99_available()
    cand, pol, _ = _build_real_vlm_candidate()
    mass = cand.geometry.mass_kg

    sim_c99 = LightweightFlight6DoF(device="cpu")
    sim_sca = LightweightFlight6DoF(device="cpu")
    sim_sca._USE_C99_ACCELERATOR = False
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    pol_pert = pol.with_cd0_scale(1.20)
    pol_flex = replace(pol.with_cd0_delta(0.004), dihedral_deg=pol.dihedral_deg + 4.0, induced_k=pol.induced_k * 1.05)
    pol_stiff = replace(pol, cm_q=-6.0, cl_p=-4.0)

    polars = [pol, pol_pert, pol_flex, pol, pol_stiff]
    masses = [mass, mass, mass, mass, mass]
    speeds = [8.0, 8.0, 10.0, 8.5, 12.0]
    pitches = [0.0, 2.0, 0.0, 4.0, 15.0]
    rolls = [0.0, 3.0, -2.0, 1.5, 5.0]
    winds = [(0.0, 0.0, 0.0), (0.5, 0.0, -0.3), (0.0, 0.0, 0.0), (-0.4, 0.1, 0.2), (0.0, 0.0, 0.0)]
    gusts = [0.0, 0.0, 0.0, 0.45, 0.2]
    seeds = [42, 43, 44, 77, 99]
    inertias = [None, None, None, None, (2.0e-6, 3.0e-6, 2.5e-6)]
    prods = [None, None, None, None, (3.0e-7, -2.0e-7, 1.5e-7)]

    res_c99 = sim_c99.simulate_batch(
        polars, masses, speeds,
        launch_pitches_deg=pitches, launch_rolls_deg=rolls,
        winds_mps=winds, gust_intensities=gusts, seeds=seeds,
        inertias_kg_m2=inertias, inertia_products_kg_m2=prods,
    )
    res_sca = sim_sca.simulate_batch(
        polars, masses, speeds,
        launch_pitches_deg=pitches, launch_rolls_deg=rolls,
        winds_mps=winds, gust_intensities=gusts, seeds=seeds,
        inertias_kg_m2=inertias, inertia_products_kg_m2=prods,
    )
    res_vec = sim_vec.simulate_batch(
        polars, masses, speeds,
        launch_pitches_deg=pitches, launch_rolls_deg=rolls,
        winds_mps=winds, gust_intensities=gusts, seeds=seeds,
        inertias_kg_m2=inertias, inertia_products_kg_m2=prods,
    )

    for r_c, r_s, r_v in zip(res_c99, res_sca, res_vec):
        assert r_c.status == r_s.status == r_v.status
        assert math.isclose(r_c.distance_m, r_s.distance_m, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(r_c.distance_m, r_v.distance_m, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(r_c.flight_time_s, r_s.flight_time_s, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(r_c.max_altitude_m, r_s.max_altitude_m, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(r_c.max_abs_roll_deg, r_s.max_abs_roll_deg, rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(r_c.stability, r_s.stability, rel_tol=1e-11, abs_tol=1e-11)


def test_t2_c99_vacuum_energy_conservation_and_extreme_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """C99 preserves vacuum ballistic energy (< 1e-11), handles NaN/Inf/extreme inputs, and falls back cleanly."""
    from milcy.aero import _flight_6dof_c99

    cand, pol, _ = _build_real_vlm_candidate()
    mass = cand.geometry.mass_kg
    g_val = 9.80665
    sim_vac = LightweightFlight6DoF(rho=1.0e-14, gravity=g_val, device="cpu")
    # Launch straight up with vy0 = g * 0.5 so exact apex occurs at t = 0.5s (250 * 0.002s)
    vy0 = g_val * 0.5
    h0 = 1.5
    res_vac = sim_vac.simulate(pol, mass_kg=mass, launch_speed_mps=vy0, launch_pitch_deg=90.0, launch_altitude_m=h0, duration_s=0.6, dt=0.002)
    h_exact = h0 + 0.5 * vy0 * vy0 / g_val
    rel_err = abs(res_vac.max_altitude_m - h_exact) / h_exact
    assert rel_err < 1.0e-11

    # Extreme / NaN / Inf inputs match Python scalar path
    sim_c99 = LightweightFlight6DoF(device="cpu")
    sim_sca = LightweightFlight6DoF(device="cpu")
    sim_sca._USE_C99_ACCELERATOR = False

    for bad_pol, spd in (
        (replace(pol, cl_max=float("nan")), 8.0),
        (replace(pol, cd0=float("inf")), 8.0),
        (pol, 90.0),
    ):
        rc = sim_c99.simulate(bad_pol, mass_kg=mass, launch_speed_mps=spd, duration_s=1.0)
        rs = sim_sca.simulate(bad_pol, mass_kg=mass, launch_speed_mps=spd, duration_s=1.0)
        assert rc.status == rs.status
        assert rc.diverged == rs.diverged
        assert math.isclose(rc.distance_m, rs.distance_m, rel_tol=1e-11, abs_tol=1e-11)

    # Silent fallback when C99 kernel is unavailable
    r_direct = sim_c99.simulate(pol, mass_kg=mass, launch_speed_mps=8.0)
    monkeypatch.setattr(_flight_6dof_c99, "_get_c99_kernel", lambda: None)
    r_fallback = sim_c99.simulate(pol, mass_kg=mass, launch_speed_mps=8.0)
    assert r_direct.status == r_fallback.status
    assert math.isclose(r_direct.distance_m, r_fallback.distance_m, rel_tol=1e-11, abs_tol=1e-11)
