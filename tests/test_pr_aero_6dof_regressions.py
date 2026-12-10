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
