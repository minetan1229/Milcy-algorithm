"""Tests for Proposal B: corrected Eq. 27 added-mass inertia and dynamic-pressure quasi-static aeroelasticity."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import (
    LightweightFlight6DoF,
    compute_low_ar_added_mass_inertia,
    trace_6dof_trajectory,
)
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def _make_polar(**overrides: float) -> VLMPolar:
    base = dict(
        cl0=0.08,
        cl_alpha=2.8,
        cd0=0.045,
        induced_k=0.22,
        cm0=0.03,
        cm_alpha=-0.35,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        ref_area_m2=0.025,
        ref_chord_m=0.24,
        ref_span_m=0.14,
        static_margin_norm=0.12,
        dihedral_deg=6.0,
        cl_beta=-0.06,
        cn_beta=0.05,
        cy_beta=-0.25,
        cl_roll0=0.04,
        cn_yaw0=-0.02,
        polhamus_kv=1.0,
        cm_q=-0.8,
        cl_p=-0.4,
        cn_r=-0.2,
        cm_alpha_dot=-0.25,
        panel_count=32,
        valid=True,
    )
    base.update(overrides)
    return VLMPolar(**base)


def test_eq27_added_mass_slender_and_2d_limits_and_monotonicity() -> None:
    rho = 1.225
    area = 0.025

    b_slender = math.sqrt(0.05 * area)
    c_slender = area / b_slender
    m_s, ixx_s, izz_s = compute_low_ar_added_mass_inertia(rho, area, 0.30, b_slender)
    assert math.isclose(m_s, 0.25 * math.pi * rho * b_slender * b_slender * c_slender, rel_tol=5.0e-3)
    assert math.isclose(ixx_s, (math.pi / 128.0) * rho * area * (b_slender ** 3), rel_tol=5.0e-3)
    assert izz_s > 0.0

    b_2d = math.sqrt(50.0 * area)
    c_2d = area / b_2d
    m_2d, ixx_2d, izz_2d = compute_low_ar_added_mass_inertia(rho, area, 0.30, b_2d)
    assert math.isclose(m_2d, 0.25 * math.pi * rho * area * c_2d, rel_tol=5.0e-3)
    assert math.isclose(ixx_2d, (math.pi / 48.0) * rho * area * (b_2d ** 2) * c_2d, rel_tol=5.0e-3)
    assert math.isclose(izz_2d, (math.pi / 64.0) * rho * area * (c_2d ** 3), rel_tol=5.0e-3)

    prev_ixx = 0.0
    for ar in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        b = math.sqrt(ar * area)
        _, ixx, _ = compute_low_ar_added_mass_inertia(rho, area, 0.28, b)
        assert ixx > prev_ixx
        prev_ixx = ixx

    r_short = compute_low_ar_added_mass_inertia(rho, area, 0.18, 0.14)
    r_long = compute_low_ar_added_mass_inertia(rho, area, 0.30, 0.14)
    assert r_short == r_long


def test_dynamic_flex_c99_python_scalar_vectorized_and_tracer_parity() -> None:
    polar = _make_polar()
    inertia = (1.2e-5, 2.5e-5, 2.0e-5)
    products = (1.5e-6, -1.0e-6, 1.2e-6)
    flex_p = (10.0, 0.002, -0.25, 0.15)
    kwargs = dict(
        polars=[polar],
        masses_kg=[0.005],
        launch_speeds_mps=[9.5],
        launch_pitches_deg=[5.0],
        launch_altitudes_m=[1.5],
        inertias_kg_m2=[inertia],
        inertia_products_kg_m2=[products],
        dynamic_flex_params=[flex_p],
        duration_s=2.0,
        dt=0.002,
    )

    sim_c99 = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    res_c99 = sim_c99.simulate_batch(**kwargs)[0]  # type: ignore[arg-type]

    res_single = sim_c99.simulate(
        polar=polar,
        mass_kg=0.005,
        launch_speed_mps=9.5,
        launch_pitch_deg=5.0,
        launch_altitude_m=1.5,
        inertia_kg_m2=inertia,
        inertia_products_kg_m2=products,
        dynamic_flex_param=flex_p,
        duration_s=2.0,
        dt=0.002,
    )
    assert res_single.distance_m == res_c99.distance_m
    assert res_single.flight_time_s == res_c99.flight_time_s

    sim_py = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_py._USE_C99_KERNEL = False
    res_py = sim_py.simulate_batch(**kwargs)[0]  # type: ignore[arg-type]

    sim_vec = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
    res_vec = sim_vec.simulate_batch(**kwargs)[0]  # type: ignore[arg-type]

    sim_rigid = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    kwargs_rigid = dict(kwargs)
    kwargs_rigid["dynamic_flex_params"] = None
    res_rigid = sim_rigid.simulate_batch(**kwargs_rigid)[0]  # type: ignore[arg-type]

    assert res_c99.status != "invalid_input"
    assert math.isclose(res_c99.distance_m, res_py.distance_m, rel_tol=1.0e-9, abs_tol=1.0e-9)
    assert math.isclose(res_c99.distance_m, res_vec.distance_m, rel_tol=1.0e-9, abs_tol=1.0e-9)
    assert math.isclose(res_c99.flight_time_s, res_vec.flight_time_s, rel_tol=1.0e-9, abs_tol=1.0e-9)
    assert not math.isclose(res_c99.distance_m, res_rigid.distance_m, rel_tol=1.0e-4)

    sim_no_am = LightweightFlight6DoF(device="cpu", enable_added_mass=False)
    res_no_am = sim_no_am.simulate_batch(**kwargs)[0]  # type: ignore[arg-type]
    xs_tr, _, t_tr = trace_6dof_trajectory(
        polar=polar,
        mass_kg=0.005,
        launch_speed_mps=9.5,
        launch_pitch_deg=5.0,
        launch_altitude_m=1.5,
        inertia_kg_m2=inertia,
        inertia_products_kg_m2=products,
        duration_s=2.0,
        dt=0.002,
        dynamic_flex_param=flex_p,
    )
    assert math.isclose(float(xs_tr[-1]), res_no_am.distance_m, rel_tol=1.0e-9, abs_tol=1.0e-9)
    assert math.isclose(t_tr, res_no_am.flight_time_s, rel_tol=1.0e-9, abs_tol=1.0e-9)


def test_dynamic_flex_vectorized_compaction_mixed_batch_parity() -> None:
    polar = _make_polar()
    flex_a = (10.0, 0.002, -0.25, 0.15)
    flex_b = (8.0, 0.0015, -0.15, 0.10)
    kwargs = dict(
        polars=[polar] * 6,
        masses_kg=[0.005] * 6,
        launch_speeds_mps=[5.0, 6.0, 7.0, 9.5, 10.0, 11.0],
        launch_pitches_deg=[-15.0, -10.0, -5.0, 5.0, 8.0, 10.0],
        launch_altitudes_m=[0.2, 0.3, 0.4, 2.0, 2.5, 3.0],
        dynamic_flex_params=[flex_a, None, flex_b, flex_a, None, flex_b],
        duration_s=2.0,
        dt=0.002,
    )

    sim_c99 = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    res_c99 = sim_c99.simulate_batch(**kwargs)  # type: ignore[arg-type]

    sim_vec = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
    res_vec = sim_vec.simulate_batch(**kwargs)  # type: ignore[arg-type]

    for i in range(6):
        assert res_c99[i].status == res_vec[i].status
        assert math.isclose(res_c99[i].distance_m, res_vec[i].distance_m, rel_tol=1.0e-9, abs_tol=1.0e-9)
        assert math.isclose(res_c99[i].flight_time_s, res_vec[i].flight_time_s, rel_tol=1.0e-9, abs_tol=1.0e-9)


def test_dynamic_flex_invalid_inputs_rejected() -> None:
    sim = LightweightFlight6DoF(device="cpu")
    polar = _make_polar()
    bad_cases: list[Any] = [
        (0.0, 0.002, -0.1, 0.1),
        (-5.0, 0.002, -0.1, 0.1),
        (1.0e-200, 0.002, -0.1, 0.1),
        (10.0, -0.001, -0.1, 0.1),
        (10.0, 0.002, -0.1, -0.05),
        (10.0, float("nan"), -0.1, 0.1),
        (True, 0.002, -0.1, 0.1),
        (10.0, 0.002, -0.1),
        10.0,
    ]
    for bad in bad_cases:
        res = sim.simulate_batch(
            [polar],
            [0.005],
            [8.0],
            dynamic_flex_params=[bad],
            duration_s=0.5,
            dt=0.002,
        )[0]
        assert res.status == "invalid_input"

        with pytest.raises(ValueError, match="Invalid dynamic_flex_param"):
            trace_6dof_trajectory(
                polar=polar,
                mass_kg=0.005,
                launch_speed_mps=8.0,
                launch_pitch_deg=5.0,
                launch_altitude_m=1.5,
                inertia_kg_m2=(1.2e-5, 2.5e-5, 2.0e-5),
                duration_s=0.2,
                dt=0.002,
                dynamic_flex_param=bad,
            )


def test_benchmark_dynamic_aeroelastic_flex_and_added_mass_optin() -> None:
    adapter = OrigamiAdapter()
    cand_v1 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="propb-v1", include_macro=False)
    cand_v1_explicit = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="propb-v1e", include_macro=False)
    cand_dyn = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="propb-dyn", include_macro=False)
    cand_both = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="propb-both", include_macro=False)

    bench_def = DeterministicFlightBenchmark(device="cpu")
    bench_off = DeterministicFlightBenchmark(device="cpu", dynamic_aeroelastic_flex=False, enable_added_mass=False)
    bench_dyn = DeterministicFlightBenchmark(device="cpu", dynamic_aeroelastic_flex=True, enable_added_mass=False)
    bench_both = DeterministicFlightBenchmark(device="cpu", dynamic_aeroelastic_flex=True, enable_added_mass=True)

    injected_am = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    bench_inherit = DeterministicFlightBenchmark(device="cpu", flight_sim=injected_am)
    assert bench_inherit.enable_added_mass is True
    with pytest.raises(ValueError, match="Conflicting enable_added_mass"):
        DeterministicFlightBenchmark(device="cpu", flight_sim=injected_am, enable_added_mass=False)

    r_def = bench_def.evaluate_batch([cand_v1])[0]
    r_off = bench_off.evaluate_batch([cand_v1_explicit])[0]
    r_dyn = bench_dyn.evaluate_batch([cand_dyn])[0]
    r_both = bench_both.evaluate_batch([cand_both])[0]

    assert r_def.valid and r_off.valid and r_dyn.valid and r_both.valid
    assert r_def.composite_score == r_off.composite_score
    assert r_def.low_speed.distance_m == r_off.low_speed.distance_m
    assert r_def.mid_speed.distance_m == r_off.mid_speed.distance_m

    assert not math.isclose(r_dyn.low_speed.distance_m, r_def.low_speed.distance_m, rel_tol=1.0e-5)
    assert not math.isclose(r_dyn.mid_speed.distance_m, r_def.mid_speed.distance_m, rel_tol=1.0e-5)
    assert np.isfinite(r_both.composite_score) and r_both.composite_score > 0.0
    assert not math.isclose(r_both.mid_speed.distance_m, r_dyn.mid_speed.distance_m, rel_tol=1.0e-4)


def test_benchmark_high_fidelity_respects_dynamic_aeroelastic_flex() -> None:
    adapter = OrigamiAdapter()
    cand_static = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="propb-hf-static", include_macro=False)
    cand_dyn = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="propb-hf-dyn", include_macro=False)

    bench_static = DeterministicFlightBenchmark(device="cpu", dynamic_aeroelastic_flex=False, enable_added_mass=False)
    bench_dyn = DeterministicFlightBenchmark(device="cpu", dynamic_aeroelastic_flex=True, enable_added_mass=False)

    r_static = bench_static.evaluate_high_fidelity(cand_static)
    r_dyn = bench_dyn.evaluate_high_fidelity(cand_dyn)

    assert r_static.valid and r_dyn.valid
    assert not math.isclose(r_dyn.low_speed.distance_m, r_static.low_speed.distance_m, rel_tol=1.0e-5)
    assert not math.isclose(r_dyn.mid_speed.distance_m, r_static.mid_speed.distance_m, rel_tol=1.0e-5)


def test_parse_dynamic_flex_param_rejects_0d_ndarray_and_overflow() -> None:
    from milcy.aero.flight_6dof import _parse_dynamic_flex_param

    assert _parse_dynamic_flex_param(np.array(10.0)) is None
    assert _parse_dynamic_flex_param((10**400, 0.002, -0.1, 0.1)) is None


def test_benchmark_omits_dynamic_flex_kwarg_when_disabled(monkeypatch) -> None:
    bench = DeterministicFlightBenchmark(device="cpu", dynamic_aeroelastic_flex=False)
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="flex-off", include_macro=False)
    calls = []
    original = bench.sim.simulate_batch

    def capture(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(bench.sim, "simulate_batch", capture)
    bench.evaluate_batch([cand])
    bench.evaluate_high_fidelity(cand)
    assert len(calls) >= 2
    assert all("dynamic_flex_params" not in kw for kw in calls)
