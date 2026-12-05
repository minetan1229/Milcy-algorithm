"""Regression tests for ISS-704 (TD-03): C99 ctypes 6-DoF RK4 accelerator,
three-way IEEE-754 equivalence (<= 1e-12), pure-Python auto-fallback, and >= 5x speedup.
"""

from __future__ import annotations

import time
import warnings

import pytest

import milcy.aero._native_6dof as native_mod
from milcy.aero.benchmark import DeterministicFlightBenchmark, _summary_to_metric
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss704_c99_matches_python_scalar_and_numpy_vector_within_1e12() -> None:
    """C99 native path matches pure-Python scalar and NumPy vectorized paths (<= 1e-12) across all regimes."""
    assert native_mod.is_native_6dof_available()

    adapter = OrigamiAdapter()
    bm = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=100.0), candidate_id="iss704-eq")
    assert cand.geometry is not None
    p_norm = bm.build_polar(cand, speed_mps=8.0)

    p_stiff = VLMPolar(
        cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5,
        cm_q=-1.2, cl_p=-0.6, cn_r=-0.3, cm_alpha_dot=-0.4,
    )
    p_low_damp = VLMPolar(
        cl0=0.04, cl_alpha=2.8, cm0=0.02, cm_alpha=-0.25, cd0=0.035, induced_k=0.35,
        cl_max=1.1, stall_alpha_deg=18.0, panel_count=32, ref_area_m2=0.028,
        ref_chord_m=0.18, ref_span_m=0.18, static_margin_norm=0.4,
        cm_q=-0.4, cl_p=-0.05, cn_r=-0.04, cm_alpha_dot=-0.1,
    )
    p_nan = VLMPolar(
        cl0=float("nan"), cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5,
    )

    m0 = cand.geometry.mass_kg
    in0 = cand.geometry.inertia_kg_m2
    assert in0 is not None

    base_kwargs = dict(
        polars=[p_norm, p_norm, p_norm, p_norm, p_stiff, p_low_damp, p_nan, p_norm, p_norm],
        masses_kg=[m0, m0, m0, m0, 0.001, m0, m0, m0, m0],
        launch_speeds_mps=[8.0, 10.0, 6.0, 9.0, 15.0, 8.0, 8.0, 95.0, 8.0],
        launch_pitches_deg=[0.0, 38.0, -4.0, 5.0, 5.0, 2.0, 0.0, 0.0, 85.0],
        launch_rolls_deg=[0.0, 12.0, 0.0, -8.0, 10.0, 15.0, 0.0, 0.0, 0.0],
        launch_altitudes_m=[1.5, 1.5, 0.08, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
        winds_mps=[
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.5, 0.1, -0.4),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ],
        gust_intensities=[0.0, 0.0, 0.0, 0.45, 0.0, 0.0, 0.0, 0.0, 0.0],
        seeds=[42, 43, 44, 45, 46, 47, 48, 49, 50],
        inertias_kg_m2=[in0, in0, in0, in0, (1.0e-7, 3.0e-7, 2.0e-7), in0, in0, in0, in0],
        duration_s=0.4,
        dt=0.002,
    )

    sim_c99 = LightweightFlight6DoF(device="cpu", use_native=True)
    sim_py = LightweightFlight6DoF(device="cpu", use_native=False)
    sim_vec = LightweightFlight6DoF(device="cpu", use_native=False)
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    fields = (
        "flight_time_s",
        "distance_m",
        "max_altitude_m",
        "max_ld_ratio",
        "steady_glide_fraction",
        "stability",
        "max_abs_roll_deg",
        "ground_skim_fraction",
        "landing_vy_mps",
    )

    for ge_enabled in (True, False):
        res_c99 = sim_c99.simulate_batch(**base_kwargs, enable_ground_effect=ge_enabled)  # type: ignore[arg-type]
        res_py = sim_py.simulate_batch(**base_kwargs, enable_ground_effect=ge_enabled)  # type: ignore[arg-type]
        res_vec = sim_vec.simulate_batch(**base_kwargs, enable_ground_effect=ge_enabled)  # type: ignore[arg-type]

        for idx, (c_r, p_r, v_r) in enumerate(zip(res_c99, res_py, res_vec)):
            assert c_r.status == p_r.status == v_r.status
            assert c_r.landed == p_r.landed == v_r.landed
            assert c_r.crashed == p_r.crashed == v_r.crashed
            assert c_r.diverged == p_r.diverged == v_r.diverged
            for fld in fields:
                assert abs(getattr(c_r, fld) - getattr(p_r, fld)) <= 1.0e-12, f"GE={ge_enabled} idx={idx} C99 vs Py {fld}"
                assert abs(getattr(c_r, fld) - getattr(v_r, fld)) <= 1.0e-12, f"GE={ge_enabled} idx={idx} C99 vs Vec {fld}"
            spd = base_kwargs["launch_speeds_mps"][idx]
            sc_c = _summary_to_metric(spd, c_r).deterministic_score
            sc_p = _summary_to_metric(spd, p_r).deterministic_score
            sc_v = _summary_to_metric(spd, v_r).deterministic_score
            assert abs(sc_c - sc_p) <= 1.0e-12
            assert abs(sc_c - sc_v) <= 1.0e-12


def test_iss704_env_disable_and_simulated_compile_failure_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """MILCY_DISABLE_NATIVE_6DOF=1 and simulated compiler failure silently fall back to pure Python."""
    adapter = OrigamiAdapter()
    bm = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=100.0), candidate_id="iss704-fb")
    assert cand.geometry is not None
    polar = bm.build_polar(cand, speed_mps=8.0)

    sim = LightweightFlight6DoF(device="cpu", use_native=True)
    ref = sim.simulate(polar, mass_kg=cand.geometry.mass_kg, launch_speed_mps=8.0, duration_s=1.0)

    # 1. Environment variable override
    monkeypatch.setenv("MILCY_DISABLE_NATIVE_6DOF", "1")
    assert native_mod.load_native_6dof_lib() is None
    with warnings.catch_warnings(record=True) as w_env:
        warnings.simplefilter("always")
        res_env = sim.simulate(polar, mass_kg=cand.geometry.mass_kg, launch_speed_mps=8.0, duration_s=1.0)
    assert len(w_env) == 0
    assert abs(res_env.distance_m - ref.distance_m) <= 1.0e-12
    monkeypatch.delenv("MILCY_DISABLE_NATIVE_6DOF", raising=False)

    # 2. Simulated compiler/load failure
    native_mod.reset_native_6dof_cache()
    monkeypatch.setattr(native_mod, "_compile_and_load", lambda _src, _name: None)
    try:
        assert native_mod.load_native_6dof_lib() is None
        with warnings.catch_warnings(record=True) as w_fail:
            warnings.simplefilter("always")
            res_fb = sim.simulate(polar, mass_kg=cand.geometry.mass_kg, launch_speed_mps=8.0, duration_s=1.0)
        assert len(w_fail) == 0
        assert abs(res_fb.distance_m - ref.distance_m) <= 1.0e-12
    finally:
        monkeypatch.undo()
        native_mod.reset_native_6dof_cache()


def test_iss704_c99_speedup_exceeds_5x_over_python_scalar() -> None:
    """C99 native 6-DoF integrator delivers >= 5.0x speedup over pure-Python scalar fastpath."""
    assert native_mod.is_native_6dof_available()

    adapter = OrigamiAdapter()
    bm = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=100.0), candidate_id="iss704-spd")
    assert cand.geometry is not None
    polar = bm.build_polar(cand, speed_mps=8.0)
    m = cand.geometry.mass_kg
    iner = cand.geometry.inertia_kg_m2

    n_traj = 16
    kw = dict(
        polars=[polar] * n_traj,
        masses_kg=[m] * n_traj,
        launch_speeds_mps=[6.0 + (i % 5) for i in range(n_traj)],
        launch_pitches_deg=[-2.0 + (i % 5) for i in range(n_traj)],
        launch_rolls_deg=[float((i % 3) - 1) * 4.0 for i in range(n_traj)],
        launch_altitudes_m=[1.5] * n_traj,
        winds_mps=[(-0.5, 0.0, 0.3) if i % 2 else (0.0, 0.0, 0.0) for i in range(n_traj)],
        gust_intensities=[0.4 if i % 2 else 0.0 for i in range(n_traj)],
        seeds=[200 + i for i in range(n_traj)],
        inertias_kg_m2=[iner] * n_traj,
        duration_s=4.0,
        dt=0.002,
    )

    sim_c99 = LightweightFlight6DoF(device="cpu", use_native=True)
    sim_py = LightweightFlight6DoF(device="cpu", use_native=False)

    # Warm up native library load
    sim_c99.simulate(polar, mass_kg=m, launch_speed_mps=8.0, duration_s=0.1)

    t0 = time.perf_counter()
    res_py = sim_py.simulate_batch(**kw)  # type: ignore[arg-type]
    t_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_c99 = sim_c99.simulate_batch(**kw)  # type: ignore[arg-type]
    t_c99 = time.perf_counter() - t0

    speedup = t_py / max(t_c99, 1.0e-9)
    assert speedup >= 5.0, f"Expected >= 5.0x speedup, got {speedup:.2f}x (py={t_py:.3f}s, c99={t_c99:.3f}s)"
    for a, b in zip(res_c99, res_py):
        assert abs(a.distance_m - b.distance_m) <= 1.0e-12
