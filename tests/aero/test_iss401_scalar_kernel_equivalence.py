"""Regression tests for ISS-401: CPU scalar RK4 optimization equivalence, NaN propagation, and parity."""

from __future__ import annotations

import math
from dataclasses import replace

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss401_scalar_matches_vectorized_nominal_gust_and_post_stall() -> None:
    """Optimized CPU scalar kernel must match vectorized path (< 1e-11m) across nominal, gust, and post-stall."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss401-eq", include_macro=False)
    assert cand.geometry is not None
    polar = bench.build_polar(cand, speed_mps=8.0)
    mass = cand.geometry.mass_kg

    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_sc._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    for pitch, gust in ((0.0, 0.0), (4.0, 0.35), (38.0, 0.0)):
        r_sc = sim_sc.simulate(
            polar, mass_kg=mass, launch_speed_mps=8.5, launch_pitch_deg=pitch, gust_intensity=gust, seed=77
        )
        r_vec = sim_vec.simulate(
            polar, mass_kg=mass, launch_speed_mps=8.5, launch_pitch_deg=pitch, gust_intensity=gust, seed=77
        )
        assert r_sc.status == r_vec.status
        assert math.isclose(r_sc.distance_m, r_vec.distance_m, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(r_sc.flight_time_s, r_vec.flight_time_s, rel_tol=1e-11, abs_tol=1e-11)


def test_iss401_post_stall_short_circuit_preserves_cl_max_nan_and_negative_parity() -> None:
    """Agent-PHY conditions A & B: cl_max=NaN at alpha>45deg must diverge; cl_max<0 matches vectorized."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss401-nan", include_macro=False)
    assert cand.geometry is not None
    polar = bench.build_polar(cand, speed_mps=8.0)
    mass = cand.geometry.mass_kg

    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_sc._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    p_nan = replace(polar, cl_max=float("nan"))
    s_nan = sim_sc.simulate(p_nan, mass_kg=mass, launch_speed_mps=8.0, launch_pitch_deg=50.0, duration_s=0.5)
    v_nan = sim_vec.simulate(p_nan, mass_kg=mass, launch_speed_mps=8.0, launch_pitch_deg=50.0, duration_s=0.5)
    assert s_nan.diverged and v_nan.diverged
    assert s_nan.status == v_nan.status == "invalid_input"
    assert s_nan.stability == v_nan.stability == 0.0

    p_neg = replace(polar, cl_max=-0.5)
    s_neg = sim_sc.simulate(p_neg, mass_kg=mass, launch_speed_mps=8.0, duration_s=2.0)
    v_neg = sim_vec.simulate(p_neg, mass_kg=mass, launch_speed_mps=8.0, duration_s=2.0)
    assert math.isclose(s_neg.distance_m, v_neg.distance_m, rel_tol=1e-11, abs_tol=1e-11)
