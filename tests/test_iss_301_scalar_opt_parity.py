"""Regression tests for ISS-301: CPU scalar 6-DoF strict-dominance optimization parity & guards."""

from __future__ import annotations

import math
import time
from dataclasses import replace

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def _make_test_polar():
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="iss301-parity")
    assert cand.geometry is not None
    polar = DeterministicFlightBenchmark(duration_s=2.0, device="cpu").build_polar(cand, speed_mps=8.0, n_span=10, n_chord=5)
    return cand.geometry, polar


def test_scalar_vs_vectorized_parity_including_polhamus_vortex_and_high_pitch_stall() -> None:
    """Inlined attached aero + orthogonal unit-basis optimization must match vectorized path <= 1e-12."""
    geom, base_polar = _make_test_polar()
    pol_vortex = replace(base_polar, polhamus_kv=1.8, polhamus_cm_coeff=0.10)
    polars = [base_polar, pol_vortex, pol_vortex]
    masses = [geom.mass_kg] * 3
    speeds = [6.0, 9.0, 10.0]
    pitches = [0.0, 18.0, -5.0]
    rolls = [0.0, 4.0, -6.0]

    sim_scl = LightweightFlight6DoF(device="cpu")
    sim_scl._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    res_scl = sim_scl.simulate_batch(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=speeds,
        launch_pitches_deg=pitches,
        launch_rolls_deg=rolls,
        duration_s=2.0,
        dt=0.002,
        inertias_kg_m2=[geom.inertia_kg_m2] * 3,
        inertia_products_kg_m2=[geom.inertia_products_kg_m2] * 3,
    )
    res_vec = sim_vec.simulate_batch(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=speeds,
        launch_pitches_deg=pitches,
        launch_rolls_deg=rolls,
        duration_s=2.0,
        dt=0.002,
        inertias_kg_m2=[geom.inertia_kg_m2] * 3,
        inertia_products_kg_m2=[geom.inertia_products_kg_m2] * 3,
    )

    for rs, rv in zip(res_scl, res_vec):
        assert rs.status == rv.status
        assert math.isclose(rs.distance_m, rv.distance_m, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(rs.flight_time_s, rv.flight_time_s, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(rs.max_ld_ratio, rv.max_ld_ratio, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(rs.max_abs_roll_deg, rv.max_abs_roll_deg, rel_tol=0.0, abs_tol=1.0e-11)


def test_scalar_vs_vectorized_parity_under_mixed_dryden_turbulence() -> None:
    """Lazy per-trajectory noise conversion must preserve <= 1e-12 parity for mixed gust/calm batches."""
    geom, polar = _make_test_polar()
    polars = [polar] * 4
    masses = [geom.mass_kg] * 4
    winds = [(-1.0, 0.2, 0.8), (0.0, 0.0, 0.0), (1.0, -0.2, -0.7), (0.0, 0.0, 0.0)]
    gusts = [0.7, 0.0, 0.5, 0.0]
    seeds = [42, 43, 44, 45]

    sim_scl = LightweightFlight6DoF(device="cpu")
    sim_scl._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    res_scl = sim_scl.simulate_batch(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=[8.0] * 4,
        winds_mps=winds,
        gust_intensities=gusts,
        seeds=seeds,
        duration_s=1.5,
        dt=0.002,
    )
    res_vec = sim_vec.simulate_batch(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=[8.0] * 4,
        winds_mps=winds,
        gust_intensities=gusts,
        seeds=seeds,
        duration_s=1.5,
        dt=0.002,
    )

    for rs, rv in zip(res_scl, res_vec):
        assert rs.status == rv.status
        assert math.isclose(rs.distance_m, rv.distance_m, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(rs.flight_time_s, rv.flight_time_s, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(rs.max_ld_ratio, rv.max_ld_ratio, rel_tol=0.0, abs_tol=1.0e-12)


def test_scalar_nan_and_inf_guards_match_vectorized_without_silent_swallowing() -> None:
    """Explicit NaN/+inf guards on lam_dt_coeff and state finiteness must mark non-finite trajectories diverged."""
    geom, polar = _make_test_polar()
    polars = [
        replace(polar, cm_alpha=float("nan")),
        replace(polar, cm_alpha=float("inf")),
        replace(polar, cl_max=float("nan")),
        polar,
    ]
    masses = [geom.mass_kg] * 4

    sim_scl = LightweightFlight6DoF(device="cpu")
    sim_scl._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    res_scl = sim_scl.simulate_batch(polars=polars, masses_kg=masses, launch_speeds_mps=[8.0] * 4, duration_s=0.1, dt=0.002)
    res_vec = sim_vec.simulate_batch(polars=polars, masses_kg=masses, launch_speeds_mps=[8.0] * 4, duration_s=0.1, dt=0.002)

    assert [r.status for r in res_scl] == [r.status for r in res_vec] == ["diverged", "diverged", "diverged", "timeout"]


def test_scalar_fastpath_outperforms_vectorized_cpu_batch() -> None:
    """Optimized CPU scalar fastpath must remain strictly faster than vectorized NumPy batch for B=16."""
    geom, polar = _make_test_polar()
    polars = [polar] * 16
    masses = [geom.mass_kg] * 16
    speeds = [8.0] * 16

    sim_scl = LightweightFlight6DoF(device="cpu")
    sim_scl._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    t0 = time.perf_counter()
    sim_scl.simulate_batch(polars=polars, masses_kg=masses, launch_speeds_mps=speeds, duration_s=1.0, dt=0.002)
    t_scl = time.perf_counter() - t0

    t0 = time.perf_counter()
    sim_vec.simulate_batch(polars=polars, masses_kg=masses, launch_speeds_mps=speeds, duration_s=1.0, dt=0.002)
    t_vec = time.perf_counter() - t0

    assert t_scl < t_vec
