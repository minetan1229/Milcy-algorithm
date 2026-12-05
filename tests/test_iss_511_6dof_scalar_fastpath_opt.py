"""Regression tests for ISS-511: 6DoF CPU scalar fastpath optimization (early dispatch,
hoisted lam_rate_dt, inlined attached aero, CSE) with strict scalar-vs-vector equivalence (<= 1e-12).
"""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss511_scalar_fastpath_matches_vectorized_path_zero_gust_and_dryden() -> None:
    """Optimized CPU scalar fastpath must match vectorized NumPy path within <= 1e-12 for calm and Dryden flights."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss511-eq")
    pol = bench.build_polar(cand, speed_mps=8.0)
    geom = cand.geometry
    assert geom is not None

    sim_scalar = LightweightFlight6DoF(device="cpu")
    sim_vector = LightweightFlight6DoF(device="cpu")
    sim_vector._SCALAR_FASTPATH_MAX_BATCH = 0  # Force vectorized path

    # Mix calm (gust=0.0) and Dryden (gust=0.35, 0.80) trajectories in the same batch
    B = 4
    gusts = [0.0, 0.35, 0.0, 0.80]
    winds = [(0.0, 0.0, 0.0), (-1.2, 0.2, 0.8), (0.5, 0.0, -0.5), (1.0, -0.2, -1.0)]
    seeds = [101, 202, 303, 404]

    res_s = sim_scalar.simulate_batch(
        polars=[pol] * B,
        masses_kg=[geom.mass_kg] * B,
        launch_speeds_mps=[8.0, 8.5, 10.0, 9.0],
        launch_pitches_deg=[0.0, 2.0, -2.0, 10.0],
        launch_rolls_deg=[0.0, 3.0, -3.0, 5.0],
        launch_altitudes_m=[1.5] * B,
        duration_s=3.0,
        dt=0.002,
        winds_mps=winds,
        gust_intensities=gusts,
        seeds=seeds,
        inertias_kg_m2=[geom.inertia_kg_m2] * B,
        inertia_products_kg_m2=[geom.inertia_products_kg_m2] * B,
    )
    res_v = sim_vector.simulate_batch(
        polars=[pol] * B,
        masses_kg=[geom.mass_kg] * B,
        launch_speeds_mps=[8.0, 8.5, 10.0, 9.0],
        launch_pitches_deg=[0.0, 2.0, -2.0, 10.0],
        launch_rolls_deg=[0.0, 3.0, -3.0, 5.0],
        launch_altitudes_m=[1.5] * B,
        duration_s=3.0,
        dt=0.002,
        winds_mps=winds,
        gust_intensities=gusts,
        seeds=seeds,
        inertias_kg_m2=[geom.inertia_kg_m2] * B,
        inertia_products_kg_m2=[geom.inertia_products_kg_m2] * B,
    )
    for i, (rs, rv) in enumerate(zip(res_s, res_v)):
        assert rs.status == rv.status, f"idx={i} status mismatch: {rs.status} vs {rv.status}"
        assert abs(rs.flight_time_s - rv.flight_time_s) <= 1.0e-12
        assert abs(rs.distance_m - rv.distance_m) <= 1.0e-12
        assert abs(rs.max_altitude_m - rv.max_altitude_m) <= 1.0e-12
        assert abs(rs.max_ld_ratio - rv.max_ld_ratio) <= 1.0e-12
        assert abs(rs.steady_glide_fraction - rv.steady_glide_fraction) <= 1.0e-12
        assert abs(rs.stability - rv.stability) <= 1.0e-12
        assert abs(rs.max_abs_roll_deg - rv.max_abs_roll_deg) <= 1.0e-12


def test_iss511_scalar_fastpath_preserves_batch_invariance_with_mixed_gusts() -> None:
    """Trajectory i with gust=0.35 must produce identical results whether paired with calm or gusty siblings."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss511-inv")
    pol = bench.build_polar(cand, speed_mps=8.0)
    geom = cand.geometry
    assert geom is not None
    sim = LightweightFlight6DoF(device="cpu")

    r_solo = sim.simulate(
        pol, geom.mass_kg, 8.0, duration_s=3.0, dt=0.002, gust_intensity=0.35, seed=777,
        inertia_kg_m2=geom.inertia_kg_m2, inertia_products_kg_m2=geom.inertia_products_kg_m2,
    )
    r_batch = sim.simulate_batch(
        polars=[pol, pol, pol],
        masses_kg=[geom.mass_kg] * 3,
        launch_speeds_mps=[8.0, 8.0, 8.0],
        duration_s=3.0,
        dt=0.002,
        gust_intensities=[0.0, 0.35, 0.9],
        seeds=[111, 777, 999],
        inertias_kg_m2=[geom.inertia_kg_m2] * 3,
        inertia_products_kg_m2=[geom.inertia_products_kg_m2] * 3,
    )[1]
    assert r_solo == r_batch
