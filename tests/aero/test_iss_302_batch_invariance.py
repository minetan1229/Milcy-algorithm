"""Regression tests for ISS-302: per-trajectory RK4 n_sub batch invariance."""

from __future__ import annotations

import copy
from dataclasses import replace

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss302_simulate_vs_simulate_batch_mixed_stiffness_exact_invariance() -> None:
    """Mixing stiff/low-inertia trajectories in simulate_batch must not alter any trajectory."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss302-a")
    assert cand.geometry is not None
    polar = bench.build_polar(cand, speed_mps=8.0)
    sim = bench.sim

    cases = [
        (cand.geometry.mass_kg, 10.0, cand.geometry.inertia_kg_m2),
        (0.002, 15.0, (1.0e-7, 1.0e-6, 1.0e-6)),
        (0.004, 12.0, (4.0e-7, 4.0e-6, 4.0e-6)),
        (cand.geometry.mass_kg, 6.0, cand.geometry.inertia_kg_m2),
    ]
    solo = [
        sim.simulate(polar, mass_kg=m, launch_speed_mps=v, inertia_kg_m2=iner)
        for m, v, iner in cases
    ]
    batch_fwd = sim.simulate_batch(
        polars=[polar] * len(cases),
        masses_kg=[c[0] for c in cases],
        launch_speeds_mps=[c[1] for c in cases],
        inertias_kg_m2=[c[2] for c in cases],
    )
    batch_rev = list(
        reversed(
            sim.simulate_batch(
                polars=[polar] * len(cases),
                masses_kg=[c[0] for c in reversed(cases)],
                launch_speeds_mps=[c[1] for c in reversed(cases)],
                inertias_kg_m2=[c[2] for c in reversed(cases)],
            )
        )
    )

    for idx, s0 in enumerate(solo):
        for s_cmp in (batch_fwd[idx], batch_rev[idx]):
            assert s_cmp.status == s0.status
            assert s_cmp.flight_time_s == s0.flight_time_s
            assert abs(s_cmp.distance_m - s0.distance_m) <= 1.0e-12
            assert abs(s_cmp.max_ld_ratio - s0.max_ld_ratio) <= 1.0e-12
            assert abs(s_cmp.stability - s0.stability) <= 1.0e-12
            assert abs(s_cmp.max_altitude_m - s0.max_altitude_m) <= 1.0e-12


def test_iss302_benchmark_evaluate_candidate_vs_evaluate_batch_invariance() -> None:
    """evaluate_candidate(A) and evaluate_batch([A, stiff_B])[0] must yield identical metrics."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu")
    cand_a = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss302-bench-a")
    assert cand_a.geometry is not None

    cand_stiff = copy.deepcopy(cand_a)
    cand_stiff.candidate_id = "iss302-bench-stiff"
    assert cand_stiff.geometry is not None
    cand_stiff.geometry = replace(
        cand_stiff.geometry,
        inertia_kg_m2=(1.0e-7, 1.0e-6, 1.0e-6),
        inertia_products_kg_m2=(0.0, 0.0, 0.0),
    )

    r_single = bench.evaluate_candidate(cand_a)
    r_batch = bench.evaluate_batch([cand_a, cand_stiff])[0]

    assert r_batch.valid == r_single.valid
    assert abs(r_batch.composite_score - r_single.composite_score) <= 1.0e-12
    for m_b, m_s in ((r_batch.low_speed, r_single.low_speed), (r_batch.mid_speed, r_single.mid_speed)):
        assert abs(m_b.distance_m - m_s.distance_m) <= 1.0e-12
        assert abs(m_b.flight_time_s - m_s.flight_time_s) <= 1.0e-12
        assert abs(m_b.max_ld_ratio - m_s.max_ld_ratio) <= 1.0e-12
        assert abs(m_b.stability - m_s.stability) <= 1.0e-12
