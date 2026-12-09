"""Tests for lightweight 6-DoF RK4 trajectory integrator and deterministic benchmark."""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_lightweight_6dof_glides_and_lands_passively() -> None:
    polar = VLMPolar(
        cl0=0.06,
        cl_alpha=2.2,
        cm0=0.02,
        cm_alpha=-0.25,
        cd0=0.025,
        induced_k=0.35,
        cl_max=0.95,
        stall_alpha_deg=15.0,
        panel_count=12,
        ref_area_m2=0.025,
        ref_chord_m=0.14,
        ref_span_m=0.18,
        static_margin_norm=0.72,
        dihedral_deg=4.0,
    )
    sim = LightweightFlight6DoF()
    res = sim.simulate(polar=polar, mass_kg=0.005, launch_speed_mps=7.5, launch_altitude_m=1.5, duration_s=6.0)
    assert not res.diverged
    assert res.flight_time_s > 0.3
    assert res.distance_m > 1.0
    assert res.max_ld_ratio > 1.0


def test_deterministic_benchmark_evaluates_origami_candidate() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=4.0)
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="bench_probe")
    res = bench.evaluate(cand)
    assert res.valid is True
    assert res.composite_score > 0.0
    assert cand.descriptor is not None
    assert "vlm_polar" in cand.metadata
    assert cand.metadata["vlm_polar"]["panel_count"] >= 4


def test_rk4_translational_stiffness_prevents_false_divergence_and_matches_scalar_vectorized() -> None:
    """ISS-203: adaptive RK4 n_sub must include translational aero stiffness consistently across scalar & vectorized paths."""
    pol_stiff = VLMPolar(
        cl0=0.05,
        cl_alpha=3.0,
        cm0=0.02,
        cm_alpha=-0.25,
        cd0=0.03,
        induced_k=0.35,
        cl_max=1.2,
        stall_alpha_deg=18.0,
        panel_count=50,
        ref_area_m2=0.04,
        ref_chord_m=0.22,
        ref_span_m=0.18,
        static_margin_norm=0.4,
        dihedral_deg=4.0,
        elevon_deg=2.0,
        cn_beta=-0.06,
        cy_beta=-0.25,
        cl_beta=-0.06,
    )
    masses = [0.005, 0.001, 0.0005, 0.0002, 0.0001]
    batch_kw = dict(
        polars=[pol_stiff] * len(masses),
        masses_kg=masses,
        launch_speeds_mps=[15.0] * len(masses),
        launch_pitches_deg=[0.0] * len(masses),
        inertias_kg_m2=[(2.0e-5, 5.0e-5, 4.0e-5)] * len(masses),
        duration_s=1.0,
        dt=0.002,
    )

    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_sc._SCALAR_FASTPATH_MAX_BATCH = 64
    res_sc = sim_sc.simulate_batch(**batch_kw)  # type: ignore[arg-type]

    sim_vc = LightweightFlight6DoF(device="cpu")
    sim_vc._SCALAR_FASTPATH_MAX_BATCH = 0
    res_vc = sim_vc.simulate_batch(**batch_kw)  # type: ignore[arg-type]

    for m_kg, sc, vc in zip(masses, res_sc, res_vc):
        assert not sc.diverged and sc.status == "timeout", f"m={m_kg} diverged in scalar path: {sc}"
        assert sc.status == vc.status
        assert abs(sc.flight_time_s - vc.flight_time_s) == 0.0
        assert abs(sc.distance_m - vc.distance_m) <= 1.0e-14

    # Verify dt=2ms matches dt=0.1ms reference at the critical low-mass point (m=0.5g)
    ref = sim_sc.simulate(
        pol_stiff, 0.0005, 15.0, launch_pitch_deg=0.0, duration_s=1.0, dt=0.0001, inertia_kg_m2=(2.0e-5, 5.0e-5, 4.0e-5)
    )
    assert not ref.diverged
    assert abs(res_sc[2].distance_m - ref.distance_m) < 0.02
