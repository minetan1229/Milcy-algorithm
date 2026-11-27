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
