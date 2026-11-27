"""Tests for vectorized VLM, CPU/GPU batch 6-DoF parity, and polar caching."""

from __future__ import annotations

import pytest

from milcy.aero.backend import resolve_backend
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def test_backend_resolution_cpu_and_auto() -> None:
    cpu = resolve_backend("cpu")
    assert cpu.name == "cpu"
    assert cpu.is_gpu is False

    auto = resolve_backend("auto")
    assert auto.name in ("cpu", "cuda")

    with pytest.raises(ValueError):
        resolve_backend("invalid_device")


def test_simulate_batch_matches_single_simulate_exactly() -> None:
    p1 = VLMPolar(
        cl0=0.05, cl_alpha=2.2, cm0=0.02, cm_alpha=-0.25, cd0=0.025, induced_k=0.35,
        cl_max=0.95, stall_alpha_deg=15.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.14, ref_span_m=0.18, static_margin_norm=0.75, dihedral_deg=4.0,
    )
    p2 = VLMPolar(
        cl0=0.02, cl_alpha=1.6, cm0=0.01, cm_alpha=-0.18, cd0=0.022, induced_k=0.45,
        cl_max=0.88, stall_alpha_deg=17.0, panel_count=16, ref_area_m2=0.018,
        ref_chord_m=0.16, ref_span_m=0.12, static_margin_norm=0.65, dihedral_deg=2.0,
    )
    sim = LightweightFlight6DoF(device="cpu")
    s1 = sim.simulate(p1, 0.005, 6.0, duration_s=3.0)
    s2 = sim.simulate(p2, 0.006, 10.0, duration_s=3.0)

    batch = sim.simulate_batch([p1, p2], [0.005, 0.006], [6.0, 10.0], duration_s=3.0)
    assert len(batch) == 2
    assert abs(batch[0].distance_m - s1.distance_m) < 1e-10
    assert abs(batch[0].flight_time_s - s1.flight_time_s) < 1e-10
    assert abs(batch[1].distance_m - s2.distance_m) < 1e-10
    assert abs(batch[1].flight_time_s - s2.flight_time_s) < 1e-10


def test_benchmark_evaluate_batch_and_polar_cache() -> None:
    adapter = OrigamiAdapter()
    c1 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="b1")
    c2 = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=4.0)),
        candidate_id="b2",
    )
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    res_batch = bench.evaluate_batch([c1, c2])
    assert len(res_batch) == 2
    assert all(r.valid for r in res_batch)
    # Polar cache must now contain both candidates
    assert id(c1.raw_genome) in bench._polar_cache
    assert id(c2.raw_genome) in bench._polar_cache
