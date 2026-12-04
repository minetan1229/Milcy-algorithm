"""Regression tests for ISS-502: 3-point hinge sampling (t in {0.2, 0.5, 0.8}) and zero RuntimeWarnings."""

from __future__ import annotations

from dataclasses import replace
import warnings

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, detect_hinge_layer_penetrations
from milcy.origami.domain import CreaseLink, CreasePattern, Face, FoldedFace, LayerAssignment


def test_iss502_near_endpoint_hinge_piercing_caught_at_t02_and_t08() -> None:
    """3-point hinge sampling must catch asymmetric piercings near t=0.2 or t=0.8 that miss t=0.5."""
    n_up = (0.0, 1.0, 0.0)
    # Hinge runs along x=0, z in [0.0, 0.10] (midpoint z=0.05; t=0.2 -> z=0.02; t=0.8 -> z=0.08)
    poly_a = [(0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.04, 0.0, 0.10), (0.0, 0.0, 0.10)]
    hinge_a = (0.0, 0.0, 0.0)
    hinge_b = (0.0, 0.0, 0.10)

    # Face C covers ONLY z in [0.005, 0.035] (contains t=0.2 at z=0.02, completely misses midpoint z=0.05)
    poly_c_low = [(-0.02, 0.0, 0.005), (0.02, 0.0, 0.005), (0.02, 0.0, 0.035), (-0.02, 0.0, 0.035)]
    # Face D covers ONLY z in [0.065, 0.095] (contains t=0.8 at z=0.08, completely misses midpoint z=0.05)
    poly_c_high = [(-0.02, 0.0, 0.065), (0.02, 0.0, 0.065), (0.02, 0.0, 0.095), (-0.02, 0.0, 0.095)]

    for label, poly_c, cz in (("t02", poly_c_low, 0.02), ("t08", poly_c_high, 0.08)):
        pat = CreasePattern(
            key=label,
            label=label,
            faces=[
                Face(fid=1, poly3d=poly_a, group="a", links=[CreaseLink("h1", hinge_a, hinge_b, 2)]),
                Face(fid=2, poly3d=poly_a, group="b", links=[CreaseLink("h1", hinge_a, hinge_b, 1)]),
                Face(fid=3, poly3d=poly_c, group="c", links=[]),
            ],
            nodes=[],
            creases=[],
        )
        ff_a = FoldedFace(fid=1, poly3d=poly_a, normal=n_up, front=n_up, level=0, group="a", role="a", parent=None, centroid3d=(0.02, 0.0, 0.05), area_m2=4.0e-3)
        ff_b = FoldedFace(fid=2, poly3d=poly_a, normal=n_up, front=n_up, level=1, group="b", role="b", parent=None, centroid3d=(0.02, 0.0, 0.05), area_m2=4.0e-3)
        ff_c = FoldedFace(fid=3, poly3d=poly_c, normal=n_up, front=n_up, level=2, group="c", role="c", parent=None, centroid3d=(0.0, 0.0, cz), area_m2=1.2e-3)
        bad_layers = LayerAssignment(index={1: 0, 3: 1, 2: 2}, reference={1: n_up, 2: n_up, 3: n_up}, max_layers=3)

        hits = detect_hinge_layer_penetrations(pat, [ff_a, ff_b, ff_c], bad_layers)
        assert len(hits) == 1, f"{label}: expected 1 hit, got {hits}"
        assert hits[0]["pierced_face"] == 3


def test_iss502_vectorized_6dof_inf_cm_alpha_emits_zero_runtime_warnings() -> None:
    """Injecting cm_alpha=inf into vectorized 6-DoF must diverge cleanly with zero RuntimeWarnings."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss502-warn")
    assert cand.geometry is not None
    bench = DeterministicFlightBenchmark(duration_s=1.0, dt=0.002, device="cpu")
    polar = bench.build_polar(cand, speed_mps=8.0)

    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0  # force vectorized NumPy path
    pol_inf = replace(polar, cm_alpha=float("inf"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = sim_vec.simulate_batch(
            polars=[pol_inf, polar],
            masses_kg=[cand.geometry.mass_kg, cand.geometry.mass_kg],
            launch_speeds_mps=[8.0, 8.0],
            duration_s=0.1,
            dt=0.002,
        )

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"
    assert results[0].status == "diverged"
    assert results[1].status in ("timeout", "landed", "stalled")
