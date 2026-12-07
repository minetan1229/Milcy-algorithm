"""Regression tests for ISS-10 (TO-04 Option B): analytic 1D edge-intersection chord probing in VLM."""

from __future__ import annotations

import math
from types import SimpleNamespace

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import extract_vlm_panels_from_faces
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter


def test_iss10_analytic_chord_smoothness_under_submillimeter_span_variation() -> None:
    """Sub-millimeter wingspan perturbations must produce smooth chord & VLM response without 81-point staircase jumps."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")

    # Swept delta wing where analytic chord varies linearly with z; sub-mm span changes must yield monotonic smooth cl_alpha/panel chords
    cl_alphas = []
    for delta_wsr in (0.0, 0.002, 0.004, 0.006, 0.008):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.28),
            keel=ParametricKeelSpec(keel_depth_ratio=0.14),
            wing=ParametricWingSpec(wingspan_ratio=0.75 + delta_wsr, has_winglet=False, dihedral_deg=4.0),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss10-smooth-{delta_wsr:.3f}", include_macro=False)
        pol = bench.build_polar(cand, speed_mps=8.0)
        assert pol.valid is True
        assert math.isfinite(pol.cl_alpha) and pol.cl_alpha > 0.0
        cl_alphas.append(pol.cl_alpha)

    # Continuous non-plateau variation across sub-mm span increments (no 81-point staircase quantization)
    diffs = [abs(cl_alphas[i + 1] - cl_alphas[i]) for i in range(len(cl_alphas) - 1)]
    assert all(d > 1.0e-6 for d in diffs), f"Staircase plateau detected under sub-mm span shift: {cl_alphas}"

    # Verify extracted panel bound-vortex chord lengths vary smoothly across span on a pure swept triangle
    tri_face = SimpleNamespace(
        poly3d=[
            (0.15, 0.0, 0.0),
            (-0.15, 0.0, 0.0),
            (-0.15, 0.0, 0.10),
        ],
        group="wing_r",
    )
    panels = extract_vlm_panels_from_faces([tri_face], n_span=10, n_chord=1)
    assert len(panels) == 10
    chords = [p.chord for p in panels]
    for i in range(len(chords) - 1):
        assert chords[i] > chords[i + 1] > 0.0
        # Exact linear taper on interior stations (i=1..7): chord(z) = 0.30 * (1 - z / 0.10), step = 0.030 m
        if 1 <= i <= 7:
            assert math.isclose(chords[i] - chords[i + 1], 0.030, abs_tol=1.0e-6)


def test_iss10_horizontal_edges_and_degenerate_triangles_no_nan_or_divzero() -> None:
    """Horizontal edges (dz == 0) and degenerate zero-area triangles must not raise or emit NaN."""
    faces = [
        # Valid rectangular wing panel with horizontal leading/trailing edges (dz == 0 on 2 edges)
        SimpleNamespace(
            poly3d=[
                (0.10, 0.0, -0.08),
                (-0.10, 0.0, -0.08),
                (-0.10, 0.0, 0.08),
                (0.10, 0.0, 0.08),
            ],
            group="wing_main",
        ),
        # Degenerate zero-area collinear triangle
        SimpleNamespace(
            poly3d=[
                (0.05, 0.0, 0.0),
                (0.05, 0.0, 0.02),
                (0.05, 0.0, 0.04),
            ],
            group="degen",
        ),
    ]
    panels = extract_vlm_panels_from_faces(faces, n_span=8, n_chord=3)
    assert len(panels) == 24
    for pan in panels:
        assert math.isfinite(pan.chord) and math.isclose(pan.chord, 0.20 / 3.0, abs_tol=1.0e-6)
        assert math.isfinite(pan.area) and pan.area > 0.0


def test_iss10_standard_aircraft_vlm_polars_healthy() -> None:
    """Standard fc=3, 4, 5 aircraft (with/without winglets) must yield valid finite VLM polars."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    configs = [
        ("default_fc4", ParametricOrigamiConfig()),
        ("fc3_kdr008", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3), keel=ParametricKeelSpec(keel_depth_ratio=0.08))),
        ("fc5_kdr014", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35), keel=ParametricKeelSpec(keel_depth_ratio=0.14))),
        ("nowl", ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, dihedral_deg=4.0))),
    ]
    for cid, cfg in configs:
        cand = adapter.compile_candidate(cfg, candidate_id=cid, include_macro=False)
        pol = bench.build_polar(cand, speed_mps=8.0)
        assert pol.valid is True
        assert pol.panel_count >= 20
        assert pol.cl_alpha > 1.0 and pol.cd0 > 0.0 and pol.induced_k > 0.0
        assert all(math.isfinite(x) for x in (pol.cl0, pol.cl_alpha, pol.cm0, pol.cm_alpha, pol.cd0, pol.induced_k))
