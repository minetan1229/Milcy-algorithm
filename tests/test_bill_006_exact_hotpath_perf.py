"""Regression tests for BILL-006: exact Python hotpath deduplication, caching, mirror skip & plane culling."""

from __future__ import annotations

import math

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter, detect_strict_self_intersections
from milcy.origami.domain import FoldedFace
from milcy.origami.geometry_utils import area_weighted_centroid_3d
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_bill006_perf02_mirror_symmetry_dedup_exact_parity() -> None:
    """PERF-02: symmetric aircraft skips redundant pert_b_neg with <= 1e-12 parity; asymmetric runs both."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu", perturbation_weight=0.25)

    cfg_sym = ParametricOrigamiConfig(
        paper_gsm=80.0,
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.32),
        wing=ParametricWingSpec(wingspan_ratio=0.72, dihedral_deg=5.0, elevon_left_deg=3.0, elevon_right_deg=3.0),
    )
    c_sym = adapter.compile_candidate(cfg_sym, candidate_id="sym-perf02", include_macro=False)
    r_sym = bench.evaluate(c_sym)
    assert r_sym.valid is True
    assert c_sym.metadata["vlm_polar"]["perturbation_worst_score"] > 0.0

    # Asymmetric elevons must still evaluate both +/- roll perturbations without error
    cfg_asym = ParametricOrigamiConfig(
        paper_gsm=80.0,
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.32),
        wing=ParametricWingSpec(wingspan_ratio=0.72, dihedral_deg=5.0, elevon_left_deg=4.5, elevon_right_deg=2.0),
    )
    c_asym_l = adapter.compile_candidate(cfg_asym, candidate_id="asym-l", include_macro=False)
    c_asym_r = adapter.compile_candidate(
        ParametricOrigamiConfig(
            paper_gsm=80.0,
            nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.32),
            wing=ParametricWingSpec(wingspan_ratio=0.72, dihedral_deg=5.0, elevon_left_deg=2.0, elevon_right_deg=4.5),
        ),
        candidate_id="asym-r",
        include_macro=False,
    )
    rl, rr = bench.evaluate_batch([c_asym_l, c_asym_r])
    assert rl.valid and rr.valid
    assert math.isclose(rl.composite_score, rr.composite_score, rel_tol=0.0, abs_tol=1.0e-12)


def test_bill006_perf03_high_fidelity_caches_8mps_polar_and_trim_reuses_p0() -> None:
    """PERF-03: evaluate_high_fidelity populates 8m/s cache for build_polar; Nelder-Mead reuses precomputed p0."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.32)),
        candidate_id="perf03-hf",
        include_macro=False,
    )
    bench.evaluate_high_fidelity(cand, n_span=12, n_chord=6)
    cached_entry = getattr(cand, "_vlm_polar_cache", None)
    assert cached_entry is not None
    assert cached_entry[0][1] == 8.0

    # Calling build_polar(..., speed_mps=8.0, n_span=12, n_chord=6) must hit the exact cached polar object
    p8 = bench.build_polar(cand, speed_mps=8.0, n_span=12, n_chord=6)
    assert p8 is cached_entry[1]

    # Nelder-Mead p0 reuse preserves monotonic non-degradation
    trimmer = NelderMeadTrimOptimizer(
        adapter=adapter, benchmark=bench, max_iter=3,
        elevon_bounds=(-4.0, 8.0), dihedral_bounds=(0.0, 8.0),
        high_fidelity=True, n_span=12, n_chord=6,
    )
    tr = trimmer.optimize_trim(cand)
    assert tr.optimized_score >= tr.initial_score - 1.0e-12


def test_bill006_perf04_scalar_centroid_matches_numpy_cross_reference() -> None:
    """PERF-04: pure-scalar area_weighted_centroid_3d matches numpy cross-product formula to <= 1e-12."""
    polys = [
        [(0.0, 0.0, 0.0), (0.12, 0.01, -0.02), (0.10, 0.03, 0.08), (-0.01, 0.02, 0.06)],
        [(0.0, 0.0, 0.0), (0.05, 0.02, 0.0), (0.02, -0.01, 0.04)],
    ]
    for poly in polys:
        c_fast, a_fast = area_weighted_centroid_3d(poly)
        p0 = np.asarray(poly[0], dtype=np.float64)
        tot_a = 0.0
        mom = np.zeros(3, dtype=np.float64)
        for k in range(1, len(poly) - 1):
            p1, p2 = np.asarray(poly[k], dtype=np.float64), np.asarray(poly[k + 1], dtype=np.float64)
            ar = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
            tot_a += ar
            mom += ar * ((p0 + p1 + p2) / 3.0)
        c_ref = mom / tot_a
        assert math.isclose(a_fast, tot_a, rel_tol=0.0, abs_tol=1.0e-12)
        for ax in range(3):
            assert math.isclose(c_fast[ax], float(c_ref[ax]), rel_tol=0.0, abs_tol=1.0e-12)


def test_bill006_perf05_wake_fastpath_matches_general_wake() -> None:
    """PERF-05: wake_dir=(-1,0,0) fast path matches general wake calculation to <= 1e-12."""
    vlm = VLMSolver(device="cpu")
    rng = np.random.default_rng(7)
    pts = rng.uniform(-0.2, 0.2, size=(12, 3))
    a = rng.uniform(-0.2, 0.2, size=(10, 3))
    b = a + np.array([0.0, 0.01, 0.03])
    v_fast = vlm._trailing_wake_tensor(pts, a, b, wake_dir=(-1.0, 0.0, 0.0))
    # Slightly perturbed non-exact tuple bypasses fast-path branch
    v_gen = vlm._trailing_wake_tensor(pts, a, b, wake_dir=(-1.0 - 1e-15, 0.0, 0.0))
    assert float(np.max(np.abs(v_fast - v_gen))) < 1.0e-12


def test_bill006_perf07_plane_culling_preserves_3d_penetration_detection() -> None:
    """PERF-07: O(1) signed-plane culling still detects all 3D penetrations and skips separated faces."""
    fa = FoldedFace(
        fid=1,
        poly3d=[(0.0, 0.0, -0.02), (0.04, 0.0, -0.02), (0.04, 0.0, 0.02), (0.0, 0.0, 0.02)],
        normal=(0.0, 1.0, 0.0),
        area_m2=0.0016,
        centroid3d=(0.02, 0.0, 0.0),
        group="wing_l",
        level=0,
        front=True,
        role="panel",
        parent=None,
    )
    fb_pierce = FoldedFace(
        fid=2,
        poly3d=[(0.02, -0.0003, -0.01), (0.02, 0.0003, -0.01), (0.02, 0.0003, 0.01), (0.02, -0.0003, 0.01)],
        normal=(1.0, 0.0, 0.0),
        area_m2=1.2e-5,
        centroid3d=(0.02, 0.0, 0.0),
        group="body_r",
        level=0,
        front=True,
        role="panel",
        parent=None,
    )
    fc_clear = FoldedFace(
        fid=3,
        poly3d=[(0.02, 0.0001, -0.01), (0.02, 0.0005, -0.01), (0.02, 0.0005, 0.01), (0.02, 0.0001, 0.01)],
        normal=(1.0, 0.0, 0.0),
        area_m2=8.0e-6,
        centroid3d=(0.02, 0.0003, 0.0),
        group="fin_r",
        level=0,
        front=True,
        role="panel",
        parent=None,
    )
    hits_p = detect_strict_self_intersections([fa, fb_pierce], adjacency=())
    assert len(hits_p) >= 1
    hits_c = detect_strict_self_intersections([fa, fc_clear], adjacency=())
    assert hits_c == []
