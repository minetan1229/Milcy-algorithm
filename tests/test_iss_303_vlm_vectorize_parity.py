"""Regression & strict-parity tests for ISS-303: vectorized VLM triangulation and 4-alpha batch solve."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from milcy.aero.vlm import (
    VLMSolver,
    _estimate_lateral_derivatives_full,
    _triangulate_faces,
    extract_vlm_panels_from_faces,
)
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def _parity_configs() -> dict[str, ParametricOrigamiConfig]:
    return {
        "standard": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=1.2, elevon_right_deg=1.2),
        ),
        "high_elevon": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=10.0, elevon_right_deg=10.0),
        ),
        "asymmetric": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=0.52),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=5.0, elevon_right_deg=2.0),
        ),
        "with_winglet": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=1.0),
            wing=ParametricWingSpec(
                wingspan_ratio=0.78,
                dihedral_deg=4.0,
                elevon_left_deg=2.5,
                elevon_right_deg=2.5,
                has_winglet=True,
                winglet_angle_deg=60.0,
            ),
        ),
        "no_winglet": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.50, nose_length_ratio=0.25, nose_ballast_g=0.8),
            wing=ParametricWingSpec(
                wingspan_ratio=0.70,
                dihedral_deg=5.0,
                elevon_left_deg=0.0,
                elevon_right_deg=0.0,
                has_winglet=False,
            ),
        ),
    }


def test_iss303_batch_alpha_matches_scalar_solve_alpha_to_machine_precision() -> None:
    """solve_alphas_batch must match 4 sequential solve_alpha calls within 1e-12 across all configs."""
    adapter = OrigamiAdapter()
    solver = VLMSolver(device="cpu")
    alphas = [-2.0, 2.0, 6.0, 10.0]

    for name, cfg in _parity_configs().items():
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss303-{name}")
        assert cand.raw_genome is not None and cand.geometry is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=float(cfg.paper_gsm))
        g = cand.geometry
        s_ref = g.planform_area_m2 or g.wing_area_m2

        panels = extract_vlm_panels_from_faces(folded.faces, n_span=10, n_chord=5)
        aic = solver._build_aic(panels)
        wake = solver._build_wake_matrix(panels)

        b_cl, b_cdi, b_cm, b_roll, b_yaw = solver.solve_alphas_batch(
            panels, aic, alphas, 8.0, g.cg_m, s_ref, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake
        )
        for idx, alpha in enumerate(alphas):
            s_cl, s_cdi, s_cm, s_roll, s_yaw = solver.solve_alpha(
                panels, aic, alpha, 8.0, g.cg_m, s_ref, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake
            )
            assert abs(b_cl[idx] - s_cl) <= 1.0e-12, f"{name} alpha={alpha}: cl diff"
            assert abs(b_cdi[idx] - s_cdi) <= 1.0e-12, f"{name} alpha={alpha}: cdi diff"
            assert abs(b_cm[idx] - s_cm) <= 1.0e-12, f"{name} alpha={alpha}: cm diff"
            assert abs(b_roll[idx] - s_roll) <= 1.0e-12, f"{name} alpha={alpha}: roll diff"
            assert abs(b_yaw[idx] - s_yaw) <= 1.0e-12, f"{name} alpha={alpha}: yaw diff"


def test_iss303_per_alpha_trefftz_fallback_preserved_at_zero_lift() -> None:
    """Zero-lift alpha in a batch must preserve per-alpha Trefftz fallback without affecting other alphas."""
    flat_faces = [
        SimpleNamespace(
            group="wing_r",
            poly3d=[(0.05, 0.0, 0.0), (0.05, 0.0, 0.08), (-0.05, 0.0, 0.08), (-0.05, 0.0, 0.0)],
        ),
        SimpleNamespace(
            group="wing_l",
            poly3d=[(0.05, 0.0, 0.0), (-0.05, 0.0, 0.0), (-0.05, 0.0, -0.08), (0.05, 0.0, -0.08)],
        ),
    ]
    solver = VLMSolver(device="cpu")
    panels = extract_vlm_panels_from_faces(flat_faces, n_span=8, n_chord=4)
    aic = solver._build_aic(panels)
    wake = solver._build_wake_matrix(panels)
    alphas = [0.0, 4.0, 8.0]

    b_cl, b_cdi, b_cm, b_roll, b_yaw = solver.solve_alphas_batch(
        panels, aic, alphas, 8.0, (0.0, 0.0, 0.0), 0.016, 0.10, ref_span_m=0.16, wake_mat=wake
    )
    for idx, alpha in enumerate(alphas):
        s_cl, s_cdi, s_cm, s_roll, s_yaw = solver.solve_alpha(
            panels, aic, alpha, 8.0, (0.0, 0.0, 0.0), 0.016, 0.10, ref_span_m=0.16, wake_mat=wake
        )
        assert abs(b_cl[idx] - s_cl) <= 1.0e-12
        assert abs(b_cdi[idx] - s_cdi) <= 1.0e-12
        assert abs(b_cm[idx] - s_cm) <= 1.0e-12
        assert abs(b_roll[idx] - s_roll) <= 1.0e-12
        assert abs(b_yaw[idx] - s_yaw) <= 1.0e-12


def test_iss303_triangulate_faces_preserves_distinct_caller_area_thresholds() -> None:
    """Shared _triangulate_faces must NOT blanket-filter triangles between 1e-10 and 1e-5 m^2."""
    # Vertical keel micro-triangles:
    # - tri_mid: area = 5e-6 m^2 (included by lateral 1e-6 and vertical_wetted 5e-11, excluded by panels 1e-5)
    # - tri_tiny: area = 5e-7 m^2 (included by vertical_wetted 5e-11, excluded by lateral 1e-6 and panels 1e-5)
    faces = [
        SimpleNamespace(
            group="body_l",
            poly3d=[(0.0, 0.0, 0.0), (0.005, 0.0, 0.0), (0.0, -0.002, 0.0)],  # area = 5e-6
        ),
        SimpleNamespace(
            group="body_r",
            poly3d=[(0.01, 0.0, 0.0), (0.011, 0.0, 0.0), (0.01, -0.001, 0.0)],  # area = 5e-7
        ),
        SimpleNamespace(
            group="winglet_r",
            poly3d=[(0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.02, 0.0)],  # excluded by winglet prefix in wetted area
        ),
    ]
    tri_cache = _triangulate_faces(faces)
    assert tri_cache[0].shape == (3, 3, 3)

    # _vertical_wetted_area must retain micro non-winglet triangles while excluding winglet group
    wetted = VLMSolver._vertical_wetted_area(faces, _tri_cache=tri_cache)
    wetted_uncached = VLMSolver._vertical_wetted_area(faces)
    assert wetted > 0.0
    assert abs(wetted - wetted_uncached) <= 1.0e-15

    # _estimate_lateral_derivatives_full cached vs uncached exact parity
    lat_cached = _estimate_lateral_derivatives_full(faces, (0.0, 0.0, 0.0), 0.02, 0.15, _tri_cache=tri_cache)
    lat_uncached = _estimate_lateral_derivatives_full(faces, (0.0, 0.0, 0.0), 0.02, 0.15)
    assert np.allclose(lat_cached, lat_uncached, atol=1.0e-15, rtol=0.0)


def test_iss303_batch_alpha_is_faster_than_sequential_solve_alpha() -> None:
    """Batch 4-alpha solve with precomputed Trefftz K_T must outperform 4 sequential solve_alpha calls."""
    adapter = OrigamiAdapter()
    solver = VLMSolver(device="cpu")
    cfg = _parity_configs()["standard"]
    cand = adapter.compile_candidate(cfg, candidate_id="iss303-speed")
    assert cand.raw_genome is not None and cand.geometry is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=float(cfg.paper_gsm))
    g = cand.geometry
    s_ref = g.planform_area_m2 or g.wing_area_m2

    panels = extract_vlm_panels_from_faces(folded.faces, n_span=12, n_chord=6)
    aic = solver._build_aic(panels)
    wake = solver._build_wake_matrix(panels)
    alphas = [-2.0, 2.0, 6.0, 10.0]

    # Warm-up
    solver.solve_alphas_batch(panels, aic, alphas, 8.0, g.cg_m, s_ref, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake)
    for a in alphas:
        solver.solve_alpha(panels, aic, a, 8.0, g.cg_m, s_ref, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake)

    n_iter = 15
    t0 = time.perf_counter()
    for _ in range(n_iter):
        for a in alphas:
            solver.solve_alpha(panels, aic, a, 8.0, g.cg_m, s_ref, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake)
    t_seq = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(n_iter):
        solver.solve_alphas_batch(panels, aic, alphas, 8.0, g.cg_m, s_ref, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake)
    t_batch = time.perf_counter() - t1

    assert t_batch < t_seq, f"Expected batch ({t_batch:.4f}s) < sequential ({t_seq:.4f}s)"
