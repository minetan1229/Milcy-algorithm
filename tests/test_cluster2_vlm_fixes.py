"""Regression tests for Cluster 2 VLM fixes: quadratic e_vlm, Z-translation invariance, cl_alpha<=0 guard, and fast-path parity."""

from __future__ import annotations

from dataclasses import replace
import math
import numpy as np

from milcy.aero.vlm import (
    VLMSolver,
    estimate_lateral_derivatives_from_faces,
    extract_vlm_panels_from_faces,
)
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.domain import FoldedFace
from milcy.origami.genome import fold_genome


def _shift_faces_z(faces: list[FoldedFace], dz: float) -> list[FoldedFace]:
    shifted: list[FoldedFace] = []
    for f in faces:
        poly = tuple((float(pt[0]), float(pt[1]), float(pt[2]) + dz) for pt in f.poly3d)
        shifted.append(replace(f, poly3d=poly))
    return shifted


def test_cluster2_quadratic_evlm_avoids_elevon_collapse() -> None:
    """Quadratic C_Di(C_L) curvature k2 prevents origin-regression e_vlm collapse at elevon_deg=15."""
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="c2-evlm", include_macro=False)
    faces = fold_genome(cand.raw_genome).faces
    g = cand.geometry
    assert g is not None

    solver = VLMSolver(device="cpu")
    p0 = solver.evaluate_mesh(faces, g.cg_m, g.wing_area_m2, g.chord_m, g.wingspan_m, elevon_deg=0.0)
    p15 = solver.evaluate_mesh(faces, g.cg_m, g.wing_area_m2, g.chord_m, g.wingspan_m, elevon_deg=15.0)
    assert p0.valid and p15.valid
    # Origin regression at elevon=15 deg inflated induced_k > 0.70; quadratic k2 keeps it physically close to p0
    assert abs(p15.induced_k - p0.induced_k) / p0.induced_k < 0.15


def test_cluster2_z_translation_invariance() -> None:
    """Shifting mesh and CG along +Z must leave VLM polar, panels, wetted area, and lateral derivatives invariant."""
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="c2-zinv", include_macro=False)
    faces = fold_genome(cand.raw_genome).faces
    g = cand.geometry
    assert g is not None

    dz = 0.50
    faces_z = _shift_faces_z(faces, dz)
    cg_z = (g.cg_m[0], g.cg_m[1], g.cg_m[2] + dz)

    solver = VLMSolver(device="cpu")
    p_ref = solver.evaluate_mesh(faces, g.cg_m, g.wing_area_m2, g.chord_m, g.wingspan_m, n_span=10, n_chord=5)
    p_sh = solver.evaluate_mesh(faces_z, cg_z, g.wing_area_m2, g.chord_m, g.wingspan_m, n_span=10, n_chord=5)
    assert p_ref.valid and p_sh.valid
    assert p_ref.panel_count == p_sh.panel_count
    assert math.isclose(p_ref.cl_alpha, p_sh.cl_alpha, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(p_ref.cm_alpha, p_sh.cm_alpha, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(p_ref.cd0, p_sh.cd0, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(p_ref.induced_k, p_sh.induced_k, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(p_ref.cn_beta, p_sh.cn_beta, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(p_ref.cy_beta, p_sh.cy_beta, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(p_ref.cl_beta or 0.0, p_sh.cl_beta or 0.0, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(p_ref.cn_r, p_sh.cn_r, rel_tol=1e-11, abs_tol=1e-11)

    lat_ref = estimate_lateral_derivatives_from_faces(faces, g.cg_m, g.wing_area_m2, g.wingspan_m)
    lat_sh = estimate_lateral_derivatives_from_faces(faces_z, cg_z, g.wing_area_m2, g.wingspan_m)
    assert np.allclose(lat_ref, lat_sh, rtol=1e-11, atol=1e-11)


def test_cluster2_nonpositive_cl_alpha_rejected_as_invalid() -> None:
    """Zero or negative lift-slope (e.g. elevon_deg=90.0) must return valid=False, never clamp to 0.3."""
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="c2-p02", include_macro=False)
    faces = fold_genome(cand.raw_genome).faces
    g = cand.geometry
    assert g is not None

    solver = VLMSolver(device="cpu")
    p90 = solver.evaluate_mesh(faces, g.cg_m, g.wing_area_m2, g.chord_m, g.wingspan_m, elevon_deg=90.0)
    assert p90.valid is False
    assert p90.cl_alpha == 0.0
    assert p90.static_margin_norm == 0.0


def test_cluster2_resolution_cm_alpha_stability_and_wake_fastpath_parity() -> None:
    """10x5 vs 12x6 cm_alpha remains consistent and wake_dir=(-1,0,0) specialization matches general path."""
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="c2-fast", include_macro=False)
    faces = fold_genome(cand.raw_genome).faces
    g = cand.geometry
    assert g is not None

    solver = VLMSolver(device="cpu")
    p10 = solver.evaluate_mesh(faces, g.cg_m, g.wing_area_m2, g.chord_m, g.wingspan_m, n_span=10, n_chord=5)
    p12 = solver.evaluate_mesh(faces, g.cg_m, g.wing_area_m2, g.chord_m, g.wingspan_m, n_span=12, n_chord=6)
    assert abs(p10.cm_alpha - p12.cm_alpha) / max(abs(p12.cm_alpha), 1e-6) < 0.02

    panels = extract_vlm_panels_from_faces(faces, n_span=8, n_chord=4)
    a = np.stack([p.bound_a for p in panels], axis=0)
    b = np.stack([p.bound_b for p in panels], axis=0)
    pts = np.stack([p.collocation for p in panels], axis=0)
    w_fast = solver._trailing_wake_tensor(pts, a, b, wake_dir=(-1.0, 0.0, 0.0))
    w_gen = solver._trailing_wake_tensor(pts, a, b, wake_dir=(-1.0, 1.0e-15, 0.0))
    assert np.allclose(w_fast, w_gen, rtol=1e-12, atol=1e-12)
