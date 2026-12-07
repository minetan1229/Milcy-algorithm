"""Regression tests for ISS-201: prevent duplicate overlapping VLM vortex sheets on low-angle winglets."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def test_iss201_low_angle_winglets_unify_into_lifting_sheet_and_preserve_high_angle_winglets() -> None:
    """Low-angle winglets (<= 21 deg, |n_z| <= 0.42) unify into lifting_tris; steep winglets remain non-planar."""
    adapter = OrigamiAdapter()
    solver = VLMSolver(device="cpu")

    for ang in (10.0, 15.0, 20.0):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=ang, elevon_left_deg=0.0, elevon_right_deg=0.0),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss201-lo-{ang}")
        assert cand.geometry is not None and cand.raw_genome is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
        panels = extract_vlm_panels_from_faces(folded.faces, n_span=10, n_chord=5)
        assert len(panels) == 50, f"low-angle {ang} deg should unify into 50 lifting panels"

        aic = solver._build_aic(panels)
        wake = solver._build_wake_matrix(panels)
        s_ref = cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2
        ar = (cand.geometry.wingspan_m ** 2) / s_ref
        cl, cdi, _, _, _ = solver.solve_alpha(
            panels, aic, 6.0, 8.0, cand.geometry.cg_m, s_ref, cand.geometry.chord_m,
            ref_span_m=cand.geometry.wingspan_m, wake_mat=wake,
        )
        e_raw = (cl * cl) / (math.pi * ar * cdi)
        assert np.linalg.cond(aic) < 20.0
        assert 0.85 <= e_raw <= 1.05, f"low-angle {ang} deg produced non-physical e_raw={e_raw:.3f}"

    for ang in (45.0, 70.0, 85.0):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=ang, elevon_left_deg=2.0, elevon_right_deg=2.0),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss201-hi-{ang}")
        assert cand.raw_genome is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
        panels = extract_vlm_panels_from_faces(folded.faces, n_span=10, n_chord=5)
        assert len(panels) >= 50
        assert np.linalg.cond(solver._build_aic(panels)) < 25.0

    # Synthetic large steep winglet (60 deg) must still retain 60 non-planar panels
    s60, c60 = math.sin(math.radians(60.0)), math.cos(math.radians(60.0))
    steep_faces = [
        SimpleNamespace(group="wing_r", poly3d=[(0.10, 0.0, 0.0), (0.10, 0.0, 0.07), (-0.15, 0.0, 0.07), (-0.15, 0.0, 0.0)]),
        SimpleNamespace(group="wing_l", poly3d=[(0.10, 0.0, 0.0), (-0.15, 0.0, 0.0), (-0.15, 0.0, -0.07), (0.10, 0.0, -0.07)]),
        SimpleNamespace(group="winglet_r", poly3d=[(0.05, 0.0, 0.07), (0.05, 0.025 * s60, 0.07 + 0.025 * c60), (-0.10, 0.025 * s60, 0.07 + 0.025 * c60), (-0.10, 0.0, 0.07)]),
        SimpleNamespace(group="winglet_l", poly3d=[(0.05, 0.0, -0.07), (-0.10, 0.0, -0.07), (-0.10, 0.025 * s60, -(0.07 + 0.025 * c60)), (0.05, 0.025 * s60, -(0.07 + 0.025 * c60))]),
    ]
    assert len(extract_vlm_panels_from_faces(steep_faces, n_span=10, n_chord=5)) == 60


def test_iss201_coplanar_low_angle_winglet_and_tip_face_no_duplicate_vortex_sheet() -> None:
    """Co-planar low-angle winglet + aft tip face must not split into overlapping lifting/winglet vortex sheets."""
    s15, c15 = math.sin(math.radians(15.0)), math.cos(math.radians(15.0))

    def tip_pt(x: float, dz: float) -> tuple[float, float, float]:
        return (x, dz * s15, 0.07 + dz * c15)

    faces = [
        SimpleNamespace(group="wing_r", poly3d=[(0.10, 0.0, 0.0), (0.10, 0.0, 0.07), (-0.15, 0.0, 0.07), (-0.15, 0.0, 0.0)]),
        SimpleNamespace(group="wing_l", poly3d=[(0.10, 0.0, 0.0), (-0.15, 0.0, 0.0), (-0.15, 0.0, -0.07), (0.10, 0.0, -0.07)]),
        SimpleNamespace(group="winglet_r", poly3d=[tip_pt(0.05, 0.0), tip_pt(0.05, 0.025), tip_pt(-0.08, 0.025), tip_pt(-0.08, 0.0)]),
        SimpleNamespace(group="winglet_l", poly3d=[(0.05, 0.0, -0.07), (-0.08, 0.0, -0.07), (-0.08, 0.025 * s15, -(0.07 + 0.025 * c15)), (0.05, 0.025 * s15, -(0.07 + 0.025 * c15))]),
        SimpleNamespace(group="elevon_r", poly3d=[tip_pt(-0.08, 0.0), tip_pt(-0.08, 0.025), tip_pt(-0.15, 0.025), tip_pt(-0.15, 0.0)]),
        SimpleNamespace(group="elevon_l", poly3d=[(-0.08, 0.0, -0.07), (-0.15, 0.0, -0.07), (-0.15, 0.025 * s15, -(0.07 + 0.025 * c15)), (-0.08, 0.025 * s15, -(0.07 + 0.025 * c15))]),
    ]
    solver = VLMSolver(device="cpu")
    panels = extract_vlm_panels_from_faces(faces, n_span=10, n_chord=5)
    assert len(panels) == 50

    aic = solver._build_aic(panels)
    wake = solver._build_wake_matrix(panels)
    s_ref, c_ref, b_ref = 0.042, 0.25, 0.188
    ar = (b_ref * b_ref) / s_ref
    cl, cdi, _, _, _ = solver.solve_alpha(panels, aic, 6.0, 8.0, (0.0, 0.0, 0.0), s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake)
    e_raw = (cl * cl) / (math.pi * ar * cdi)
    assert 0.85 <= e_raw <= 1.05
