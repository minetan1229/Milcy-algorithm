"""Regression tests for ISS-201: VLM interior seam chord pinch, AIC singularity, and winglet vortex overlap prevention."""

from __future__ import annotations

import numpy as np
from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome
import math
from types import SimpleNamespace

# --- Consolidated from test_iss_201_centerline_pinch.py ---

def test_iss201_centerline_pinch_eliminated_and_mesh_convergent_for_elevons() -> None:
    """Symmetric keel with el=5..15 deg must stay well-conditioned and mesh-convergent across 8x4..16x8."""
    adapter = OrigamiAdapter()
    solver = VLMSolver(device="cpu")

    for el in (0.0, 5.0, 10.0, 15.0):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=el, elevon_right_deg=el),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss201-sym-el-{el}")
        assert cand.geometry is not None and cand.raw_genome is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
        geom = cand.geometry

        cl_alphas: list[float] = []
        for ns, nc in ((8, 4), (10, 5), (12, 6), (16, 8)):
            panels = extract_vlm_panels_from_faces(folded.faces, n_span=ns, n_chord=nc)
            aic = solver._build_aic(panels)
            cond = float(np.linalg.cond(aic))
            pol = solver.evaluate_mesh(
                folded.faces,
                geom.cg_m,
                geom.planform_area_m2,
                geom.chord_m,
                geom.wingspan_m,
                n_span=ns,
                n_chord=nc,
            )

            assert cond < 100.0, f"el={el} {ns}x{nc}: AIC ill-conditioned (cond={cond:.1f})"
            assert abs(pol.cl0) < 1.0, f"el={el} {ns}x{nc}: cl0 diverged ({pol.cl0:.4f})"
            assert abs(pol.cm0) < 0.5, f"el={el} {ns}x{nc}: cm0 diverged ({pol.cm0:.4f})"
            assert 1.4 <= pol.cl_alpha <= 2.2, f"el={el} {ns}x{nc}: cl_alpha distorted ({pol.cl_alpha:.4f})"

            # Root panels must not stretch diagonally across the chord (> 60 mm) due to seam pinch
            root_panels = [p for p in panels if abs(float(p.bound_a[2])) < 1e-6 or abs(float(p.bound_b[2])) < 1e-6]
            assert root_panels
            max_root_dx = max(abs(float(p.bound_b[0] - p.bound_a[0])) for p in root_panels)
            assert max_root_dx < 0.06, f"el={el} {ns}x{nc}: root bound vortex pinched (max_dx={max_root_dx:.4f}m)"

            # Adjacent main-wing strips must share identical bound-vortex endpoints (Helmholtz continuity)
            max_gap = max(
                float(np.linalg.norm(panels[j * nc + ic].bound_b - panels[(j + 1) * nc + ic].bound_a))
                for j in range(ns - 1)
                for ic in range(nc)
            )
            assert max_gap < 1.0e-6, f"el={el} {ns}x{nc}: shared vertex discontinuity ({max_gap:.6f}m)"
            if ns >= 10:
                cl_alphas.append(pol.cl_alpha)

        # Mesh convergence across 10x5, 12x6, 16x8: spread must remain tight (< 5%)
        rel_spread = (max(cl_alphas) - min(cl_alphas)) / min(cl_alphas)
        assert rel_spread < 0.05, f"el={el}: cl_alpha failed mesh convergence ({cl_alphas})"


def test_iss201_asymmetric_keel_seam_no_pinch_or_helmholtz_discontinuity() -> None:
    """Asymmetric keel (crease_offset_u=0.52, seam at z!=0) must not pinch or break Helmholtz continuity."""
    adapter = OrigamiAdapter()
    solver = VLMSolver(device="cpu")

    for el in (0.0, 5.0, 10.0):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=0.52),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=el, elevon_right_deg=el),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss201-asym-el-{el}")
        assert cand.geometry is not None and cand.raw_genome is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
        geom = cand.geometry

        for ns, nc in ((10, 5), (12, 6), (16, 8)):
            panels = extract_vlm_panels_from_faces(folded.faces, n_span=ns, n_chord=nc)
            aic = solver._build_aic(panels)
            cond = float(np.linalg.cond(aic))
            pol = solver.evaluate_mesh(
                folded.faces,
                geom.cg_m,
                geom.planform_area_m2,
                geom.chord_m,
                geom.wingspan_m,
                n_span=ns,
                n_chord=nc,
            )

            assert cond < 100.0, f"asym el={el} {ns}x{nc}: AIC diverged (cond={cond:.1f})"
            assert abs(pol.cl0) < 1.0, f"asym el={el} {ns}x{nc}: cl0 diverged ({pol.cl0:.4f})"
            assert abs(pol.cm0) < 0.5, f"asym el={el} {ns}x{nc}: cm0 diverged ({pol.cm0:.4f})"
            assert 1.4 <= pol.cl_alpha <= 2.2, f"asym el={el} {ns}x{nc}: cl_alpha distorted ({pol.cl_alpha:.4f})"

            max_gap = max(
                float(np.linalg.norm(panels[j * nc + ic].bound_b - panels[(j + 1) * nc + ic].bound_a))
                for j in range(ns - 1)
                for ic in range(nc)
            )
            assert max_gap < 1.0e-4, f"asym el={el} {ns}x{nc}: Helmholtz gap ({max_gap:.6f}m)"


def test_iss201_outer_wingtip_taper_preserved() -> None:
    """Ratio guard must apply only to interior edges so tapered outer wingtips are not distorted."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.45, nose_length_ratio=0.28, nose_ballast_g=1.2),
        wing=ParametricWingSpec(wingspan_ratio=0.55, has_winglet=False, dihedral_deg=4.0, elevon_left_deg=0.0, elevon_right_deg=0.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iss201-taper-tip")
    assert cand.raw_genome is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
    ns, nc = 10, 5
    panels = extract_vlm_panels_from_faces(folded.faces, n_span=ns, n_chord=nc)
    # Compare outer-edge chord vs inner-edge chord of the leftmost tip strip (j=0)
    tip_strip = panels[:nc]
    outer_chord = float(tip_strip[0].bound_a[0] - tip_strip[-1].bound_a[0])
    inner_chord = float(tip_strip[0].bound_b[0] - tip_strip[-1].bound_b[0])
    assert outer_chord < inner_chord, (
        f"Tapered outer tip should remain shorter than inner edge (outer={outer_chord:.4f}, inner={inner_chord:.4f})"
    )


# --- Consolidated from test_iss_201_vlm_winglet_overlap.py ---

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
        assert len(panels) == 60, f"steep {ang} deg winglet should retain 60 non-planar panels"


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
