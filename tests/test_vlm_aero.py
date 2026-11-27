"""Tests for 3D Mesh-Direct Vortex Lattice Method (VLM) aerodynamic solver."""

from __future__ import annotations

import math

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def test_vlm_extracts_panels_and_solves_positive_lift_slope() -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="vlm_base")
    assert cand.metadata["tier0_valid"] is True
    folded = fold_genome(cand.raw_genome)
    panels = extract_vlm_panels_from_faces(folded.faces)
    assert len(panels) >= 4

    solver = VLMSolver()
    g = cand.geometry
    polar = solver.evaluate_mesh(
        faces=folded.faces,
        cg_m=g.cg_m,
        ref_area_m2=g.planform_area_m2 or g.wing_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        speed_mps=8.0,
    )
    assert 0.3 <= polar.cl_alpha <= 2.0 * math.pi
    assert polar.cd0 > 0.0
    assert polar.induced_k > 0.0
    assert 0.0 <= polar.static_margin_norm <= 1.0


def test_vlm_responds_to_3d_morphology_changes() -> None:
    adapter = OrigamiAdapter()
    solver = VLMSolver()

    c_narrow = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.60, elevon_left_deg=0.0, elevon_right_deg=0.0)),
        candidate_id="narrow",
    )
    c_wide = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.85, elevon_left_deg=6.0, elevon_right_deg=6.0)),
        candidate_id="wide_reflex",
    )
    f_n = fold_genome(c_narrow.raw_genome)
    f_w = fold_genome(c_wide.raw_genome)

    p_n = solver.evaluate_mesh(
        f_n.faces, c_narrow.geometry.cg_m, c_narrow.geometry.planform_area_m2,
        c_narrow.geometry.chord_m, c_narrow.geometry.wingspan_m, elevon_deg=0.0,
    )
    p_w = solver.evaluate_mesh(
        f_w.faces, c_wide.geometry.cg_m, c_wide.geometry.planform_area_m2,
        c_wide.geometry.chord_m, c_wide.geometry.wingspan_m, elevon_deg=6.0,
    )
    # Wider span + elevon reflex must change the computed VLM polar
    assert (p_n.cl0 != p_w.cl0) or (p_n.cl_alpha != p_w.cl_alpha) or (p_n.cm0 != p_w.cm0)
