"""Tests for 3D Mesh-Direct Vortex Lattice Method (VLM) aerodynamic solver."""

from __future__ import annotations

import math
import numpy as np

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
    assert len(panels) >= 8

    solver = VLMSolver()
    aic = solver._build_aic(panels)
    # Structured lattice must guarantee strictly negative self-induction and well-conditioned AIC
    assert bool(np.all(np.diag(aic) < 0.0))
    assert float(np.linalg.cond(aic)) < 100.0

    g = cand.geometry
    polar = solver.evaluate_mesh(
        faces=folded.faces,
        cg_m=g.cg_m,
        ref_area_m2=g.planform_area_m2 or g.wing_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        speed_mps=8.0,
    )
    assert 0.8 <= polar.cl_alpha <= 2.0 * math.pi
    assert polar.cd0 > 0.0
    assert polar.induced_k > 0.0
    assert 0.0 <= polar.static_margin_norm <= 1.0


def test_vlm_responds_to_3d_morphology_changes() -> None:
    adapter = OrigamiAdapter()
    solver = VLMSolver()

    c_flat = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=0.0, elevon_right_deg=0.0)),
        candidate_id="flat",
    )
    c_reflex = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=5.0, elevon_right_deg=5.0)),
        candidate_id="reflex",
    )
    f_f = fold_genome(c_flat.raw_genome)
    f_r = fold_genome(c_reflex.raw_genome)

    p_f = solver.evaluate_mesh(
        f_f.faces, c_flat.geometry.cg_m, c_flat.geometry.planform_area_m2,
        c_flat.geometry.chord_m, c_flat.geometry.wingspan_m, elevon_deg=0.0,
    )
    p_r = solver.evaluate_mesh(
        f_r.faces, c_reflex.geometry.cg_m, c_reflex.geometry.planform_area_m2,
        c_reflex.geometry.chord_m, c_reflex.geometry.wingspan_m, elevon_deg=5.0,
    )
    # Upward trailing-edge elevon reflex must produce a positive nose-up pitching moment shift
    assert p_r.cm0 > p_f.cm0
