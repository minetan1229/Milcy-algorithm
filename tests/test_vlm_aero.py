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
        c_reflex.geometry.chord_m, c_reflex.geometry.wingspan_m, elevon_deg=0.0,
    )
    # Upward trailing-edge elevon reflex must produce a positive nose-up pitching moment shift
    assert p_r.cm0 > p_f.cm0


def test_iss205_high_dihedral_wing_retains_panels_and_zero_speed_does_not_divide_by_zero() -> None:
    """ISS-205: dihedral >= 25 deg must retain full lifting lattice (CLa > 0), and speed_mps=0 must not raise ZeroDivisionError."""
    import math
    from dataclasses import dataclass
    from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces

    @dataclass
    class _Face:
        poly3d: list
        group: str = "wing"

    def _rect_wing(span: float, chord: float, dihedral_deg: float) -> list:
        half_b = 0.5 * span
        dh = math.radians(dihedral_deg)
        y_tip, z_tip = half_b * math.sin(dh), half_b * math.cos(dh)
        f_r = _Face([[chord / 2, 0.0, 0.0], [-chord / 2, 0.0, 0.0], [-chord / 2, y_tip, z_tip], [chord / 2, y_tip, z_tip]], "wing_r")
        f_l = _Face([[chord / 2, 0.0, 0.0], [chord / 2, y_tip, -z_tip], [-chord / 2, y_tip, -z_tip], [-chord / 2, 0.0, 0.0]], "wing_l")
        return [f_l, f_r]

    solver = VLMSolver(device="cpu")
    prev_cla = float("inf")
    for dih in (20.0, 25.0, 26.0, 30.0, 35.0):
        faces = _rect_wing(0.4, 0.2, dih)
        panels = extract_vlm_panels_from_faces(faces, n_span=10, n_chord=5)
        pol = solver.evaluate_mesh(faces, (0.0, 0.0, 0.0), 0.08, 0.2, 0.4, dihedral_deg=dih, n_span=10, n_chord=5)
        assert len(panels) == 50
        assert pol.valid is True
        assert 1.5 < pol.cl_alpha < prev_cla
        prev_cla = pol.cl_alpha

    # speed_mps <= 0.0 must not raise ZeroDivisionError in evaluate_mesh or solve_alpha
    flat_faces = _rect_wing(0.4, 0.2, 0.0)
    pol_ref = solver.evaluate_mesh(flat_faces, (0.0, 0.0, 0.0), 0.08, 0.2, 0.4, speed_mps=8.0)
    pol_zero = solver.evaluate_mesh(flat_faces, (0.0, 0.0, 0.0), 0.08, 0.2, 0.4, speed_mps=0.0)
    assert pol_zero.valid is True
    assert abs(pol_zero.cl_alpha - pol_ref.cl_alpha) < 1.0e-12

    panels0 = extract_vlm_panels_from_faces(flat_faces, n_span=8, n_chord=4)
    cl_z, cdi_z, cm_z, _, _ = solver.solve_alpha(panels0, None, 4.0, 0.0, (0.0, 0.0, 0.0), 0.08, 0.2, 0.4)
    cl_8, cdi_8, cm_8, _, _ = solver.solve_alpha(panels0, None, 4.0, 8.0, (0.0, 0.0, 0.0), 0.08, 0.2, 0.4)
    assert abs(cl_z - cl_8) < 1.0e-12 and abs(cdi_z - cdi_8) < 1.0e-12 and abs(cm_z - cm_8) < 1.0e-12
