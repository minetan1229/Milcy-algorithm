"""Regression tests for Audit T-01: VLM NaN/Inf guard, batch scale parity, Z-translation invariance, and perf."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from milcy.aero.vlm import VLMPanel, VLMSolver, extract_vlm_panels_from_faces
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome
from tools.run_paper_benchmarks import reference_hand_designs


def _sample_airframe():
    adapter = OrigamiAdapter()
    cfg = reference_hand_designs()["ref_balanced_glider"]
    cand = adapter.compile_candidate(cfg)
    pattern = fold_genome(cand.raw_genome, paper_gsm=float(cfg.paper_gsm))
    return pattern.faces, cand.geometry, cfg


def test_t01_f01_nan_inf_vertex_rejected():
    """F-01 [P0]: Any NaN/Inf vertex in mesh must be rejected with valid=False, never silently skipped."""
    faces, geom, cfg = _sample_airframe()
    solver = VLMSolver()
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        corrupted = []
        for idx, f in enumerate(faces):
            poly = [tuple(p) for p in f.poly3d]
            if idx == 0:
                poly[0] = (bad_val, poly[0][1], poly[0][2])
            corrupted.append(SimpleNamespace(poly3d=poly, group=getattr(f, "group", "wing")))
        assert extract_vlm_panels_from_faces(corrupted, n_span=8, n_chord=4) == []
        polar = solver.evaluate_mesh(
            faces=corrupted,
            cg_m=geom.cg_m,
            ref_area_m2=geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=8.0,
            dihedral_deg=cfg.wing.dihedral_deg,
            n_span=8,
            n_chord=4,
        )
        assert polar.valid is False
        assert polar.panel_count == 0


def test_t01_e02_vn01_solve_alphas_batch_microscale_parity_and_nonpositive_guard():
    """E-02/VN-01 [P1]: solve_alphas_batch must match solve_alpha at micro-scale and reject non-positive ref dims."""
    solver = VLMSolver()
    panels = [
        VLMPanel(
            bound_a=np.array([0.0, 0.0, -5e-4]),
            bound_b=np.array([0.0, 0.0, 0.0]),
            collocation=np.array([-5e-4, 0.0, -2.5e-4]),
            normal=np.array([0.0, 1.0, 0.0]),
            area=5e-7,
            chord=1e-3,
        ),
        VLMPanel(
            bound_a=np.array([0.0, 0.0, 0.0]),
            bound_b=np.array([0.0, 0.0, 5e-4]),
            collocation=np.array([-5e-4, 0.0, 2.5e-4]),
            normal=np.array([0.0, 1.0, 0.0]),
            area=5e-7,
            chord=1e-3,
        ),
    ]
    s_ref = 1.0e-6
    c_ref = 1.0e-3
    b_ref = 1.0e-3
    cg = (0.0, 0.0, 0.0)
    single = solver.solve_alpha(panels, None, 6.0, 8.0, cg, s_ref, c_ref, b_ref)
    b_cls, b_cdis, b_cms, b_rolls, b_yaws = solver.solve_alphas_batch(
        panels, None, [6.0], 8.0, cg, s_ref, c_ref, b_ref
    )
    batch = (b_cls[0], b_cdis[0], b_cms[0], b_rolls[0], b_yaws[0])
    for a, b in zip(single, batch):
        assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), f"single={single} vs batch={batch}"

    with pytest.raises(ValueError):
        solver.solve_alphas_batch(panels, None, [6.0], 8.0, cg, 0.0, c_ref, b_ref)
    with pytest.raises(ValueError):
        solver.solve_alphas_batch(panels, None, [6.0], 8.0, cg, s_ref, -1.0, b_ref)
    with pytest.raises(ValueError):
        solver.solve_alphas_batch(panels, None, [6.0], 8.0, cg, s_ref, c_ref, float("nan"))


def test_t01_e01_z_translation_invariance():
    """E-01 [P1]: Shifting mesh and CG by constant dz must leave VLM polar invariant."""
    faces, geom, cfg = _sample_airframe()
    solver = VLMSolver()
    p0 = solver.evaluate_mesh(
        faces=faces,
        cg_m=geom.cg_m,
        ref_area_m2=geom.wing_area_m2,
        ref_chord_m=geom.chord_m,
        ref_span_m=geom.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=cfg.wing.dihedral_deg,
        n_span=8,
        n_chord=4,
    )
    dz = 5.0
    shifted_faces = [
        SimpleNamespace(
            poly3d=[(p[0], p[1], p[2] + dz) for p in f.poly3d],
            group=getattr(f, "group", "wing"),
        )
        for f in faces
    ]
    shifted_cg = (geom.cg_m[0], geom.cg_m[1], geom.cg_m[2] + dz)
    p1 = solver.evaluate_mesh(
        faces=shifted_faces,
        cg_m=shifted_cg,
        ref_area_m2=geom.wing_area_m2,
        ref_chord_m=geom.chord_m,
        ref_span_m=geom.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=cfg.wing.dihedral_deg,
        n_span=8,
        n_chord=4,
    )
    assert p0.valid and p1.valid
    assert p0.panel_count == p1.panel_count
    for field in ("cl0", "cl_alpha", "cm0", "cm_alpha", "cd0", "cn_beta", "cy_beta", "cl_beta"):
        assert math.isclose(getattr(p0, field), getattr(p1, field), rel_tol=1e-7, abs_tol=1e-8), (
            f"{field}: {getattr(p0, field)} vs {getattr(p1, field)}"
        )
