"""Regression tests for physics peer-review audit findings (P1-1, P1-2, P2-1, P2-2, P2-4)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    _predict_point,
    fit_parsimonious_cfd_calibration,
)
from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs
from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import _clip_uv_segment
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
from milcy.origami.kernel_25d import make_reflection_matrix, matvec3
from milcy.origami.layout import compute_origami_layout_params
from tools.calibrate_from_openfoam import _default_calibration_suite


def test_p1_1_calibrate_from_openfoam_passes_vlm_x_ac_rel_and_recovers_exact_shift() -> None:
    """P1-1: tools/calibrate_from_openfoam.py must pass vlm_x_ac_rel so x_ac_shift_c is unbiased."""
    cal_src = Path("tools/calibrate_from_openfoam.py").read_text(encoding="utf-8")
    tree = ast.parse(cal_src)
    found_xac_kw = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "CFDCalibrationPoint":
            if any(kw.arg == "vlm_x_ac_rel" for kw in node.keywords):
                found_xac_kw = True
    assert found_xac_kw, "tools/calibrate_from_openfoam.py must pass vlm_x_ac_rel to CFDCalibrationPoint"

    adapter = OrigamiAdapter()
    true_prof = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.85,
        polhamus_kv=1.80,
        cd0_form_offset=0.030,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.60,
        cl0_bias=0.0,
        cm0_bias=0.0,
        x_ac_shift_c=-0.050,
    )
    raw_cal = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=0.0,
        cd0_form_offset=0.0,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.95,
        cm0_bias=0.0,
        x_ac_shift_c=0.0,
    )
    raw_vlm = VLMSolver(device="cpu", calibration=raw_cal)

    pts = []
    for cid, ccfg, sweeps in _default_calibration_suite():
        cand = adapter.compile_candidate(ccfg, candidate_id=cid, include_macro=False)
        geom = cand.geometry
        assert geom is not None
        folded = cand._folded_cache[1]
        s_ref = float(geom.planform_area_m2 or geom.wing_area_m2)
        c_ref, b_ref = float(geom.chord_m), float(geom.wingspan_m)
        ar = (b_ref * b_ref) / s_ref
        panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=12, n_chord=6)
        aic = raw_vlm._build_aic(panels)
        wake_mat = raw_vlm._build_wake_matrix(panels)

        a_probe = (-2.0, 2.0, 6.0, 10.0)
        cls_p, cms_p = [], []
        for ap in a_probe:
            vcl, _, vcm, _, _ = raw_vlm.solve_alpha(
                panels, aic, ap, 8.0, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
            )
            cls_p.append(vcl)
            cms_p.append(vcm)
        cl_sl = float(np.polyfit(np.radians(a_probe), cls_p, 1)[0])
        cm_sl = float(np.polyfit(np.radians(a_probe), cms_p, 1)[0])
        vlm_x_ac_rel = cm_sl / cl_sl

        for u, a in sweeps:
            vcl, vcdi, vcm, _, _ = raw_vlm.solve_alpha(
                panels, aic, a, u, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
            )
            re_val = u * c_ref / raw_vlm.nu
            cf_lam = 1.328 / math.sqrt(re_val)
            vw = raw_vlm._vertical_wetted_area(folded.faces)
            wr = min(max((sum(p.area for p in panels) + vw) / s_ref, 1.0), 4.5)
            vcd0 = 2.0 * cf_lam * wr
            pt_gt = CFDCalibrationPoint(
                cid, ar, u, a, vcl, vcd0 + vcdi, vcm, 0.0, 0.0, 0.0,
                reynolds=re_val, vlm_cd0=vcd0, vlm_cdi=vcdi, vlm_x_ac_rel=vlm_x_ac_rel,
            )
            gt_cl, gt_cd, gt_cm = _predict_point(pt_gt, true_prof)
            pts.append(
                CFDCalibrationPoint(
                    cid, ar, u, a, vcl, vcd0 + vcdi, vcm, gt_cl, gt_cd, gt_cm,
                    reynolds=re_val, vlm_cd0=vcd0, vlm_cdi=vcdi, vlm_x_ac_rel=vlm_x_ac_rel,
                )
            )

    fitted, metrics = fit_parsimonious_cfd_calibration(pts, reg_weight=0.0, _run_cv=False)
    assert abs(fitted.x_ac_shift_c - true_prof.x_ac_shift_c) < 1.0e-4
    assert metrics["cm_rmse"] < 1.0e-5


def test_p1_2_openfoam_lateral_moment_span_scaling_and_alpha_rotation(tmp_path: Path) -> None:
    """P1-2: parse_openfoam_force_coeffs scales by c_ref/b_ref and rotates wind-axis moments by alpha."""
    ver_src = Path("tools/verify_elites_with_cfd.py").read_text(encoding="utf-8")
    tree = ast.parse(ver_src)
    found_scaled_call = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "parse_openfoam_force_coeffs":
            kw_names = {kw.arg for kw in node.keywords}
            if {"ref_chord_m", "ref_span_m", "alpha_deg"}.issubset(kw_names):
                found_scaled_call = True
    assert found_scaled_call, "tools/verify_elites_with_cfd.py must pass ref_chord_m, ref_span_m, and alpha_deg"

    coeff_dat = tmp_path / "coefficient.dat"
    coeff_dat.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.050 0.010 0.300 0.020 -0.040 0.015\n"
        "200 0.050 0.010 0.300 0.020 -0.040 0.015\n"
        "300 0.050 0.010 0.300 0.020 -0.040 0.015\n",
        encoding="utf-8",
    )
    c_ref, b_ref, alpha_deg = 0.2732, 0.1689, 14.0
    parsed = parse_openfoam_force_coeffs(
        coeff_dat, ref_chord_m=c_ref, ref_span_m=b_ref, alpha_deg=alpha_deg
    )
    scale = c_ref / b_ref
    ca, sa = math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg))
    assert abs(parsed["cm_roll"] - scale * (-0.020 * ca + 0.015 * sa)) < 1.0e-12
    assert abs(parsed["cm_yaw"] - scale * (0.020 * sa + 0.015 * ca)) < 1.0e-12


def test_p2_1_clip_uv_segment_preserves_crease_direction_on_fold_count_6() -> None:
    """P2-1: Liang-Barsky UV segment clipping preserves exact crease direction without tilting."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.22, taper_ratio=0.40)
    )
    p = compute_origami_layout_params(cfg)
    m_crn = make_reflection_matrix(
        p.crease_l[0],
        (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
        SHEET_WIDTH_M,
        SHEET_LENGTH_M,
    )
    raw0 = matvec3(m_crn, (0.46, p.tip_v3, 1.0))[:2]
    raw1 = matvec3(m_crn, (0.49, p.tip_v3, 1.0))[:2]
    c0, c1 = _clip_uv_segment(raw0, raw1)
    assert 0.0 <= c0[0] <= 1.0 and 0.0 <= c0[1] <= 1.0
    assert 0.0 <= c1[0] <= 1.0 and 0.0 <= c1[1] <= 1.0
    v_raw = np.array([(raw1[0] - raw0[0]) * SHEET_WIDTH_M, (raw1[1] - raw0[1]) * SHEET_LENGTH_M])
    v_clp = np.array([(c1[0] - c0[0]) * SHEET_WIDTH_M, (c1[1] - c0[1]) * SHEET_LENGTH_M])
    cos_err = float(np.dot(v_raw, v_clp) / (np.linalg.norm(v_raw) * np.linalg.norm(v_clp)))
    ang_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_err))))
    assert ang_err_deg < 1.0e-6


def test_p2_2_winglet_vlm_panels_lie_on_winglet_plane() -> None:
    """P2-2: Area-weighted centroid origin places non-planar winglet panels on the winglet plane."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5, elevon_left_deg=0.0, elevon_right_deg=0.0, has_winglet=True, winglet_angle_deg=45.0)
    )
    cand = adapter.compile_candidate(cfg, include_macro=False)
    folded = cand._folded_cache[1]
    panels = extract_vlm_panels_from_faces(folded.faces, n_span=10, n_chord=5)
    rw_tris = [
        np.asarray(f.poly3d, dtype=float)
        for f in folded.faces
        if str(getattr(f, "group", "")).startswith("winglet") and np.mean(np.asarray(f.poly3d)[:, 2]) > 0.0
    ]
    assert rw_tris
    n_rw = np.cross(rw_tris[0][1] - rw_tris[0][0], rw_tris[0][2] - rw_tris[0][0])
    n_rw /= np.linalg.norm(n_rw)
    d_rw = float(np.dot(n_rw, rw_tris[0][0]))
    right_wl_panels = [p for p in panels if abs(p.normal[1]) <= 0.7 and p.collocation[2] > 0.0]
    assert right_wl_panels
    max_plane_err_m = max(abs(float(np.dot(n_rw, p.collocation)) - d_rw) for p in right_wl_panels)
    assert max_plane_err_m < 1.0e-5


def test_p2_3_physics_assumptions_doc_exists() -> None:
    """P2-3: docs/physics_assumptions.md must exist with key model & applicability sections."""
    doc_path = Path("docs/physics_assumptions.md")
    assert doc_path.exists()
    text = doc_path.read_text(encoding="utf-8")
    assert "Polhamus" in text and "Cosserat" in text and "kOmegaSSTLM" in text
