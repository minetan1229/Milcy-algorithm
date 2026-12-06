"""Regression tests for ISS-401 / ISS-504 / ISS-506: HEAD VLM x cfd_calibration.json x openfoam_calibration_report.json parity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, List

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.cfd.calibration import (
    DEFAULT_CALIBRATION_PATH,
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    evaluate_calibration_holdout,
    load_calibration_profile,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import folded_nose_thickness_m
from tools.calibrate_from_openfoam import _default_calibration_suite, compute_raw_vlm_x_ac_rel
from tools.run_openfoam_vv_suite import low_ar_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"


def test_head_vlm_matches_openfoam_calibration_report_and_config_parity() -> None:
    """Current HEAD VLM (12x6) and the fitted config must match the 15-case report (< 1e-4)."""
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    cfg_json = json.loads(DEFAULT_CALIBRATION_PATH.read_text(encoding="utf-8"))
    fitted = report["fitted_profile"]

    for key, val in fitted.items():
        if isinstance(val, (int, float)):
            assert math.isclose(float(cfg_json[key]), float(val), rel_tol=0.0, abs_tol=1.0e-12), f"Mismatch on {key}"
        else:
            assert cfg_json[key] == val, f"Mismatch on {key}"

    raw_cal = CFDCalibrationProfile(
        version="0.0-raw-uncalibrated",
        source="raw_vlm",
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=0.0,
        cd0_form_offset=0.0,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.95,
        cm0_bias=0.0,
        x_ac_shift_c=0.0,
    )
    raw_vlm = VLMSolver(device="cpu", calibration=raw_cal)
    adapter = OrigamiAdapter()
    case_lookup = {
        (str(c["candidate_id"]), float(c["speed_mps"]), float(c["alpha_deg"])): c
        for c in report["cases"]
    }
    assert int(report["total_cfd_cases"]) == 15
    assert len(case_lookup) == 15

    full_suite = list(_default_calibration_suite())
    assert sum(len(sweeps) for _, _, sweeps in full_suite) == 15
    pts: List[CFDCalibrationPoint] = []
    max_dcl = max_dcd = max_dcm = max_dxac = 0.0
    for cid, cfg, sweeps in full_suite:
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        geom = cand.geometry
        assert geom is not None
        s_ref = float(geom.planform_area_m2 or geom.wing_area_m2)
        c_ref, b_ref = float(geom.chord_m), float(geom.wingspan_m)
        ar = (b_ref * b_ref) / max(s_ref, 1.0e-4)
        rc: Any = getattr(cand, "_folded_cache", None)
        folded: Any = rc[1] if isinstance(rc, tuple) else rc
        panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=12, n_chord=6)
        aic = raw_vlm._build_aic(panels)
        wake = raw_vlm._build_wake_matrix(panels)
        x_ac = compute_raw_vlm_x_ac_rel(raw_vlm, panels, aic, wake, 8.0, geom.cg_m, s_ref, c_ref, b_ref)
        vert_wetted = raw_vlm._vertical_wetted_area(folded.faces)
        wet_ratio = min(max((sum(pn.area for pn in panels) + vert_wetted) / s_ref, 1.0), 4.5)

        for spd, alp in sweeps:
            rec = case_lookup[(cid, float(spd), float(alp))]
            v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(
                panels, aic, alp, spd, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake
            )
            re_val = spd * c_ref / raw_vlm.nu
            v_cd0 = 2.0 * (1.328 / (re_val ** 0.5)) * wet_ratio
            v_cd = v_cd0 + v_cdi

            max_dcl = max(max_dcl, abs(v_cl - float(rec["vlm_cl"])))
            max_dcd = max(max_dcd, abs(v_cd - float(rec["vlm_cd"])))
            max_dcm = max(max_dcm, abs(v_cm - float(rec["vlm_cm"])))
            max_dxac = max(max_dxac, abs(x_ac - float(rec["vlm_x_ac_rel"])))

            pts.append(
                CFDCalibrationPoint(
                    candidate_id=cid,
                    ar=ar,
                    speed_mps=spd,
                    alpha_deg=alp,
                    vlm_cl=v_cl,
                    vlm_cd=v_cd,
                    vlm_cm=v_cm,
                    cfd_cl=float(rec["cfd_cl"]),
                    cfd_cd=float(rec["cfd_cd"]),
                    cfd_cm=float(rec["cfd_cm"]),
                    reynolds=re_val,
                    layer_count=int(getattr(geom, "keel_layers", 4) or 4),
                    nose_thickness_m=folded_nose_thickness_m(float(cfg.paper_gsm), int(cfg.nose.fold_count), 0.0008),
                    ref_chord_m=c_ref,
                    vlm_cd0=v_cd0,
                    vlm_cdi=v_cdi,
                    vlm_x_ac_rel=x_ac,
                )
            )

    assert max_dcl < 1.0e-4, f"VLM CL drifted from calibration report: {max_dcl}"
    assert max_dcd < 1.0e-4, f"VLM CD drifted from calibration report: {max_dcd}"
    assert max_dcm < 1.0e-4, f"VLM Cm drifted from calibration report: {max_dcm}"
    assert max_dxac < 1.0e-4, f"VLM x_ac_rel drifted from calibration report: {max_dxac}"

    eval_metrics = evaluate_calibration_holdout(pts, load_calibration_profile())
    reported = report["after_cfd_fitted"]
    for k in ("cl_rmse", "cd_rmse", "cm_rmse", "cm_sign_agreement", "ld_spearman_rho"):
        # The report stores per-case VLM coefficients to 6 decimals; the raw
        # pointwise reconstruction is already bounded by 1e-4 above.
        metric_tol = 1.0e-4 if k in {"cl_rmse", "cd_rmse", "cm_rmse"} else 1.0e-12
        assert math.isclose(float(eval_metrics[k]), float(reported[k]), rel_tol=0.0, abs_tol=metric_tol), f"Metric {k} mismatch"


def test_iss_504_phase_b_recalibration_provenance() -> None:
    """Verify the requested 15-case Phase-B recalibration settings and convergence."""
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    prov = report["provenance"]
    assert len(prov.get("git_commit", "")) >= 7
    assert "--end-time 250" in prov["command"] and "--workers 8" in prov["command"]
    assert report["end_time"] == 250
    assert report["turbulence_model"] == "kOmegaSSTLM"
    assert int(report["total_cfd_cases"]) == 15
    assert int(report["skipped_unconverged_count"]) == 0
    assert all(case["converged"] for case in report["cases"])


def test_iss_506_low_ar_suite_remains_separate_from_phase_b_refit() -> None:
    """The optional low-AR suite remains available but is separate from this 15-case refit."""
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    low_ar_ids = {cid for cid, _, _ in low_ar_suite()}
    report_ids = {str(case["candidate_id"]) for case in report["cases"]}
    assert int(report["total_cfd_cases"]) == 15
    assert low_ar_ids == {
        "cal_low_ar_dart_070",
        "cal_low_ar_dart_080",
    }
    assert not low_ar_ids.intersection(report_ids)
