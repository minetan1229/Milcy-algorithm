"""Regression tests for Ticket T-03 (PRA-03 Category A): 7-airframe suite sync, 7-fold group CV, and ar_domain."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    _predict_point,
    evaluate_calibration_kfold,
    fit_parsimonious_cfd_calibration,
)
from tools.calibrate_from_openfoam import _default_calibration_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
CAL_REPORT_PATH = REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"


def test_t03_default_calibration_suite_has_7_airframes_21_cases() -> None:
    """_default_calibration_suite() must stay synchronized with the 7-airframe, 21-case calibration report."""
    suite = _default_calibration_suite()
    cids = [cid for cid, _, _ in suite]
    assert len(suite) == 7
    assert len(set(cids)) == 7
    assert sum(len(sweeps) for _, _, sweeps in suite) == 21
    assert "cal_low_ar_dart_070" in cids
    assert "cal_low_ar_dart_080" in cids
    for cid, cfg, _ in suite:
        assert cfg.paper_gsm == pytest.approx(80.0), f"{cid}: expected paper_gsm=80.0"
        assert cfg.nose.nose_ballast_g == pytest.approx(0.0), f"{cid}: expected nose_ballast_g=0.0"

    report = json.loads(CAL_REPORT_PATH.read_text(encoding="utf-8"))
    report_cids = {str(c["candidate_id"]) for c in report["cases"]}
    assert set(cids) == report_cids


def test_t03_kfold_cv_defaults_to_leave_one_airframe_out_for_7_airframes() -> None:
    """Group CV must default to leave-one-airframe-out (7 folds for 7 airframes) and expose cv_folds."""
    true_prof = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=1.15,
        cd0_form_offset=0.014,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.62,
        cl0_bias=0.0,
        cm0_bias=0.0,
        x_ac_shift_c=0.005,
    )
    pts: list[CFDCalibrationPoint] = []
    ars = [0.70, 0.80, 0.94, 0.99, 1.04, 1.06, 1.18]
    for g_idx, ar in enumerate(ars):
        for alpha in (2.0, 6.0, 10.0):
            v_cl = 1.6 * ar / (ar + 1.0) * math.radians(alpha)
            v_cd0 = 0.010
            v_cdi = (v_cl * v_cl) / (math.pi * 0.95 * ar)
            v_cm = -0.08 * v_cl
            dummy = CFDCalibrationPoint(
                candidate_id=f"airframe_{g_idx}",
                ar=ar,
                speed_mps=8.0,
                alpha_deg=alpha,
                vlm_cl=v_cl,
                vlm_cd=v_cd0 + v_cdi,
                vlm_cm=v_cm,
                cfd_cl=0.0,
                cfd_cd=0.0,
                cfd_cm=0.0,
                vlm_cd0=v_cd0,
                vlm_cdi=v_cdi,
                vlm_x_ac_rel=-0.08,
            )
            c_cl, c_cd, c_cm = _predict_point(dummy, true_prof)
            pts.append(
                CFDCalibrationPoint(
                    candidate_id=dummy.candidate_id,
                    ar=ar,
                    speed_mps=8.0,
                    alpha_deg=alpha,
                    vlm_cl=v_cl,
                    vlm_cd=v_cd0 + v_cdi,
                    vlm_cm=v_cm,
                    cfd_cl=c_cl,
                    cfd_cd=c_cd,
                    cfd_cm=c_cm,
                    vlm_cd0=v_cd0,
                    vlm_cdi=v_cdi,
                    vlm_x_ac_rel=-0.08,
                )
            )

    cv_default = evaluate_calibration_kfold(pts, base=true_prof, reg_weight=0.05)
    assert cv_default["cv_folds"] == 7.0
    assert math.isfinite(cv_default["cv_cl_rmse"])

    cv_explicit_5 = evaluate_calibration_kfold(pts, base=true_prof, reg_weight=0.05, k_folds=5)
    assert cv_explicit_5["cv_folds"] == 5.0

    _, metrics = fit_parsimonious_cfd_calibration(pts, base=true_prof, reg_weight=0.05)
    assert metrics["cv_folds"] == 7.0


def test_t03_ar_domain_uncovered_range_computed_dynamically_and_report_synced() -> None:
    """build_ar_domain_meta must compute uncovered_low_ar_range from measured ARs and match the report."""
    from tools.calibrate_from_openfoam import build_ar_domain_meta

    meta_7 = build_ar_domain_meta([0.703, 0.796, 1.181])
    assert meta_7["measured_suite_ar_range"] == [0.703, 1.181]
    assert meta_7["uncovered_low_ar_range"] == [0.632, 0.703]

    meta_5 = build_ar_domain_meta([0.995, 1.181])
    assert meta_5["measured_suite_ar_range"] == [0.995, 1.181]
    assert meta_5["uncovered_low_ar_range"] == [0.632, 0.995]

    meta_full = build_ar_domain_meta([0.620, 1.181])
    assert meta_full["uncovered_low_ar_range"] == []

    report = json.loads(CAL_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["ar_domain"]["measured_suite_ar_range"] == [0.703, 1.181]
    assert report["ar_domain"]["uncovered_low_ar_range"] == [0.632, 0.703]
