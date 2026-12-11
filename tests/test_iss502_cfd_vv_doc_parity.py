"""Consistency tests for ISS-502: honest CFD V&V disclosure and exact JSON-to-doc parity."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md"
VV_JSON_PATH = REPO_ROOT / "docs" / "data" / "cfd_vv_report.json"
CAL_JSON_PATH = REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"


def test_iss502_cfd_vv_gci_yplus_and_thickness_parity() -> None:
    """Section 5.1 and 5.2 must transcribe exact JSON values and disclose Cm GCI & y+max."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    vv = json.loads(VV_JSON_PATH.read_text(encoding="utf-8"))

    # 1. Cm GCI, relative diff, and r21 constraint disclosed
    cm_gci = vv["gci_summary"]["cm_pitch"]
    assert f"{cm_gci['rel_diff_med_fine_pct']:.2f}%" in doc
    assert f"{cm_gci['gci_fine_pct']:.2f}" in doc
    assert f"{vv['gci_summary']['r21']:.4f}" in doc

    # 2. yplus_max disclosed for all 3 grids + unmet y+<=1 / checkMesh / pimpleFoam caveats
    for key in ("grid_coarse", "grid_medium", "grid_fine"):
        y_str = str(Decimal(str(vv["cases"][key]["yplus_max"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        assert y_str in doc
    assert "壁面最大 $y^+$" in doc
    assert "checkMesh" in doc
    assert "pimpleFoam" in doc
    assert "未取得" in doc

    # 3. Exact 5-decimal thickness sensitivity values from JSON
    thick = vv["thickness_sensitivity_u8_a6"]
    for label in ("0.4mm", "0.8mm", "2.0mm"):
        row = thick[label]
        assert f"{row['cd']:.5f}" in doc
        assert f"{row['cl']:.5f}" in doc
        assert f"{row['cm_pitch']:.5f}" in doc


def test_iss502_calibration_holdout_ar_extrapolation_and_endtime_disclosure() -> None:
    """Section 5.3 must disclose all 5 holdout metrics, AR range, and end_time=250."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    cal = json.loads(CAL_JSON_PATH.read_text(encoding="utf-8"))
    holdout = cal["leave_one_airframe_out_holdout"]

    assert f"cl_rmse = {holdout['cl_rmse']:.4f}" in doc
    assert f"cd_rmse = {holdout['cd_rmse']:.4f}" in doc
    assert f"cm_rmse = {holdout['cm_rmse']:.4f}" in doc
    assert f"ld_spearman_rho = {holdout['ld_spearman_rho']:.3f}" in doc
    assert f"cm_sign_agreement = {holdout['cm_sign_agreement'] * 100.0:.1f}%" in doc

    ars = [float(c["ar"]) for c in cal["cases"]]
    assert f"[{min(ars):.3f}, {max(ars):.3f}]" in doc
    assert "[0.75, 1.85]" in doc
    assert f"end_time = {cal['end_time']}" in doc
