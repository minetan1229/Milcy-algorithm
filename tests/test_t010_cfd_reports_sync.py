"""Regression tests for T010: sync cfd_vv_report.json and openfoam_calibration_report.json with current code contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from milcy.cfd.calibration import load_calibration_profile
from tools.calibrate_from_openfoam import refit_from_openfoam_report
from tools.run_openfoam_vv_suite import compute_asme_gci

REPO_ROOT = Path(__file__).resolve().parents[1]
VV_REPORT_PATH = REPO_ROOT / "docs" / "data" / "cfd_vv_report.json"
CAL_REPORT_PATH = REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"
CAL_CONFIG_PATH = REPO_ROOT / "config" / "cfd_calibration.json"


def test_t010_cfd_vv_report_gci_asme_summary_matches_compute_asme_gci() -> None:
    """All gci_asme_summary metrics (including divergent cd) must match current compute_asme_gci()."""
    vv = json.loads(VV_REPORT_PATH.read_text(encoding="utf-8"))
    cases = vv["cases"]
    c = cases["grid_coarse_asme"]
    m = cases["grid_medium_asme"]
    f = cases["grid_yplus_refined"]
    r32 = (m["cells"] / c["cells"]) ** (1.0 / 3.0)
    r21 = (f["cells"] / m["cells"]) ** (1.0 / 3.0)

    for metric in ("cl", "cd", "cm_pitch"):
        expected = compute_asme_gci(c[metric], m[metric], f[metric], r32, r21)
        assert vv["gci_asme_summary"][metric] == expected

    cd_gci = vv["gci_asme_summary"]["cd"]
    assert cd_gci["convergence_type"] == "divergent"
    assert cd_gci["p_obs"] is None
    assert cd_gci["p_used"] is None
    assert cd_gci["extrapolated_fine"] is None
    assert cd_gci["gci_fine_pct"] is None


def test_t010_openfoam_calibration_report_loao_cv_and_config_sync(tmp_path: Path) -> None:
    """openfoam_calibration_report.json must match config/cfd_calibration.json and default 7-fold LOAO CV."""
    report = json.loads(CAL_REPORT_PATH.read_text(encoding="utf-8"))
    cfg = load_calibration_profile(CAL_CONFIG_PATH).to_dict()
    assert report["fitted_profile"] == cfg

    after = report["after_cfd_fitted"]
    assert after["cv_folds"] == 7.0
    assert after["cv_folds_used"] == 7.0

    recomputed = refit_from_openfoam_report(
        CAL_REPORT_PATH,
        output_report_path=tmp_path / "refit_check.json",
        write_config=False,
    )
    ref_after = recomputed["after_cfd_fitted"]
    for key in (
        "cv_folds",
        "cv_folds_used",
        "cv_cl_rmse",
        "cv_cd_rmse",
        "cv_cm_rmse",
        "cv_ld_spearman_rho",
    ):
        assert after[key] == pytest.approx(ref_after[key], rel=1e-9, abs=1e-12)
