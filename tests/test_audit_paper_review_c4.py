"""Regression tests for Cluster 04 audit tickets (T-10, T-11, T-12)."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest

from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    evaluate_calibration_holdout,
    fit_calibration_from_cfd_dataset,
    fit_parsimonious_cfd_calibration,
)
from milcy.cfd.stl_export import export_candidate_to_stl, export_faces_to_stl

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# T-10: 0.8 mm STL thickness default & CFD calibration dataset validation
# ---------------------------------------------------------------------------
def test_t10_stl_default_thickness_unified_to_0_8mm() -> None:
    sig_faces = inspect.signature(export_faces_to_stl)
    sig_cand = inspect.signature(export_candidate_to_stl)
    assert math.isclose(sig_faces.parameters["thickness_m"].default, 0.0008, abs_tol=1.0e-12)
    assert math.isclose(sig_cand.parameters["thickness_m"].default, 0.0008, abs_tol=1.0e-12)

    cli_src = (REPO_ROOT / "tools" / "export_origami_stl.py").read_text(encoding="utf-8")
    tree = ast.parse(cli_src)
    found_default = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--thickness-mm":
                for kw in node.keywords:
                    if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                        found_default = kw.value.value
    assert found_default is not None
    assert math.isclose(float(found_default), 0.8, abs_tol=1.0e-12)


def test_t10_fit_calibration_rejects_nonfinite_points() -> None:
    pt_ok = CFDCalibrationPoint("p1", 0.9, 8.0, 4.0, 0.25, 0.04, -0.02, 0.22, 0.05, -0.015)
    pt_nan = CFDCalibrationPoint("p2", 0.9, 8.0, 4.0, 0.25, 0.04, -0.02, float("nan"), 0.05, -0.015)
    with pytest.raises(ValueError, match="Non-finite calibration point field"):
        fit_calibration_from_cfd_dataset([pt_nan, pt_ok])


def test_t10_parsimonious_fit_rejects_unknown_active_params() -> None:
    pt_ok = CFDCalibrationPoint("p1", 0.9, 8.0, 4.0, 0.25, 0.04, -0.02, 0.22, 0.05, -0.015)
    with pytest.raises(ValueError, match="Unknown active_params"):
        fit_parsimonious_cfd_calibration([pt_ok, pt_ok, pt_ok], active_params=("nonexistent_param",))


def test_t10_evaluate_calibration_holdout_handles_nonfinite_cleanly() -> None:
    pt_ok = CFDCalibrationPoint("p1", 0.9, 8.0, 4.0, 0.25, 0.04, -0.02, 0.22, 0.05, -0.015)
    pt_nan = CFDCalibrationPoint("p2", 0.9, 8.0, 4.0, 0.25, 0.04, -0.02, float("nan"), 0.05, -0.015)
    prof = CFDCalibrationProfile()

    res_all_nan = evaluate_calibration_holdout([pt_nan], prof)
    assert res_all_nan["count"] == 0.0
    assert math.isnan(res_all_nan["cl_rmse"])
    assert math.isnan(res_all_nan["cm_sign_agreement"])

    res_mixed = evaluate_calibration_holdout([pt_nan, pt_ok], prof)
    assert res_mixed["count"] == 1.0
    assert math.isfinite(res_mixed["cl_rmse"])
    assert math.isfinite(res_mixed["cd_rmse"])
    assert math.isfinite(res_mixed["cm_rmse"])
