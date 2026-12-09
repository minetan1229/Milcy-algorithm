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


# ---------------------------------------------------------------------------
# T-11: Stage 4 12x6 VLM grid alignment, Holm/Cliff's-d MD, & NaN CI guard
# ---------------------------------------------------------------------------
def test_t11_tools_pass_12x6_vlm_grid_to_robustness_evaluator() -> None:
    for rel_path in (
        "tools/run_paper_benchmarks.py",
        "tools/analyze_sim_to_real.py",
        "tools/prepare_field_test_kit.py",
    ):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "RobustnessEvaluator"
        ]
        assert calls, f"Expected RobustnessEvaluator call in {rel_path}"
        for call in calls:
            kws = {kw.arg: kw.value for kw in call.keywords if kw.arg}
            assert "n_span" in kws and isinstance(kws["n_span"], ast.Constant) and kws["n_span"].value == 12, rel_path
            assert "n_chord" in kws and isinstance(kws["n_chord"], ast.Constant) and kws["n_chord"].value == 6, rel_path


def test_t11_paper_benchmarks_md_includes_holm_and_cliffs_delta(tmp_path: Path) -> None:
    from tools.run_paper_benchmarks import run_paper_benchmarks

    run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=1,
        mcts_iterations=2,
        batch_size=2,
        duration_s=1.5,
        variants=("full_milcy", "random_search"),
        output_dir=tmp_path,
    )
    md_text = (tmp_path / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Holm" in md_text
    assert "Cliff" in md_text


def test_t11_sim_to_real_nan_bootstrap_and_empty_stats_guards() -> None:
    import numpy as np
    import tools.analyze_sim_to_real as s2r

    lo, hi, n_ok = s2r._bootstrap_spearman_ci(
        np.array([1.0, float("nan"), 3.0, 4.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
    )
    assert math.isnan(lo) and math.isnan(hi) and n_ok == 0

    ba_empty = s2r._bland_altman(np.array([]), np.array([]))
    assert all(math.isfinite(v) for v in ba_empty.values())

    err_empty = s2r._error_metrics(np.array([]), np.array([]))
    assert all(math.isfinite(v) for v in err_empty.values())


# ---------------------------------------------------------------------------
# T-12: PAPER_VERIFICATION_AND_LIMITATIONS.md sync (GCI None, LOOCV, VLM grid)
# ---------------------------------------------------------------------------
def test_t12_paper_doc_syncs_divergent_gci_loocv_default_and_vlm_sensitivity() -> None:
    doc = (REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")

    # 1. Divergent CD GCI (R = 17.245) must disclose HEAD compute_asme_gci fail-closed None
    assert "compute_asme_gci" in doc
    assert "None" in doc and "17.245" in doc

    # 2. Calibration default k_folds=None (7-fold LOOCV) synced alongside historical 5-fold report
    assert "k_folds=None" in doc
    assert "既定 `k_folds=5`" not in doc

    # 3. VLM Cm_alpha grid sensitivity (12x6 -> 16x8) disclosed
    assert "12x6" in doc or "12×6" in doc
    assert "16x8" in doc or "16×8" in doc
    assert "C_{m_\\alpha}" in doc or "Cm_alpha" in doc
