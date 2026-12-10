"""Regression tests for T011: factual parity of docs/PAPER_VERIFICATION_AND_LIMITATIONS.md."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md"
VV_REPORT_PATH = REPO_ROOT / "docs" / "data" / "cfd_vv_report.json"
CAL_REPORT_PATH = REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"
BENCH_PATH = REPO_ROOT / "docs" / "data" / "paper_benchmarks.json"


def test_t011_to02_thresholds_match_vlm_implementation() -> None:
    """TO-02 documentation must accurately describe 8mm/4mm/3mm/0.1mm thresholds."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    assert "`3 mm` 絶対最小翼弦" not in doc
    for token in ("`8 mm`", "`4 mm`", "`3 mm`", "`0.1 mm`"):
        assert token in doc, f"Missing TO-02 threshold {token}"


def test_t011_divergent_cd_gci_matches_cfd_vv_report() -> None:
    """Section 5.1 CD GCI description must match divergent/None in cfd_vv_report.json."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    vv = json.loads(VV_REPORT_PATH.read_text(encoding="utf-8"))
    cd_gci = vv["gci_asme_summary"]["cd"]
    assert cd_gci["convergence_type"] == "divergent"
    assert cd_gci["p_used"] is None
    assert cd_gci["gci_fine_pct"] is None

    assert "9.6986%" not in doc
    assert "divergent" in doc
    assert "`p_used = None`" in doc
    assert "`gci_fine_pct = None`" in doc


def test_t011_section_53_matches_loao_default_and_report() -> None:
    """Section 5.3 must consistently document k_folds=None (7-fold LOAO) and synced metrics."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    sec53 = doc.split("### 5.3 ", 1)[1].split("### 5.4 ", 1)[0]
    cal = json.loads(CAL_REPORT_PATH.read_text(encoding="utf-8"))
    after = cal["after_cfd_fitted"]

    assert "既定 `k_folds=5`" not in sec53
    assert "既定 `k_folds=None`" in sec53
    assert f"cv_folds = {int(after['cv_folds'])}" in sec53
    assert f"{after['cv_cl_rmse']:.4f}" in sec53
    assert f"{after['cv_cd_rmse']:.4f}" in sec53
    assert f"{after['cv_cm_rmse']:.5f}" in sec53
    assert f"{after['cv_ld_spearman_rho']:.3f}" in sec53


def test_t011_section_54_discloses_re_scaling_default_and_robustness_tradeoff() -> None:
    """Section 5.4 must disclose use_component_re_scaling=False and random_search robustness result."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    sec54 = doc.split("### 5.4 ", 1)[1].split("### 5.5 ", 1)[0]
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))

    assert "use_component_re_scaling=False" in sec54
    rs = bench["summary"]["random_search"]
    holm_p = float(rs["holm_adjusted_p_vs_full_robustness"])
    cliffs_d = float(rs["cliffs_delta_vs_full_robustness"])
    assert holm_p < 0.05
    assert cliffs_d < 0.0
    assert f"Holm $p = {holm_p:.4f}$" in sec54
    assert f"Cliff's $\\delta = {cliffs_d:.2f}$" in sec54
