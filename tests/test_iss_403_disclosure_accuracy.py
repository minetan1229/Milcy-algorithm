"""Regression tests for ISS-403: mechanical disclosure check on docs/PAPER_VERIFICATION_AND_LIMITATIONS.md."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md"
VV_PATH = REPO_ROOT / "docs" / "data" / "cfd_vv_report.json"
CAL_PATH = REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"


def test_vv_gci_cm_and_yplus_disclosed_without_cherry_picking() -> None:
    """PAPER_VERIFICATION_AND_LIMITATIONS.md must disclose Cm GCI, r21<1.3, oscillatory CD, and y+ avg/max."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    vv = json.loads(VV_PATH.read_text(encoding="utf-8"))

    # Cm grid dependence & GCI must not be omitted
    cm_rel = f"{vv['gci_summary']['cm_pitch']['rel_diff_med_fine_pct']:.2f}%"
    cm_gci = f"{vv['gci_summary']['cm_pitch']['gci_fine_pct']:.2f}%"
    assert cm_rel in doc, f"Missing Cm relative diff {cm_rel} in {DOC_PATH}"
    assert cm_gci in doc, f"Missing Cm GCI {cm_gci} in {DOC_PATH}"

    # ASME V&V 20 / Roache GCI caveats: r21 < 1.3, assumed p=2.0, oscillatory CD
    r21_str = f"{vv['gci_summary']['r21']:.4f}"
    assert r21_str in doc, f"Missing r21={r21_str} disclosure"
    assert "1.3" in doc and "p = 2.0" in doc
    assert "-0.0688" in doc, "Missing oscillatory CD convergence ratio R=-0.0688"

    # Fine-grid y+ avg and max must both be disclosed alongside kOmegaSSTLM y+<=1 non-attainment
    fine = vv["cases"]["grid_fine"]
    assert f"{fine['yplus_avg']:.2f}" in doc, "Missing Fine grid yplus_avg"
    assert f"{fine['yplus_max']:.2f}" in doc, "Missing Fine grid yplus_max"


def test_calibration_holdout_all_five_metrics_and_deferred_tradeoffs_disclosed() -> None:
    """PAPER_VERIFICATION_AND_LIMITATIONS.md must disclose all 5 holdout metrics and isolated tradeoffs."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    ho = cal["leave_one_airframe_out_holdout"]

    assert f"{ho['cl_rmse']:.4f}" in doc, "Missing holdout cl_rmse"
    assert f"{ho['cd_rmse']:.4f}" in doc, "Missing holdout cd_rmse"
    assert f"{ho['cm_rmse']:.4f}" in doc, "Missing holdout cm_rmse"
    assert f"{ho['ld_spearman_rho']:.3f}" in doc, "Missing holdout ld_spearman_rho"
    assert f"{ho['cm_sign_agreement'] * 100.0:.1f}%" in doc, "Missing holdout cm_sign_agreement"

    # Deferred tradeoffs (ISS-102 elevon slit, ISS-105 Part B multi-shell STL, ISS-404 portrait A4 AR ceiling)
    assert "allow_elevon_slit=True" in doc
    assert "stl_export.py" in doc
    assert "[0.632, 1.210]" in doc


def test_iss_509_pimple_and_asme_gci_disclosed_without_raw_tabs() -> None:
    """PAPER_VERIFICATION_AND_LIMITATIONS.md must disclose OpenFOAM-v2512 pimple, ASME GCI, limitations, and have 0 tabs."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    assert "\t" not in doc, "Raw tab character found in PAPER_VERIFICATION_AND_LIMITATIONS.md"

    vv = json.loads(VV_PATH.read_text(encoding="utf-8"))
    gci_asme = vv["gci_asme_summary"]
    assert f"{gci_asme['r32']:.4f}" in doc
    assert f"{gci_asme['r21']:.4f}" in doc
    assert f"{gci_asme['cl']['gci_fine_pct']:.2f}%" in doc
    assert f"{gci_asme['cd']['gci_fine_pct']:.2f}%" in doc
    assert f"{gci_asme['cm_pitch']['gci_fine_pct']:.2f}%" in doc

    pimple = vv["cases"]["a12_pimple_unsteady"]
    assert f"{pimple['cl']:.5f}" in doc
    assert f"{pimple['cd']:.5f}" in doc
    assert f"{pimple['cm_pitch']:.5f}" in doc
    assert "mesh_ok=false" in doc
    assert "1,359" in doc or "1359" in doc
    assert "CSG" in doc


def test_iss_401_paper_benchmarks_json_doc_sync() -> None:
    """ISS-401: PAPER_VERIFICATION_AND_LIMITATIONS.md §3/§5.5 must match docs/data/paper_benchmarks.json 1-to-1."""
    pb_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.json"
    pb = json.loads(pb_path.read_text(encoding="utf-8"))
    doc = DOC_PATH.read_text(encoding="utf-8")

    # Provenance & reproduction command
    commit12 = pb["provenance"]["git_commit"][:12]
    iters = int(pb["iterations"])
    assert commit12 in doc, f"Missing paper_benchmarks commit {commit12}"
    assert f"--iterations {iters}" in doc, f"Missing --iterations {iters} in §3"
    assert "--iterations 60" not in doc

    # Reference hand-designed baselines (Stage-2 composite score)
    for name, entry in pb["reference_hand_designs"].items():
        val = f"{name}={entry['composite_score']:.4f}"
        assert val in doc, f"Missing reference baseline {val}"

    # All 4 variants' summary metrics
    for variant, s in pb["summary"].items():
        row_tokens = (
            f"`{variant}`",
            f"{s['best_score']['mean']:.3f} ± {s['best_score']['std']:.3f}",
            f"{s['qd_score']['mean']:.3f} ± {s['qd_score']['std']:.3f}",
            f"{s['stage4_robustness']['mean']:.3f} ± {s['stage4_robustness']['std']:.3f}",
            f"{s['coverage']['mean']:.3f}",
            f"{s['physical_evals']['mean']:.1f}",
            f"{s['wall_time_s']['mean']:.2f}",
        )
        for tok in row_tokens:
            assert tok in doc, f"Missing {variant} metric token '{tok}' in {DOC_PATH}"

    # Holm-corrected Mann-Whitney U p-values & Stage-4 ISS-204 provenance boundary
    assert f"{pb['summary']['no_surrogate']['mannwhitney_p_holm_best']:.4f}" in doc
    assert f"{pb['summary']['random_search']['mannwhitney_p_holm_best']:.4f}" in doc
    assert f"{pb['summary']['random_search']['mannwhitney_p_holm_qd']:.4f}" in doc
    assert f"{pb['summary']['random_search']['mannwhitney_p_holm_stage4']:.4f}" in doc
    assert f"{pb['summary']['no_perturbation']['mannwhitney_p_holm_best']:.4f}" in doc
    assert "ISS-204" in doc
    assert "0.002306" not in doc and "0.000738" not in doc


def test_iss402_cv_disclosure_and_uncovered_low_ar_consistency() -> None:
    """ISS-402: CV metrics in PAPER_VERIFICATION_AND_LIMITATIONS.md must match 5-fold Group CV in JSON, and uncovered_low_ar_range must match measured_suite_ar_range."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    ar_dom = cal["ar_domain"]
    measured_lo = float(ar_dom["measured_suite_ar_range"][0])
    assert ar_dom["uncovered_low_ar_range"] == [0.632, measured_lo]
    assert ar_dom["uncovered_low_ar_range"] != [0.63, 0.99]

    after = cal["after_cfd_fitted"]
    assert f"5-fold Group CV: `{after['cv_cl_rmse']:.4f}`" in doc
    assert f"5-fold Group CV: `{after['cv_cd_rmse']:.4f}`" in doc
    assert f"5-fold Group CV: `{after['cv_cm_rmse']:.4f}`" in doc
    assert f"5-fold Group CV: `{after['cv_ld_spearman_rho']:.3f}`" in doc


def test_iss407_readme_and_stl_export_honest_disclosure_and_links() -> None:
    """ISS-407 (+ user decision 1,a): README and stl_export docstrings must not claim watertight single-manifold STL and must link verification docs/tools."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "水密薄肉 STL" not in readme
    assert "薄肉重畳閉角柱 STL（非単一多様体）" in readme
    for ref in (
        "docs/PAPER_VERIFICATION_AND_LIMITATIONS.md",
        "tools/run_paper_benchmarks.py",
        "tools/run_openfoam_vv_suite.py",
        "tools/analyze_sim_to_real.py",
    ):
        assert ref in readme, f"Missing verification reference {ref} in README.md"

    stl_src = (REPO_ROOT / "milcy" / "cfd" / "stl_export.py").read_text(encoding="utf-8")
    assert "watertight" not in stl_src.lower()
    assert "non-single-manifold" in stl_src
