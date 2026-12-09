"""Regression tests for Cluster 6 fixes (CFD tools, Sim-to-Real, Benchmarks, and Paper Docs)."""

from __future__ import annotations

import csv
import inspect
import json
from pathlib import Path

import pytest

from milcy.cfd.openfoam_case import generate_openfoam_case
from milcy.cfd.stl_export import export_candidate_to_stl, export_faces_to_stl
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from tools.analyze_sim_to_real import analyze_trials, init_template
from tools.calibrate_from_openfoam import refit_from_openfoam_report
from tools.prepare_field_test_kit import prepare_field_test_kit
import tools.run_paper_benchmarks as rpb
from tools.verify_elites_with_cfd import prepare_and_audit_elites


def test_openfoam_wall_function_mode_and_stl_default_thickness(tmp_path: Path) -> None:
    """PRANDTL P0-1 / ISSUE-2: low-layer kOmegaSSTLM auto-selects Spalding; STL default thickness is 0.0008."""
    assert inspect.signature(export_faces_to_stl).parameters["thickness_m"].default == pytest.approx(0.0008)

    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="wf-test")
    assert cand.geometry is not None
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl")

    # Coarse layers (< 10) with kOmegaSSTLM + auto -> Spalding
    c_coarse = generate_openfoam_case(
        stl_path=stl_path,
        case_dir=tmp_path / "case_coarse",
        cg_m=cand.geometry.cg_m,
        ref_area_m2=cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2,
        ref_chord_m=cand.geometry.chord_m,
        turbulence_model="kOmegaSSTLM",
        n_surface_layers=6,
    )
    assert "nutUSpaldingWallFunction" in (c_coarse / "0" / "nut").read_text(encoding="utf-8")
    assert "kqRWallFunction" in (c_coarse / "0" / "k").read_text(encoding="utf-8")

    # >= 10 layers with kOmegaSSTLM + auto -> nutLowReWallFunction
    c_fine = generate_openfoam_case(
        stl_path=stl_path,
        case_dir=tmp_path / "case_fine",
        cg_m=cand.geometry.cg_m,
        ref_area_m2=cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2,
        ref_chord_m=cand.geometry.chord_m,
        turbulence_model="kOmegaSSTLM",
        n_surface_layers=12,
    )
    assert "nutLowReWallFunction" in (c_fine / "0" / "nut").read_text(encoding="utf-8")
    assert "kLowReWallFunction" in (c_fine / "0" / "k").read_text(encoding="utf-8")


def test_refit_from_openfoam_report_geometry_mismatch_guard(tmp_path: Path) -> None:
    """PRANDTL P1-2: refit_from_openfoam_report must reject mixed legacy/HEAD geometry unless explicitly overridden."""
    repo_root = Path(__file__).resolve().parent.parent
    rep_path = repo_root / "docs" / "data" / "openfoam_calibration_report.json"
    with pytest.raises(ValueError, match="Geometry mismatch"):
        refit_from_openfoam_report(rep_path, write_config=False)

    out_path = tmp_path / "refit_override.json"
    res = refit_from_openfoam_report(
        rep_path,
        output_report_path=out_path,
        write_config=False,
        allow_geometry_mismatch=True,
    )
    assert out_path.exists()
    assert res["total_cfd_cases"] == 21


def test_verify_elites_with_cfd_latest_time_and_vlm_diff(tmp_path: Path) -> None:
    """PRANDTL P1-5: verify_elites_with_cfd uses 12 layers, latest time coeff, and computes VLM vs CFD diffs."""
    cfg = ParametricOrigamiConfig()
    summary = {
        "top_results": [
            {
                "candidate_id": "elite_test_01",
                "config": cfg.to_dict(),
                "vlm_polar": {},
            }
        ]
    }
    summary_json = tmp_path / "summary.json"
    summary_json.write_text(json.dumps(summary), encoding="utf-8")

    cfd_root = tmp_path / "cfd_audit"
    rep1 = prepare_and_audit_elites(
        summary_json=summary_json,
        cfd_root=cfd_root,
        top_k=1,
        alphas_deg=[4.0],
        speeds_mps=[8.0],
    )
    case_dir = Path(rep1["elites"][0]["cases"][0]["case_dir"])
    shm = (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "nSurfaceLayers 12;" in shm

    # Inject a converged forceCoeffs file at time 200 (newer than 0)
    coeff_200 = case_dir / "postProcessing" / "forceCoeffs" / "200" / "coefficient.dat"
    coeff_200.parent.mkdir(parents=True, exist_ok=True)
    rows_str = "\n".join(f"{100 + i * 10} 0.0300 0.0 0.1200 0.0 -0.0100 0.0" for i in range(12))
    coeff_200.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n" + rows_str + "\n",
        encoding="utf-8",
    )

    rep2 = prepare_and_audit_elites(
        summary_json=summary_json,
        cfd_root=cfd_root,
        top_k=1,
        alphas_deg=[4.0],
        speeds_mps=[8.0],
    )
    case_rec = rep2["elites"][0]["cases"][0]
    assert case_rec["converged"] is True
    assert case_rec["diff_vlm_minus_cfd"] is not None
    assert "d_cl" in case_rec["diff_vlm_minus_cfd"]
    assert rep2["overall_audit_summary"]["n_completed"] == 1
    assert rep2["overall_audit_summary"]["rmse_cl"] is not None


def test_analyze_sim_to_real_suppresses_pooled_composite_spearman(tmp_path: Path) -> None:
    """C-11: when pooled_speed_confounded=True, top-level composite_score_spearman must be None."""
    csv_both = tmp_path / "both.csv"
    init_template(csv_both, trials_per_design=2, speed_class="both", duration_s=1.0, include_stage4=False)
    rows = list(csv.DictReader(csv_both.open("r", encoding="utf-8", newline="")))
    for r in rows:
        r["measured_distance_m"] = r["sim_distance_m"]
    with csv_both.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rep = analyze_trials(csv_both, bootstrap=50, seed=42)
    assert rep["agreement"]["pooled_speed_confounded"] is True
    assert rep["agreement"]["composite_score_spearman"] is None
    assert rep["by_speed_class"]["low_6ms"]["agreement"]["composite_score_spearman"] is not None


def test_run_paper_benchmarks_yaml_ssot_and_md_holm_cliffs(tmp_path: Path) -> None:
    """C-12: BENCHMARK_SSOT/SURROGATE_SSOT loaded from YAML and MD table includes Holm adj-p & Cliff's delta."""
    assert rpb.BENCHMARK_SSOT["duration_s"] == pytest.approx(6.0)
    assert rpb.SURROGATE_SSOT["oversample"] == 3

    out_dir = tmp_path / "bench_out"
    rpb.run_paper_benchmarks(
        seeds=(42, 43),
        iterations=1,
        bootstrap_count=2,
        mcts_iterations=2,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "random_search"),
        output_dir=out_dir,
    )
    md_text = (out_dir / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Holm adj-p" in md_text
    assert "Cliff's delta" in md_text


def test_prepare_field_test_kit_4v4_and_no_duplicate_manual_png(tmp_path: Path) -> None:
    """EULER ISSUE-1: --n-refs 4 --n-elites 4 yields 8 planes without pilot note and no *_manual.png duplicates."""
    kit_4v4 = tmp_path / "kit_4v4"
    m_4v4 = prepare_field_test_kit(
        output_dir=kit_4v4,
        iterations=0,
        seed=42,
        duration_s=1.0,
        throws_per_plane=2,
        dpi=72,
        render_sheets=True,
        n_refs=4,
        n_elites=4,
    )
    assert len(m_4v4["planes"]) == 8
    assert not list(kit_4v4.glob("*_manual.png"))
    assert len(list(kit_4v4.glob("*_manual_page2.png"))) == 8
    proto_4v4 = (kit_4v4 / "FIELD_TEST_PROTOCOL.md").read_text(encoding="utf-8")
    assert "パイロット専用" not in proto_4v4

    kit_3v2 = tmp_path / "kit_3v2"
    prepare_field_test_kit(
        output_dir=kit_3v2,
        iterations=0,
        seed=42,
        duration_s=1.0,
        throws_per_plane=2,
        render_sheets=False,
        n_refs=3,
        n_elites=2,
    )
    proto_3v2 = (kit_3v2 / "FIELD_TEST_PROTOCOL.md").read_text(encoding="utf-8")
    assert "パイロット専用" in proto_3v2


def test_docs_and_vv_report_divergent_cd_gci_and_7fold_parity() -> None:
    """PRANDTL P1-1/P1-3/P1-4/P1-6 & EULER P0-1b/P1-2/P1-3 doc & JSON parity."""
    repo_root = Path(__file__).resolve().parent.parent
    vv = json.loads((repo_root / "docs" / "data" / "cfd_vv_report.json").read_text(encoding="utf-8"))
    assert vv["gci_asme_summary"]["cd"]["convergence_type"] == "divergent"
    assert vv["gci_asme_summary"]["cd"]["p_used"] is None
    assert vv["gci_asme_summary"]["cd"]["extrapolated_fine"] is None
    assert vv["gci_asme_summary"]["cd"]["gci_fine_pct"] is None
    assert vv["yplus_sensitivity_vs_grid_fine"]["comparable"] is False
    assert vv["yplus_sensitivity_vs_grid_fine"]["geometry_mismatch"] is True

    doc = (repo_root / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    assert "0.8182" in doc
    assert "-17.1%" in doc
    assert "415.26" in doc
    assert "3.5g" in doc
    assert "du < 1 mm" in doc
    assert "GCI 算出不可: `N/A`" in doc
