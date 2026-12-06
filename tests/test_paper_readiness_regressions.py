"""Regression tests for paper-readiness physics audit fixes (SSOT, CFD gate, aeroelasticity, benchmarks)."""

from __future__ import annotations

import math
from pathlib import Path

from milcy.aero.aero_model import evaluate_attached_aero, low_ar_cl_scale, polhamus_kv_effective
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    _predict_point,
    fit_parsimonious_cfd_calibration,
    load_calibration_profile,
)
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from tools.calibrate_from_openfoam import (
    _default_calibration_suite,
    build_calibration_point_from_vlm_cfd,
    compute_raw_vlm_x_ac_rel,
)
from tools.run_paper_benchmarks import run_paper_benchmarks


def test_calibration_point_passes_vlm_x_ac_rel_and_matches_6dof_cm_vortex_sign() -> None:
    """Calibration point must carry vlm_x_ac_rel so cm_vortex matches 6DoF sign and magnitude."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=1.2),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5, elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="ssot-check")
    geom = cand.geometry
    assert geom is not None
    s_ref = float(geom.planform_area_m2 or geom.wing_area_m2)
    c_ref = float(geom.chord_m)
    b_ref = float(geom.wingspan_m)
    ar = (b_ref * b_ref) / s_ref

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
    folded = cand._folded_cache[1]
    panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=12, n_chord=6)
    aic = raw_vlm._build_aic(panels)
    wake_mat = raw_vlm._build_wake_matrix(panels)

    vlm_x_ac_rel = compute_raw_vlm_x_ac_rel(
        raw_vlm, panels, aic, wake_mat, 8.0, geom.cg_m, s_ref, c_ref, b_ref
    )
    assert vlm_x_ac_rel < -0.05

    v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(
        panels, aic, 10.0, 8.0, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
    )
    pt = build_calibration_point_from_vlm_cfd(
        candidate_id="ssot-check",
        ar=ar,
        speed_mps=8.0,
        alpha_deg=10.0,
        v_cl=v_cl,
        v_cd0_raw=0.012,
        v_cdi=v_cdi,
        v_cm=v_cm,
        vlm_x_ac_rel=vlm_x_ac_rel,
        cfd={"cl": 0.4, "cd": 0.1, "cm_pitch": -0.05, "converged": 1.0},
        reynolds=8.0 * c_ref / raw_vlm.nu,
        layer_count=4,
        nose_thickness_m=0.002,
        ref_chord_m=c_ref,
    )
    assert pt is not None
    assert pt.vlm_x_ac_rel == vlm_x_ac_rel

    prof = load_calibration_profile()
    _, _, pred_cm = _predict_point(pt, prof)
    cl_scale = low_ar_cl_scale(ar, prof.low_ar_cl_alpha_blend)
    kv_eff = polhamus_kv_effective(ar, prof.polhamus_kv)
    cl_lin = v_cl * cl_scale + prof.cl0_bias
    cm_lin = v_cm * cl_scale + prof.cm0_bias + prof.x_ac_shift_c * cl_lin
    _, cl_vortex, _, cm_6dof = evaluate_attached_aero(
        alpha=math.radians(10.0),
        cl_lin=cl_lin,
        cm_lin=cm_lin,
        cd0=0.05,
        induced_k=0.5,
        polhamus_kv=kv_eff,
        x_ac_rel=vlm_x_ac_rel + prof.x_ac_shift_c,
        polhamus_cm_coeff=0.08,
    )
    assert cl_vortex > 0.0
    assert abs(pred_cm - cm_6dof) < 1.0e-12
    # Both calibration and 6DoF produce a stabilizing (nose-down) vortex moment for forward CG
    assert (pred_cm - cm_lin) < 0.0


def test_calibration_point_rejects_unconverged_cfd_runs() -> None:
    """Unconverged OpenFOAM runs (converged < 0.5) must be rejected when require_converged=True."""
    pt_bad = build_calibration_point_from_vlm_cfd(
        candidate_id="unconv",
        ar=1.0,
        speed_mps=8.0,
        alpha_deg=6.0,
        v_cl=0.25,
        v_cd0_raw=0.01,
        v_cdi=0.02,
        v_cm=-0.03,
        vlm_x_ac_rel=-0.12,
        cfd={"cl": 0.28, "cd": 0.07, "cm_pitch": -0.04, "converged": 0.0},
        reynolds=1.0e5,
        layer_count=4,
        nose_thickness_m=0.002,
        ref_chord_m=0.25,
        require_converged=True,
    )
    assert pt_bad is None


def test_calibration_suite_and_active_bound_diagnostics() -> None:
    """Default CFD suite must include >=5 diverse airframes (15 points) and report active_bound_count."""
    suite = _default_calibration_suite()
    assert len(suite) >= 5
    assert sum(len(sweeps) for _, _, sweeps in suite) >= 15

    # Interior synthetic optimum -> active_bound_count == 0
    true_prof = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.85,
        polhamus_kv=1.20,
        cd0_form_offset=0.020,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.70,
        x_ac_shift_c=-0.03,
    )
    pts = []
    for i, (ar, al, vcl) in enumerate(
        [(0.7, 3.0, 0.16), (0.7, 9.0, 0.48), (1.0, 4.0, 0.25), (1.0, 10.0, 0.62), (1.3, 6.0, 0.42)]
    ):
        vcd0 = 0.012
        vcdi = (vcl * vcl) / (math.pi * 0.85 * ar)
        p0 = CFDCalibrationPoint(
            f"c{i}", ar, 8.0, al, vcl, vcd0 + vcdi, -0.15 * vcl, 0.0, 0.0, 0.0,
            vlm_cd0=vcd0, vlm_cdi=vcdi, vlm_x_ac_rel=-0.15,
        )
        c_cl, c_cd, c_cm = _predict_point(p0, true_prof)
        pts.append(
            CFDCalibrationPoint(
                f"c{i}", ar, 8.0, al, vcl, vcd0 + vcdi, -0.15 * vcl, c_cl, c_cd, c_cm,
                vlm_cd0=vcd0, vlm_cdi=vcdi, vlm_x_ac_rel=-0.15,
            )
        )
    _, metrics = fit_parsimonious_cfd_calibration(pts, reg_weight=0.005, _run_cv=False)
    assert metrics["active_bound_count"] == 0.0


def test_aeroelastic_foreshortening_feedback_in_benchmark() -> None:
    """High-flex wing (60 gsm) must experience greater foreshortening drag penalty than stiff wing (200 gsm)."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, device="cpu")
    cfg_soft = ParametricOrigamiConfig(paper_gsm=60.0)
    cfg_stiff = ParametricOrigamiConfig(paper_gsm=200.0)
    c_soft = adapter.compile_candidate(cfg_soft, candidate_id="soft-60")
    c_stiff = adapter.compile_candidate(cfg_stiff, candidate_id="stiff-200")
    p_soft = bench.build_polar(c_soft, speed_mps=8.0)
    p_stiff = bench.build_polar(c_stiff, speed_mps=8.0)
    tip_soft, _, _ = bench.compute_aeroelastic_flex(c_soft, p_soft, speed_mps=10.0)
    tip_stiff, _, _ = bench.compute_aeroelastic_flex(c_stiff, p_stiff, speed_mps=10.0)
    assert tip_soft > tip_stiff + 0.15
    # Effective foreshortening factor shrinks more for flexible wing
    eff_soft = max(0.55, 1.0 - 0.5 * (min(tip_soft, 0.9) ** 2))
    eff_stiff = max(0.55, 1.0 - 0.5 * (min(tip_stiff, 0.9) ** 2))
    assert eff_soft < eff_stiff


def test_docstrings_have_no_unimplemented_claims() -> None:
    """Core aero/CFD modules must not claim unimplemented freestream wake or forced-oscillation CFD."""
    repo_root = Path(__file__).resolve().parent.parent
    vlm_src = (repo_root / "milcy" / "aero" / "vlm.py").read_text(encoding="utf-8")
    cal_src = (repo_root / "milcy" / "cfd" / "calibration.py").read_text(encoding="utf-8")
    assert "freestream-aligned wake" not in vlm_src
    assert "forced-oscillation CFD" not in cal_src


def test_paper_benchmarks_multi_seed_ablation_smoke(tmp_path: Path) -> None:
    """Multi-seed ablation runner must produce JSON, Markdown, reference baselines, and Mann-Whitney p-values."""
    rep = run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=1,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "random_search"),
        output_dir=tmp_path / "bench_out",
    )
    assert (tmp_path / "bench_out" / "paper_benchmarks.json").exists()
    assert (tmp_path / "bench_out" / "paper_benchmarks.md").exists()
    assert "ref_balanced_glider" in rep["reference_hand_designs"]
    assert "mannwhitney_p_vs_full_best" in rep["summary"]["random_search"]


def test_recalibrated_cfd_profile_and_vv_artifacts_are_valid() -> None:
    """Recalibrated config/cfd_calibration.json must be free of 2mm blunt bias and kv bound-hit."""
    import json

    repo_root = Path(__file__).resolve().parent.parent
    prof = load_calibration_profile()
    assert 0.5 < prof.polhamus_kv < 2.4
    assert 0.002 < prof.cd0_form_offset < 0.020

    vv_path = repo_root / "docs" / "data" / "cfd_vv_report.json"
    cal_path = repo_root / "docs" / "data" / "openfoam_calibration_report.json"
    assert vv_path.exists() and cal_path.exists()
    cal_rep = json.loads(cal_path.read_text(encoding="utf-8"))
    assert cal_rep["total_cfd_cases"] == 15
    assert cal_rep["skipped_unconverged_count"] == 0
    assert cal_rep["after_cfd_fitted"]["cd_rmse"] < 0.005
    # Post-ISS-101/203 refit: all non-trim cases match sign (3 mismatches sit at trim zero-crossing |vlm_cm| <= 0.0011)
    assert cal_rep["after_cfd_fitted"]["cm_rmse"] < 0.004
    assert cal_rep["after_cfd_fitted"]["ld_spearman_rho"] >= 0.93
    assert cal_rep["after_cfd_fitted"]["cm_sign_agreement"] >= 0.80
    assert cal_rep["leave_one_airframe_out_holdout"]["cm_sign_agreement"] == 1.0
