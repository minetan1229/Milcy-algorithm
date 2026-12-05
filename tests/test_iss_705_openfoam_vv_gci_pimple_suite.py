"""Regression tests for ISS-705 (TD-04): ASME V&V 20 3-grid GCI (r >= 1.3),
y+ <= 1 boundary-layer presets, checkMesh/yPlus parsers, pimpleFoam high-AoA cases,
extended-AR nested LOOCV calibration, and cfd_vv_report.json provenance integrity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    _predict_point,
    evaluate_calibration_nested_loocv,
)
from milcy.cfd.openfoam_case import (
    build_asme_vv20_grid_presets,
    compute_asme_vv20_gci,
    estimate_yplus_first_layer_thickness,
    generate_openfoam_case,
    parse_checkmesh_log,
    parse_yplus_log,
    recommended_solver_for_alpha,
)
from milcy.origami.adapter import OrigamiAdapter
from tools.calibrate_from_openfoam import extended_ar_calibration_suite


def test_iss705_asme_vv20_gci_exact_second_order_and_r_validation() -> None:
    """compute_asme_vv20_gci recovers p=2, exact extrapolated value, and asymptotic range ~1.0."""
    f_exact = 0.2500
    c_err = 0.005
    h1 = 1.0
    r21 = 1.4
    r32 = 1.5
    h2 = h1 * r21
    h3 = h2 * r32

    f1 = f_exact + c_err * (h1 ** 2)
    f2 = f_exact + c_err * (h2 ** 2)
    f3 = f_exact + c_err * (h3 ** 2)

    gci = compute_asme_vv20_gci(f_coarse=f3, f_medium=f2, f_fine=f1, r21=r21, r32=r32)
    assert gci["r_valid"] is True
    assert gci["monotonic_convergence"] is True
    assert abs(gci["observed_order_p"] - 2.0) < 1.0e-4
    assert abs(gci["extrapolated_fine"] - f_exact) < 1.0e-5
    assert 0.90 <= gci["asymptotic_range_ratio"] <= 1.15
    assert gci["in_asymptotic_range"] is True
    assert gci["gci_fine_pct"] > 0.0

    # Violation of ASME V&V 20 r >= 1.3 threshold is explicitly flagged
    gci_bad_r = compute_asme_vv20_gci(f_coarse=f3, f_medium=f2, f_fine=f1, r21=1.15, r32=1.50)
    assert gci_bad_r["r_valid"] is False


def test_iss705_checkmesh_and_yplus_parsers() -> None:
    """parse_checkmesh_log and parse_yplus_log accurately parse OpenFOAM stdout and quality gates."""
    ok_log = """
    Mesh stats
        points:           2485
        faces:            5919
        cells:            1748
    Checking geometry...
        Max aspect ratio = 1.691228 OK.
        Mesh non-orthogonality Max: 26.79374 average: 11.56861
        Non-orthogonality check OK.
        Max skewness = 0.7876517 OK.
    Mesh OK.
    """
    res_ok = parse_checkmesh_log(ok_log)
    assert res_ok["cells"] == 1748
    assert res_ok["points"] == 2485
    assert res_ok["faces"] == 5919
    assert math.isclose(res_ok["max_non_orthogonality"], 26.79374, rel_tol=1e-6)
    assert math.isclose(res_ok["avg_non_orthogonality"], 11.56861, rel_tol=1e-6)
    assert math.isclose(res_ok["max_skewness"], 0.7876517, rel_tol=1e-6)
    assert math.isclose(res_ok["max_aspect_ratio"], 1.691228, rel_tol=1e-6)
    assert res_ok["failed_checks"] == 0
    assert res_ok["mesh_ok"] is True

    bad_log = """
    Mesh stats
        points:           1000
        faces:            2500
        cells:            800
    Checking geometry...
        Mesh non-orthogonality Max: 74.5 average: 18.2
        Max skewness = 4.62
    Failed 2 mesh checks.
    """
    res_bad = parse_checkmesh_log(bad_log)
    assert res_bad["failed_checks"] == 2
    assert res_bad["mesh_ok"] is False

    yp_ok = parse_yplus_log("patch airframe y+ : min = 0.08, max = 1.42, average = 0.68")
    assert yp_ok["yplus_ok"] is True
    assert math.isclose(yp_ok["yplus_avg"], 0.68, rel_tol=1e-6)

    yp_bad = parse_yplus_log("patch airframe y+ : min = 0.20, max = 28.8, average = 4.84")
    assert yp_bad["yplus_ok"] is False


def test_iss705_presets_yplus_and_pimplefoam_case_generation(tmp_path: Path) -> None:
    """3-grid presets enforce r>=1.3 & y+<=1 sizing, and alpha>=12 deg generates valid pimpleFoam case."""
    for lw in (False, True):
        presets = build_asme_vv20_grid_presets(speed_mps=8.0, ref_chord_m=0.25, lightweight=lw)
        assert set(presets.keys()) == {"coarse", "medium", "fine"}
        c_vol = math.prod(presets["coarse"]["block_resolution"])
        m_vol = math.prod(presets["medium"]["block_resolution"])
        f_vol = math.prod(presets["fine"]["block_resolution"])
        assert (m_vol / c_vol) ** (1.0 / 3.0) >= 1.3
        assert (f_vol / m_vol) ** (1.0 / 3.0) >= 1.3
        assert presets["coarse"]["surface_levels"][1] < presets["medium"]["surface_levels"][1] < presets["fine"]["surface_levels"][1]
        for pr in presets.values():
            assert 5.0e-6 <= pr["first_layer_thickness_m"] <= 1.5e-4

    dy1 = estimate_yplus_first_layer_thickness(speed_mps=8.0, ref_chord_m=0.25, target_yplus=0.8)
    assert 5.0e-6 <= dy1 <= 1.2e-4

    assert recommended_solver_for_alpha(6.0) == "simpleFoam"
    assert recommended_solver_for_alpha(12.0) == "pimpleFoam"
    assert recommended_solver_for_alpha(-14.0) == "pimpleFoam"

    # Generate an unsteady pimpleFoam case for alpha=12 deg
    dummy_stl = tmp_path / "dummy.stl"
    dummy_stl.write_text("solid test\nendsolid test\n", encoding="utf-8")
    pr = build_asme_vv20_grid_presets(speed_mps=8.0, ref_chord_m=0.25, lightweight=True)["coarse"]
    cdir = generate_openfoam_case(
        stl_path=dummy_stl,
        case_dir=tmp_path / "pimple_case",
        speed_mps=8.0,
        alpha_deg=12.0,
        solver=recommended_solver_for_alpha(12.0),
        end_time=0.05,
        turbulence_model="kOmegaSSTLM",
        n_surface_layers=pr["n_surface_layers"],
        block_resolution=pr["block_resolution"],
        surface_levels=pr["surface_levels"],
        feature_level=pr["feature_level"],
        wake_level=pr["wake_level"],
        first_layer_thickness_m=pr["first_layer_thickness_m"],
        expansion_ratio=pr["expansion_ratio"],
    )
    ctrl = (cdir / "system" / "controlDict").read_text(encoding="utf-8")
    schemes = (cdir / "system" / "fvSchemes").read_text(encoding="utf-8")
    snappy = (cdir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    allrun = (cdir / "Allrun").read_text(encoding="utf-8")

    assert "application     pimpleFoam;" in ctrl
    assert "adjustTimeStep  yes;" in ctrl
    assert "ddtSchemes      { default backward; }" in schemes
    assert "relativeSizes false;" in snappy
    assert "firstLayerThickness" in snappy
    assert "pimpleFoam" in allrun


def test_iss705_nested_loocv_and_extended_ar_suite() -> None:
    """Nested LOOCV evaluates leak-free holdout metrics across AR in [0.75, 1.85], and extended suite compiles."""
    true_prof = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.85,
        polhamus_kv=1.25,
        cd0_form_offset=0.018,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.68,
        cl0_bias=0.0,
        cm0_bias=0.0,
        x_ac_shift_c=-0.03,
    )
    pts: list[CFDCalibrationPoint] = []
    for cid, ar in (("dart_075", 0.75), ("std_110", 1.10), ("glider_145", 1.45), ("wide_185", 1.85)):
        for alpha_deg in (2.0, 6.0, 10.0):
            a_rad = math.radians(alpha_deg)
            v_cl = 2.6 * a_rad + 0.03
            v_cd0 = 0.015
            v_cdi = (v_cl ** 2) / (math.pi * 0.85 * ar)
            v_cm = 0.02 - 0.12 * v_cl
            base_pt = CFDCalibrationPoint(
                candidate_id=cid,
                ar=ar,
                speed_mps=8.0,
                alpha_deg=alpha_deg,
                vlm_cl=v_cl,
                vlm_cd=v_cd0 + v_cdi,
                vlm_cm=v_cm,
                cfd_cl=0.0,
                cfd_cd=0.0,
                cfd_cm=0.0,
                vlm_cd0=v_cd0,
                vlm_cdi=v_cdi,
                vlm_x_ac_rel=-0.12,
            )
            c_cl, c_cd, c_cm = _predict_point(base_pt, true_prof)
            pts.append(
                CFDCalibrationPoint(
                    candidate_id=cid,
                    ar=ar,
                    speed_mps=8.0,
                    alpha_deg=alpha_deg,
                    vlm_cl=v_cl,
                    vlm_cd=v_cd0 + v_cdi,
                    vlm_cm=v_cm,
                    cfd_cl=c_cl,
                    cfd_cd=c_cd,
                    cfd_cm=c_cm,
                    vlm_cd0=v_cd0,
                    vlm_cdi=v_cdi,
                    vlm_x_ac_rel=-0.12,
                )
            )

    res = evaluate_calibration_nested_loocv(pts, reg_grid=(0.002, 0.01, 0.05))
    assert res["nested_cv_count"] == len(pts)
    assert res["nested_cv_airframes"] == 4
    assert len(res["selected_reg_weights"]) == 4
    assert res["cl_rmse"] < 0.01
    assert res["cd_rmse"] < 0.005
    assert res["cm_rmse"] < 0.005
    assert res["ld_spearman_rho"] > 0.95
    assert res["cm_sign_agreement"] >= 0.95

    # Verify all airframes in extended_ar_calibration_suite() compile cleanly
    adapter = OrigamiAdapter()
    suite = extended_ar_calibration_suite()
    assert len(suite) >= 4
    for name, cfg, _ in suite:
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        assert cand.metadata.get("tier0_valid") is True, f"{name} failed tier0"
        assert cand.geometry is not None


def test_iss705_cfd_vv_report_json_contains_real_openfoam_vv_and_provenance() -> None:
    """docs/data/cfd_vv_report.json contains verified r>=1.3 GCI, checkMesh, pimpleFoam, and provenance."""
    rep_path = Path(__file__).resolve().parent.parent / "docs" / "data" / "cfd_vv_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    assert "provenance" in rep
    assert rep["provenance"]["openfoam_version"].startswith("OpenFOAM-")
    assert rep["provenance"]["git_commit_sha"] != "unknown"

    vv = rep["asme_vv20_3grid_smoke"]
    assert vv["r32"] >= 1.3
    assert vv["r21"] >= 1.3
    assert vv["r_valid"] is True
    for key in ("gci_cl", "gci_cd", "gci_cm_pitch"):
        assert "observed_order_p" in vv[key]
        assert "gci_fine_pct" in vv[key]
        assert "asymptotic_range_ratio" in vv[key]
    for gname in ("coarse", "medium", "fine"):
        assert vv["grids"][gname]["checkmesh"]["cells"] > 0

    pf = rep["pimplefoam_a12_smoke"]
    assert pf["solver"] == "pimpleFoam"
    assert pf["alpha_deg"] == 12.0
    assert pf["checkmesh"]["cells"] > 0
