"""Tests for Phase 2-4 CFD STL export, OpenFOAM case generation, and VLM/6DoF calibration."""

from __future__ import annotations

import math
from pathlib import Path

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMSolver
from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    evaluate_calibration_holdout,
    fit_calibration_from_cfd_dataset,
)
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_stl_export_and_openfoam_case_generation(tmp_path: Path) -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="cfd-test-01")
    assert cand.geometry is not None

    stl_path, meta_path = export_candidate_to_stl(cand, tmp_path / "stl_out", thickness_m=0.0008)
    assert stl_path.exists()
    assert meta_path.exists()
    stl_text = stl_path.read_text(encoding="utf-8")
    assert stl_text.startswith("solid ")
    assert "facet normal" in stl_text
    assert stl_text.strip().endswith("endsolid cfd_test_01")

    case_dir = generate_openfoam_case(
        stl_path=stl_path,
        case_dir=tmp_path / "of_case",
        speed_mps=8.0,
        alpha_deg=6.0,
        cg_m=cand.geometry.cg_m,
        ref_area_m2=cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2,
        ref_chord_m=cand.geometry.chord_m,
        solver="simpleFoam",
    )
    assert (case_dir / "constant" / "triSurface" / "airframe.stl").exists()
    assert (case_dir / "system" / "controlDict").exists()
    assert (case_dir / "system" / "snappyHexMeshDict").exists()
    assert (case_dir / "Allrun").exists()


def test_parse_openfoam_force_coeffs_averages_converged_tail(tmp_path: Path) -> None:
    dat = tmp_path / "coefficient.dat"
    dat.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.120 0.000 0.300 0.001 -0.050 0.000\n"
        "200 0.090 0.000 0.400 0.000 -0.040 0.000\n"
        "300 0.082 0.000 0.420 0.000 -0.036 0.000\n"
        "400 0.080 0.000 0.424 0.000 -0.034 0.000\n",
        encoding="utf-8",
    )
    parsed = parse_openfoam_force_coeffs(dat, tail_fraction=0.5)
    assert abs(parsed["cd"] - 0.081) < 1e-9
    assert abs(parsed["cl"] - 0.422) < 1e-9
    assert abs(parsed["cm_pitch"] - (-0.035)) < 1e-9
    assert parsed["samples"] == 2.0


def test_huber_cfd_calibration_fitter_improves_fit_and_rank_correlation() -> None:
    true_prof = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.90,
        polhamus_kv=1.10,
        cd0_form_offset=0.022,
        oswald_efficiency_cap=0.76,
        cm0_bias=-0.012,
        x_ac_shift_c=-0.03,
    )
    from milcy.cfd.calibration import _predict_point

    pts = []
    for idx, (ar, alpha) in enumerate([(0.65, 2.0), (0.65, 8.0), (0.80, 4.0), (0.80, 12.0), (1.0, 6.0), (1.2, 10.0)]):
        raw_cl = 1.6 * ar / (ar + 1.0) * math.radians(alpha)
        raw_cd = 0.015 + (raw_cl ** 2) / (math.pi * ar)
        raw_cm = -0.04 * math.radians(alpha)
        dummy = CFDCalibrationPoint(
            candidate_id=f"c{idx}",
            ar=ar,
            speed_mps=8.0,
            alpha_deg=alpha,
            vlm_cl=raw_cl,
            vlm_cd=raw_cd,
            vlm_cm=raw_cm,
            cfd_cl=0.0,
            cfd_cd=0.0,
            cfd_cm=0.0,
        )
        tcl, tcd, tcm = _predict_point(dummy, true_prof)
        pts.append(
            CFDCalibrationPoint(
                candidate_id=f"c{idx}",
                ar=ar,
                speed_mps=8.0,
                alpha_deg=alpha,
                vlm_cl=raw_cl,
                vlm_cd=raw_cd,
                vlm_cm=raw_cm,
                cfd_cl=tcl,
                cfd_cd=tcd,
                cfd_cm=tcm,
            )
        )

    fitted, metrics = fit_calibration_from_cfd_dataset(pts)
    assert metrics["cl_rmse"] < 1e-3
    assert metrics["cd_rmse"] < 1e-3
    assert metrics["cm_rmse"] < 1e-3
    assert metrics["ld_spearman_rho"] >= 0.99
    assert metrics["cm_sign_agreement"] == 1.0
    holdout_pts = []
    for idx, (ar, alpha) in enumerate([(0.72, 5.0), (0.90, 3.0), (0.95, 9.0), (1.15, 7.0)]):
        raw_cl = 1.6 * ar / (ar + 1.0) * math.radians(alpha)
        raw_cd = 0.015 + (raw_cl ** 2) / (math.pi * ar)
        raw_cm = -0.04 * math.radians(alpha)
        dummy_h = CFDCalibrationPoint(
            candidate_id=f"h{idx}",
            ar=ar,
            speed_mps=8.0,
            alpha_deg=alpha,
            vlm_cl=raw_cl,
            vlm_cd=raw_cd,
            vlm_cm=raw_cm,
            cfd_cl=0.0,
            cfd_cd=0.0,
            cfd_cm=0.0,
        )
        tcl, tcd, tcm = _predict_point(dummy_h, true_prof)
        holdout_pts.append(
            CFDCalibrationPoint(
                candidate_id=f"h{idx}",
                ar=ar,
                speed_mps=8.0,
                alpha_deg=alpha,
                vlm_cl=raw_cl,
                vlm_cd=raw_cd,
                vlm_cm=raw_cm,
                cfd_cl=tcl,
                cfd_cd=tcd,
                cfd_cm=tcm,
            )
        )
    holdout = evaluate_calibration_holdout(holdout_pts, fitted)
    assert holdout["cl_rmse"] < 1e-3
    assert holdout["cd_rmse"] < 1e-3
    assert holdout["cm_rmse"] < 1e-3
    assert holdout["ld_spearman_rho"] >= 0.99
    assert holdout["cm_sign_agreement"] == 1.0


def test_calibrated_vlm_fixes_low_ar_overprediction_and_cd0_floor_lock() -> None:
    cal = CFDCalibrationProfile()  # Clean flat-plate analytical baseline
    solver = VLMSolver(device="cpu", calibration=cal)

    class _Face:
        def __init__(self, poly3d: list[tuple[float, float, float]]) -> None:
            self.poly3d = poly3d

    c = 0.20
    ar = 0.8
    b = ar * c
    face = _Face([(c / 2, 0.0, -b / 2), (c / 2, 0.0, b / 2), (-c / 2, 0.0, b / 2), (-c / 2, 0.0, -b / 2)])
    pol_low = solver.evaluate_mesh([face], cg_m=(c / 2, 0.0, 0.0), ref_area_m2=b * c, ref_chord_m=c, ref_span_m=b, speed_mps=6.0, layer_count=5)
    pol_mid = solver.evaluate_mesh([face], cg_m=(c / 2, 0.0, 0.0), ref_area_m2=b * c, ref_chord_m=c, ref_span_m=b, speed_mps=10.0, layer_count=5)

    helmbold = (2.0 * math.pi * ar) / (2.0 + math.sqrt(ar * ar + 4.0))
    rel_err = abs(pol_low.cl_alpha - helmbold) / helmbold
    assert rel_err < 0.08
    # cd0 is no longer locked at 0.0180 and decreases with higher speed / Re
    assert pol_low.cd0 > pol_mid.cd0 > 0.0180
    # induced_k reflects realistic Oswald cap (< 1.0)
    assert pol_low.induced_k > 1.0 / (math.pi * ar)
    # Polhamus vortex lift is active for low-AR wings and energy-passive in 6DoF
    assert pol_low.polhamus_kv > 0.0
    sim = LightweightFlight6DoF(device="cpu")
    res = sim.simulate(pol_low, mass_kg=0.006, launch_speed_mps=8.0, duration_s=2.0)
    assert not res.diverged
    assert res.flight_time_s > 0.2


def test_benchmark_uses_speed_specific_cd0_and_loads_default_calibration() -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="cal-bench-01")
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    res = bench.evaluate(cand)
    assert res.valid
    assert cand.metadata["vlm_polar"]["cd0"] > 0.0150


def test_parsimonious_map_calibration_locks_biases_and_improves_fit() -> None:
    """4-parameter MAP fitter must lock cl0_bias/cm0_bias at 0.0 and fit physical drag/lift/AC."""
    from milcy.cfd.calibration import (
        PARSIMONIOUS_CFD_PARAMS,
        _predict_point,
        fit_parsimonious_cfd_calibration,
    )

    true_prof = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.85,
        polhamus_kv=1.60,
        cd0_form_offset=0.018,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.55,
        cl0_bias=0.0,
        cm0_bias=0.0,
        x_ac_shift_c=-0.025,
    )
    pts = []
    for idx, (ar, alpha) in enumerate([(0.9, 2.0), (0.9, 8.0), (1.2, 4.0), (1.2, 10.0), (1.5, 6.0), (1.5, 8.0)]):
        raw_cl = 1.6 * ar / (ar + 1.0) * math.radians(alpha)
        raw_cd = 0.008 + (raw_cl ** 2) / (math.pi * ar)
        raw_cm = -0.04 * math.radians(alpha)
        dummy = CFDCalibrationPoint(
            candidate_id=f"p{idx}", ar=ar, speed_mps=8.0, alpha_deg=alpha,
            vlm_cl=raw_cl, vlm_cd=raw_cd, vlm_cm=raw_cm, cfd_cl=0.0, cfd_cd=0.0, cfd_cm=0.0,
        )
        tcl, tcd, tcm = _predict_point(dummy, true_prof)
        pts.append(
            CFDCalibrationPoint(
                candidate_id=f"p{idx}", ar=ar, speed_mps=8.0, alpha_deg=alpha,
                vlm_cl=raw_cl, vlm_cd=raw_cd, vlm_cm=raw_cm, cfd_cl=tcl, cfd_cd=tcd, cfd_cm=tcm,
            )
        )

    fitted, metrics = fit_parsimonious_cfd_calibration(pts, active_params=PARSIMONIOUS_CFD_PARAMS, reg_weight=0.01)
    assert len(PARSIMONIOUS_CFD_PARAMS) == 4
    assert fitted.cl0_bias == 0.0
    assert fitted.cm0_bias == 0.0
    assert fitted.low_ar_cl_alpha_blend == 0.85
    assert fitted.cd0_layer_drag == 0.0
    assert metrics["cd_rmse"] < 0.003
    assert metrics["cm_rmse"] < 0.003
    assert metrics["ld_spearman_rho"] >= 0.95


def test_folded_nose_thickness_reflected_in_stl_and_vlm_drag(tmp_path: Path) -> None:
    """5-fold bulky nose stack must produce thicker STL metadata and higher VLM cd0 than 3-fold."""
    from milcy.cfd.stl_export import folded_nose_thickness_m
    from milcy.interfaces import ParametricNoseSpec

    t3 = folded_nose_thickness_m(100.0, fold_count=3)
    t5 = folded_nose_thickness_m(100.0, fold_count=5)
    assert t5 > t3 + 0.0025
    assert t5 < 0.005

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    c3 = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3)), candidate_id="f3")
    c5 = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5)), candidate_id="f5")
    _, meta3 = export_candidate_to_stl(c3, tmp_path / "f3")
    _, meta5 = export_candidate_to_stl(c5, tmp_path / "f5")
    import json
    m3 = json.loads(meta3.read_text(encoding="utf-8"))
    m5 = json.loads(meta5.read_text(encoding="utf-8"))
    assert m5["stl"]["nose_thickness_m"] > m3["stl"]["nose_thickness_m"]

    p3 = bench.build_polar(c3, speed_mps=8.0, n_span=10, n_chord=5)
    p5 = bench.build_polar(c5, speed_mps=8.0, n_span=10, n_chord=5)
    assert p5.cd0 > p3.cd0 + 0.001
    # Controlled same-mesh thickness sensitivity check (matches OpenFOAM level-5 +0.0031 delta)
    folded3 = c3._folded_cache[1]
    g3 = c3.geometry
    assert g3 is not None
    vlm_s = VLMSolver(device="cpu")
    p_thin = vlm_s.evaluate_mesh(folded3.faces, g3.cg_m, g3.planform_area_m2, g3.chord_m, g3.wingspan_m, nose_thickness_m=t3)
    p_thick = vlm_s.evaluate_mesh(folded3.faces, g3.cg_m, g3.planform_area_m2, g3.chord_m, g3.wingspan_m, nose_thickness_m=t5)
    assert p_thick.cd0 > p_thin.cd0 + 0.0015
    assert p_thick.cd0 < p_thin.cd0 + 0.0025


def test_parse_openfoam_force_coeffs_returns_cm_std_and_drift_slopes_and_report_audit_fields(tmp_path: Path) -> None:
    """Issue #97: forceCoeffs parser must return drift slopes and calibration report must persist per-case audit fields."""
    import json

    dat = tmp_path / "coefficient.dat"
    dat.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.050 0.000 0.200 0.000 -0.010 0.000\n"
        "150 0.048 0.000 0.210 0.000 -0.011 0.000\n"
        "200 0.046 0.000 0.220 0.000 -0.012 0.000\n",
        encoding="utf-8",
    )
    parsed = parse_openfoam_force_coeffs(dat, tail_fraction=1.0)
    assert "cm_tail_std" in parsed
    assert abs(parsed["cd_drift_slope"] - (-4.0e-5)) < 1e-12
    assert abs(parsed["cl_drift_slope"] - (2.0e-4)) < 1e-12
    assert abs(parsed["cm_drift_slope"] - (-2.0e-5)) < 1e-12

    rep_path = Path(__file__).resolve().parent.parent / "docs" / "data" / "openfoam_calibration_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["total_cfd_cases"] == 21
    assert rep["csg_union"] is True
    for case in rep["cases"]:
        for key in ("cm_tail_std", "drift_slope", "yplus_min", "yplus_avg", "yplus_max", "mesh_ok", "cell_count", "csg_union"):
            assert key in case, f"Missing audit field {key} in {case['candidate_id']}"
        assert set(case["drift_slope"].keys()) == {"cd", "cl", "cm"}
        assert case["cell_count"] > 100_000


def test_vlm_wake_matrix_uses_trailing_wake_only_without_bound_midpoint_induction() -> None:
    """Issue #89: _build_wake_matrix must evaluate trailing-vortex induction only at bound midpoints."""
    import numpy as np
    from milcy.aero.vlm import extract_vlm_panels_from_faces

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss89-wake")
    raw_cache = getattr(cand, "_folded_cache", None)
    folded = raw_cache[1] if (isinstance(raw_cache, tuple) and len(raw_cache) == 2) else raw_cache
    panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=6, n_chord=3)
    vlm = VLMSolver(device="cpu")
    a = np.stack([p.bound_a for p in panels], axis=0)
    b = np.stack([p.bound_b for p in panels], axis=0)
    mids = 0.5 * (a + b)
    wake_only = vlm._trailing_wake_tensor(mids, a, b)
    wake_mat = vlm._build_wake_matrix(panels)
    assert np.allclose(wake_mat, wake_only, atol=1e-14, rtol=1e-14)


def test_csg_union_asme_gci_and_pimple_vv_report_integrity() -> None:
    """CSG-union 1.23M-cell ASME 3-grid GCI and 0.25s pimpleFoam report must record monotonic Cd GCI and honest limits."""
    import json

    rep_path = Path(__file__).resolve().parent.parent / "docs" / "data" / "cfd_vv_csg_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["csg_union"] is True
    assert rep["cases"]["grid_fine_asme"]["cells"] > 1_200_000
    assert rep["cases"]["grid_fine_asme"]["converged"] == 1.0
    gci = rep["gci_asme_summary"]
    assert gci["r32"] >= 1.3 and gci["r21"] >= 1.3
    assert gci["cd"]["convergence_type"] == "monotonic"
    assert gci["cd"]["gci_fine_pct"] < 5.0
    pimple = rep["cases"]["a12_pimple_unsteady"]
    assert pimple["pimple_end_time"] == 0.25
    assert pimple["converged"] == 1.0
    assert abs(rep["a12_steady_vs_pimple"]["d_cl"]) < 0.005
    assert abs(rep["a12_steady_vs_pimple"]["d_cd"]) < 0.002


def test_iss87_prism_layer_mesh_quality_and_hpc_refinement_preset(tmp_path: Path) -> None:
    """Issue #87: 21-case report achieves skewness<4 and mean y+<1.5, and level-7 HPC preset writes 15um layers."""
    import json
    from milcy.cfd.openfoam_case import generate_openfoam_case

    rep_path = Path(__file__).resolve().parent.parent / "docs" / "data" / "openfoam_calibration_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["surface_refinement_level"] == 6
    assert all(float(c["max_skewness"]) < 4.0 for c in rep["cases"])
    mean_yplus = sum(float(c["yplus_avg"]) for c in rep["cases"]) / len(rep["cases"])
    assert mean_yplus < 1.5

    stl = tmp_path / "airframe.stl"
    stl.write_text(
        "solid airframe\n"
        "  facet normal 0 0 1\n"
        "    outer loop\n"
        "      vertex 0 0 0\n"
        "      vertex 0.1 0 0\n"
        "      vertex 0 0.1 0\n"
        "    endloop\n"
        "  endfacet\n"
        "endsolid airframe\n",
        encoding="utf-8",
    )
    case_dir = generate_openfoam_case(
        stl_path=stl,
        case_dir=tmp_path / "hpc_l7",
        cg_m=(0.0, 0.0, 0.0),
        ref_area_m2=0.05,
        ref_chord_m=0.25,
        turbulence_model="kOmegaSSTLM",
        surface_refinement_level=7,
    )
    snappy = (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "level (6 7);" in snappy
    assert "firstLayerThickness 0.000015;" in snappy
    assert "maxBoundarySkewness 3.8;" in snappy
