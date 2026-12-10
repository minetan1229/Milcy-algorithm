"""Regression tests for PR VLM optimization, Z-translation invariance, CFD calibration validation, and tools."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


@dataclass
class _ShiftedFace:
    poly3d: list[list[float]]
    group: str = "wing"


def _translate_faces(faces, dz: float):
    shifted = []
    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly:
            continue
        shifted.append(
            _ShiftedFace(
                poly3d=[[float(p[0]), float(p[1]), float(p[2]) + dz] for p in poly],
                group=str(getattr(f, "group", "wing")),
            )
        )
    return shifted


def test_vlm_z_translation_invariance_half_meter() -> None:
    """Translating mesh + CG by (0, 0, +0.5 m) must preserve cl0/cl_alpha/cm0/cn_beta/cy_beta to < 1e-12."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=70.0, dihedral_deg=6.0)
        ),
        candidate_id="pr-z-inv",
    )
    faces = cand._folded_cache[1].faces  # type: ignore[attr-defined]
    g = cand.geometry
    assert g is not None

    dz = 0.5
    faces_shifted = _translate_faces(faces, dz=dz)
    cg_shifted = (g.cg_m[0], g.cg_m[1], g.cg_m[2] + dz)

    solver = VLMSolver(device="cpu")
    p0 = solver.evaluate_mesh(
        faces=faces,
        cg_m=g.cg_m,
        ref_area_m2=g.planform_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        dihedral_deg=6.0,
        n_span=10,
        n_chord=5,
    )
    p1 = solver.evaluate_mesh(
        faces=faces_shifted,
        cg_m=cg_shifted,
        ref_area_m2=g.planform_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        dihedral_deg=6.0,
        n_span=10,
        n_chord=5,
    )
    assert p0.valid and p1.valid
    assert p0.panel_count == p1.panel_count
    for field in ("cl0", "cl_alpha", "cm0", "cm_alpha", "cd0", "induced_k", "cn_beta", "cy_beta", "cl_beta", "cm_q", "cl_p", "cn_r"):
        v0 = float(getattr(p0, field))
        v1 = float(getattr(p1, field))
        assert abs(v0 - v1) < 1.0e-12, f"Z-translation drift on {field}: {v0} vs {v1}"


def test_vlm_aic_wake_lossless_and_batch_matches_single_alpha() -> None:
    """Optimized AIC/wake matrices must match reference Biot-Savart and solve_alpha vs solve_alphas_batch to < 1e-13."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=60.0)),
        candidate_id="pr-aic-parity",
    )
    faces = cand._folded_cache[1].faces  # type: ignore[attr-defined]
    g = cand.geometry
    assert g is not None

    solver = VLMSolver(device="cpu")
    panels = extract_vlm_panels_from_faces(faces, n_span=10, n_chord=5)
    pts = np.stack([p.collocation for p in panels], axis=0)
    a = np.stack([p.bound_a for p in panels], axis=0)
    b = np.stack([p.bound_b for p in panels], axis=0)
    eps = solver._effective_core_eps(a, b)
    eps2 = eps * eps

    # Reference Biot-Savart using np.cross
    P = pts[:, None, :]
    A = a[None, :, :]
    B = b[None, :, :]
    r1 = P - A
    r2 = P - B
    r0 = B - A
    cross = np.cross(r1, r2)
    cross_sq = np.sum(cross * cross, axis=-1, keepdims=True) + eps2 * np.sum(r0 * r0, axis=-1, keepdims=True)
    n1 = np.sqrt(np.sum(r1 * r1, axis=-1, keepdims=True) + eps2)
    n2 = np.sqrt(np.sum(r2 * r2, axis=-1, keepdims=True) + eps2)
    dot_term = np.sum(r0 * r1, axis=-1, keepdims=True) / n1 - np.sum(r0 * r2, axis=-1, keepdims=True) / n2
    ref_bound = (dot_term / (4.0 * math.pi * cross_sq)) * cross

    wake = np.array([-1.0, 0.0, 0.0], dtype=float)[None, None, :]
    def _ref_semi(origin):
        r = P - origin
        rn = np.sqrt(np.sum(r * r, axis=-1, keepdims=True) + eps2)
        cr = np.cross(wake, r)
        dw = np.sum(wake * r, axis=-1, keepdims=True)
        return cr / (4.0 * math.pi * (rn * (rn - dw) + eps2))
    ref_wake = _ref_semi(B) - _ref_semi(A)

    got_bound = solver._bound_vortex_tensor(pts, a, b, zero_diag=False)
    got_wake = solver._trailing_wake_tensor(pts, a, b, wake_dir=(-1.0, 0.0, 0.0))
    assert float(np.max(np.abs(got_bound - ref_bound))) < 1.0e-13
    assert float(np.max(np.abs(got_wake - ref_wake))) < 1.0e-13

    # solve_alpha vs solve_alphas_batch parity (< 1e-13)
    aic = solver._build_aic(panels)
    wake_mat = solver._build_wake_matrix(panels)
    alphas = [-2.0, 2.0, 6.0, 10.0]
    b_cls, b_cdis, b_cms, b_rolls, b_yaws = solver.solve_alphas_batch(
        panels, aic, alphas, 8.0, g.cg_m, g.planform_area_m2, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake_mat
    )
    for idx, alpha in enumerate(alphas):
        s_cl, s_cdi, s_cm, s_roll, s_yaw = solver.solve_alpha(
            panels, aic, alpha, 8.0, g.cg_m, g.planform_area_m2, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake_mat
        )
        assert abs(b_cls[idx] - s_cl) < 1.0e-13
        assert abs(b_cdis[idx] - s_cdi) < 1.0e-13
        assert abs(b_cms[idx] - s_cm) < 1.0e-13
        assert abs(b_rolls[idx] - s_roll) < 1.0e-13
        assert abs(b_yaws[idx] - s_yaw) < 1.0e-13

    # Speed sanity measurement (12x6 AIC + wake build must stay fast)
    panels_12x6 = extract_vlm_panels_from_faces(faces, n_span=12, n_chord=6)
    t0 = time.perf_counter()
    for _ in range(5):
        solver._build_aic(panels_12x6)
        solver._build_wake_matrix(panels_12x6)
    avg_ms = (time.perf_counter() - t0) / 5.0 * 1000.0
    assert avg_ms < 50.0, f"12x6 AIC+wake unexpectedly slow: {avg_ms:.2f}ms"


def test_cfd_calibration_profile_rejects_unphysical_and_malformed_values(tmp_path) -> None:
    """CFDCalibrationProfile and load_calibration_profile must raise ValueError on invalid inputs."""
    import pytest

    from milcy.cfd.calibration import CFDCalibrationProfile, load_calibration_profile

    # Valid default and repo config must load cleanly
    assert CFDCalibrationProfile().cm_q_base < 0.0
    assert load_calibration_profile().oswald_efficiency_cap > 0.0

    # Missing file keeps default fallback
    assert load_calibration_profile(tmp_path / "does_not_exist.json") == CFDCalibrationProfile()

    # Unphysical bounds, NaN, bool, and string values must raise ValueError
    invalid_kwargs = [
        {"cd0_form_offset": -10.0},
        {"cm_q_base": 100.0},
        {"cl_p_base": 0.0},
        {"cn_r_base": 0.5},
        {"oswald_efficiency_cap": -5.0},
        {"cd0_re_ref": 0.0},
        {"polhamus_kv": -0.1},
        {"polhamus_kv": float("nan")},
        {"cd0_form_offset": float("inf")},
        {"polhamus_kv": True},
        {"cd0_form_offset": "0.02"},
    ]
    for kw in invalid_kwargs:
        with pytest.raises(ValueError):
            CFDCalibrationProfile(**kw)  # type: ignore[arg-type]

    # Malformed non-dict JSON must raise ValueError instead of silent fallback
    bad_json = tmp_path / "bad_cal.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration_profile(bad_json)


def test_refit_from_openfoam_report_guards_geometry_drift_and_supports_preserve(tmp_path) -> None:
    """refit_from_openfoam_report must raise ValueError on AR/x_ac drift unless preserve_stored_vlm=True."""
    import json
    from pathlib import Path

    import pytest

    from tools.calibrate_from_openfoam import refit_from_openfoam_report

    repo_root = Path(__file__).resolve().parents[1]
    base_report = json.loads((repo_root / "docs" / "data" / "openfoam_calibration_report.json").read_text(encoding="utf-8"))

    # Inject intentional AR drift (> 0.01) into first case
    drifted = json.loads(json.dumps(base_report))
    drifted["cases"][0]["ar"] = float(drifted["cases"][0]["ar"]) + 0.05
    drifted_path = tmp_path / "drifted_report.json"
    drifted_path.write_text(json.dumps(drifted, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="Geometry drift"):
        refit_from_openfoam_report(
            report_path=drifted_path,
            output_report_path=tmp_path / "out_fail.json",
            write_config=False,
            preserve_stored_vlm=False,
        )

    # With preserve_stored_vlm=True, refit succeeds using stored same-geometry VLM values
    out_ok = tmp_path / "out_preserved.json"
    rep = refit_from_openfoam_report(
        report_path=drifted_path,
        output_report_path=out_ok,
        write_config=False,
        preserve_stored_vlm=True,
    )
    assert rep["refit_mode"] == "offline_refit_preserve_stored_vlm"
    assert rep["total_cfd_cases"] == len(base_report["cases"])
    assert "cm_tail_std" in rep["cases"][0]
    assert "nose_thickness_m" in rep["cases"][0]


def test_vlm_grid_convergence_includes_10x5_and_elite_cfd_verify_residuals(tmp_path) -> None:
    """DEFAULT_GRIDS must include (10, 5) and verify_elites_with_cfd must output d_cl/d_cd/d_cm & 12 layers."""
    import json

    from tools.run_vlm_grid_convergence import DEFAULT_GRIDS
    from tools.verify_elites_with_cfd import prepare_and_audit_elites

    assert (10, 5) in DEFAULT_GRIDS
    assert DEFAULT_GRIDS == ((8, 4), (10, 5), (12, 6), (16, 8), (20, 10), (24, 12))

    # Test verify_elites_with_cfd with one prepared case + one pre-populated pimpleFoam coefficient.dat
    cfg_dict = ParametricOrigamiConfig().to_dict()
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"top_results": [{"candidate_id": "elite_t7a", "config": cfg_dict}]}),
        encoding="utf-8",
    )
    cfd_root = tmp_path / "cfd_audit"
    pimple_coeff = cfd_root / "rank1_elite_t7a" / "u8_a+14_pimpleFoam" / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
    pimple_coeff.parent.mkdir(parents=True, exist_ok=True)
    pimple_coeff.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.200 0.000 0.500 0.000 -0.050 0.000\n"
        "200 0.160 0.000 0.600 0.000 -0.040 0.000\n"
        "300 0.140 0.000 0.620 0.000 -0.036 0.000\n"
        "400 0.140 0.000 0.620 0.000 -0.036 0.000\n",
        encoding="utf-8",
    )
    rep = prepare_and_audit_elites(
        summary_json=summary_path,
        cfd_root=cfd_root,
        top_k=1,
        alphas_deg=[4.0, 14.0],
        speeds_mps=[8.0],
    )
    cases = rep["elites"][0]["cases"]
    # alpha=4.0 generated simpleFoam case with nSurfaceLayers 12
    snappy_text = (cfd_root / "rank1_elite_t7a" / "u8_a+4_simpleFoam" / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "nSurfaceLayers 12;" in snappy_text
    # alpha=14.0 pimpleFoam parsed with tail_fraction=0.50 (last 2 of 4 rows) and includes d_cl/d_cd/d_cm
    pimple_case = [c for c in cases if c["solver"] == "pimpleFoam"][0]
    assert pimple_case["cfd_result"] is not None
    assert pimple_case["cfd_result"]["samples"] == 2.0
    for k in ("d_cl", "d_cd", "d_cm"):
        assert k in pimple_case and math.isfinite(float(pimple_case[k]))


def test_refit_preserve_stored_vlm_dry_run_no_overwrite_and_low_drift(tmp_path) -> None:
    """refit_from_openfoam_report(write_config=False, output_report_path=None) must not overwrite report_path."""
    import json
    import shutil
    from pathlib import Path
    from tools.calibrate_from_openfoam import refit_from_openfoam_report

    repo_root = Path(__file__).resolve().parents[1]
    src_report = repo_root / "docs" / "data" / "openfoam_calibration_report.json"
    cal_json = json.loads((repo_root / "config" / "cfd_calibration.json").read_text(encoding="utf-8"))
    dst_report = tmp_path / "cal_report.json"
    shutil.copy2(src_report, dst_report)
    before_bytes = dst_report.read_bytes()

    report = refit_from_openfoam_report(
        report_path=dst_report,
        write_config=False,
        preserve_stored_vlm=True,
        output_report_path=None,
    )
    assert dst_report.read_bytes() == before_bytes, "Dry-run refit must not overwrite report_path"
    fitted = report["fitted_profile"]
    assert abs(float(fitted["cd0_form_offset"]) - float(cal_json["cd0_form_offset"])) < 0.0015


def test_calibration_profile_rejects_out_of_range_cd0_re_exp() -> None:
    """CFDCalibrationProfile must reject cd0_re_exp outside [0, 2]."""
    import pytest
    from milcy.cfd.calibration import CFDCalibrationProfile

    with pytest.raises(ValueError, match="cd0_re_exp"):
        CFDCalibrationProfile(cd0_re_exp=100.0)
    with pytest.raises(ValueError, match="cd0_re_exp"):
        CFDCalibrationProfile(cd0_re_exp=-0.1)
