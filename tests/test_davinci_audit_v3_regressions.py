"""Regression tests for the 8 cross-disciplinary Da Vinci v3 audit fixes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver, extract_vlm_panels_from_faces
from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    _predict_point,
)
from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    validate_crease_pattern_physics,
)
from milcy.search.surrogate import extract_config_features
from milcy.trim.nelder_mead import estimate_analytical_trim_elevon_deg


def test_v3_01_winglet_angle_sweep_has_no_75deg_cliff_discontinuity() -> None:
    """Non-planar winglet panels must eliminate the 75.5-deg normal cutoff cliff."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    angles = [45.0, 60.0, 70.0, 74.0, 76.0, 80.0, 85.0]
    cl_alphas = []
    for wa in angles:
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=1.2),
            wing=ParametricWingSpec(
                wingspan_ratio=0.75,
                dihedral_deg=3.5,
                elevon_left_deg=2.0,
                elevon_right_deg=2.0,
                has_winglet=True,
                winglet_angle_deg=wa,
            ),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"v3-wa-{wa:.0f}")
        polar = bench.build_polar(cand)
        assert polar.valid
        cl_alphas.append(polar.cl_alpha)

    # Specifically verify smooth transition across 74 -> 76 deg (old cliff was -38%)
    rel_jump_74_76 = abs(cl_alphas[4] - cl_alphas[3]) / max(cl_alphas[3], 1.0e-6)
    assert rel_jump_74_76 < 0.03, f"Cliff discontinuity at 75.5 deg: {cl_alphas[3]:.4f} -> {cl_alphas[4]:.4f}"
    # No unphysical spike across the entire 45..85 deg sweep
    for i in range(len(angles) - 1):
        per_deg = abs(cl_alphas[i + 1] - cl_alphas[i]) / max(cl_alphas[i], 1.0e-6) / (angles[i + 1] - angles[i])
        assert per_deg < 0.02, f"Unphysical jump between {angles[i]} and {angles[i+1]} deg: {cl_alphas[i]:.4f} -> {cl_alphas[i+1]:.4f}"


def test_v3_02_trefftz_2pt_gl_respects_munk_bound_and_calibration_parity() -> None:
    """2-pt Gauss-Legendre Trefftz drag must satisfy e_vlm <= 1 on planar wings and match calibration.py."""
    rect_face = type(
        "RectFace",
        (),
        {"poly3d": [(-0.05, 0.0, -0.2), (0.05, 0.0, -0.2), (0.05, 0.0, 0.2), (-0.05, 0.0, 0.2)]},
    )()
    raw_cal = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=0.0,
        cd0_form_offset=0.0,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.95,
        cm0_bias=0.0,
        x_ac_shift_c=0.0,
    )
    vlm = VLMSolver(device="cpu", calibration=raw_cal)
    e_vals = []
    for ns, nc in ((8, 4), (10, 5), (12, 6)):
        panels = extract_vlm_panels_from_faces([rect_face], n_span=ns, n_chord=nc)
        aic = vlm._build_aic(panels)
        wm = vlm._build_wake_matrix(panels)
        cl, cdi, _, _, _ = vlm.solve_alpha(
            panels, aic, 5.0, 8.0, (0.0, 0.0, 0.0), 0.04, 0.10, ref_span_m=0.40, wake_mat=wm
        )
        e_vlm = (cl * cl) / (math.pi * 4.0 * cdi)
        assert 0.85 <= e_vlm <= 1.00, f"Planar rect wing ({ns}x{nc}) violated Munk bound: e_vlm={e_vlm:.4f}"
        e_vals.append(e_vlm)
    assert max(e_vals) - min(e_vals) < 0.02

    # Calibration _predict_point parity: induced drag uses e_cap * e_vlm
    prof = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=0.0,
        cd0_form_offset=0.0,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.60,
    )
    ar = 1.5
    vlm_cl = 0.40
    e_vlm_in = 0.80
    vlm_cdi = (vlm_cl ** 2) / (math.pi * e_vlm_in * ar)
    pt = CFDCalibrationPoint(
        candidate_id="parity",
        ar=ar,
        speed_mps=8.0,
        alpha_deg=6.0,
        vlm_cl=vlm_cl,
        vlm_cd=0.02 + vlm_cdi,
        vlm_cm=-0.05,
        cfd_cl=0.40,
        cfd_cd=0.06,
        cfd_cm=-0.05,
        vlm_cd0=0.02,
        vlm_cdi=vlm_cdi,
    )
    _, pred_cd, _ = _predict_point(pt, prof)
    expected_cd = max(0.02 + vlm_cdi, 0.02 + (vlm_cl ** 2) / (math.pi * 0.60 * e_vlm_in * ar))
    assert abs(pred_cd - expected_cd) < 1.0e-9


def test_v3_03_vertical_wetted_area_ssot_exists_on_vlm_solver() -> None:
    """VLMSolver._vertical_wetted_area must be exposed for OpenFOAM calibration SSOT."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="v3-vw")
    folded = getattr(cand, "_folded_cache")[1]
    assert hasattr(VLMSolver, "_vertical_wetted_area")
    vw = VLMSolver._vertical_wetted_area(folded.faces)
    assert vw > 1.0e-4


def test_v3_04_nose_folds_5_and_6_are_geometrically_active_and_preserve_forward_cg() -> None:
    """fold_count=5 must not shift CG rearward by ~20mm, and fold_count=6 must emit active nose_tuck faces."""
    adapter = OrigamiAdapter()
    cgs: dict[int, float] = {}
    for fc in (4, 5, 6):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35, nose_ballast_g=1.2),
            keel=ParametricKeelSpec(keel_depth_ratio=0.10),
            wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=5.0),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"v3-fc-{fc}")
        ok, reasons = validate_tier0(cand)
        if fc <= 5:
            assert ok, f"fold_count={fc} failed Tier 0: {reasons}"
        else:
            assert not ok and any("Gallivan" in r for r in reasons), f"fold_count=6 at 100gsm must fail Gallivan: {reasons}"
        assert cand.geometry is not None
        cgs[fc] = cand.geometry.cg_m[0]
        folded = getattr(cand, "_folded_cache")[1]
        if fc >= 5:
            assert any(f.group == "nose_rf_l" for f in folded.faces)
        if fc >= 6:
            assert any(f.group == "nose_tuck_l" for f in folded.faces)

    # fc=5 must stay within 5mm of fc=4 CG (previously dropped rearward by ~18-22mm)
    assert abs(cgs[5] - cgs[4]) < 0.005


def test_v3_05_flat_foldability_audit_replays_local_folds_without_false_rejects() -> None:
    """validate_crease_pattern_physics must replay local nose/collar folds and keep canonical configs valid."""
    compiler = ParametricOrigamiCompiler()
    for fc in (3, 4, 5, 6):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35),
        )
        steps = compiler.compile_steps(cfg)
        res = validate_crease_pattern_physics(steps, paper_gsm=100.0, nose_fold_count=fc, nose_length_ratio=0.35)
        assert res.flat_foldable_ok, f"Canonical fc={fc} rejected: {res.reasons}"


def test_v3_06_coupled_analytical_trim_seed_accuracy() -> None:
    """Coupled analytical trim seed must invert (CL=CL_req, Cm=0) accurately without 2.3x overshoot."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    cfg0 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=1.5),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5, elevon_left_deg=0.0, elevon_right_deg=0.0),
    )
    cand0 = adapter.compile_candidate(cfg0, candidate_id="v3-trim-0")
    p0 = bench.build_polar(cand0)
    assert cand0.geometry is not None

    e_seed = estimate_analytical_trim_elevon_deg(
        polar=p0,
        mass_kg=cand0.geometry.mass_kg,
        current_elevon_deg=0.0,
        speed_mps=6.0,
        elevon_bounds=(-4.0, 8.0),
    )
    # Must not slam into the +8.0 deg upper wall
    assert 0.5 < e_seed < 6.5

    cfg_t = ParametricOrigamiConfig(
        nose=cfg0.nose,
        keel=cfg0.keel,
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5, elevon_left_deg=e_seed, elevon_right_deg=e_seed),
    )
    cand_t = adapter.compile_candidate(cfg_t, candidate_id="v3-trim-seed")
    pt = bench.build_polar(cand_t)
    q_dyn = 0.5 * 1.225 * 36.0
    cl_req = (cand0.geometry.mass_kg * 9.80665) / (q_dyn * pt.ref_area_m2)
    alpha_t = (cl_req - pt.cl0) / pt.cl_alpha
    cm_residual = abs(pt.cm0 + pt.cm_alpha * alpha_t)
    assert cm_residual < 0.012, f"Trim residual too large: {cm_residual:.5f}"


def test_v3_07_true_alpha_dot_damping_and_openfoam_roll_sign_scaling(tmp_path: Path) -> None:
    """cm_alpha_dot must affect trajectories via real alpha_dot, and OpenFOAM parser must align CmRoll sign/span."""
    sim = LightweightFlight6DoF(device="cpu")
    p_no_adot = VLMPolar(
        cl0=0.05, cl_alpha=2.2, cm0=0.02, cm_alpha=-0.25, cd0=0.03, induced_k=0.45,
        cl_max=1.1, stall_alpha_deg=18.0, panel_count=40, ref_area_m2=0.025,
        ref_chord_m=0.25, ref_span_m=0.17, static_margin_norm=0.4, cm_q=-0.8, cm_alpha_dot=0.0,
    )
    p_with_adot = VLMPolar(
        cl0=0.05, cl_alpha=2.2, cm0=0.02, cm_alpha=-0.25, cd0=0.03, induced_k=0.45,
        cl_max=1.1, stall_alpha_deg=18.0, panel_count=40, ref_area_m2=0.025,
        ref_chord_m=0.25, ref_span_m=0.17, static_margin_norm=0.4, cm_q=-0.8, cm_alpha_dot=-0.6,
    )
    # Launch with vertical gust so alpha_dot != 0 independently of initial pitch rate
    r0 = sim.simulate(p_no_adot, mass_kg=0.006, launch_speed_mps=8.0, gust_intensity=0.8, seed=7)
    r1 = sim.simulate(p_with_adot, mass_kg=0.006, launch_speed_mps=8.0, gust_intensity=0.8, seed=7)
    assert abs(r0.distance_m - r1.distance_m) > 1.0e-3 or abs(r0.flight_time_s - r1.flight_time_s) > 1.0e-3

    # OpenFOAM CmRoll sign inversion (+X body vs -X dragDir) and c_ref/b_ref span scaling
    dat = tmp_path / "coefficient.dat"
    dat.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.080 0.000 0.400 0.020 -0.030 0.010\n",
        encoding="utf-8",
    )
    parsed = parse_openfoam_force_coeffs(dat, tail_fraction=1.0, ref_chord_m=0.25, ref_span_m=0.20)
    assert abs(parsed["cm_roll"] - (-0.020 * (0.25 / 0.20))) < 1.0e-9
    assert abs(parsed["cm_yaw"] - (0.010 * (0.25 / 0.20))) < 1.0e-9


def test_v3_08_surrogate_features_distinguish_taper_and_crease_offset() -> None:
    """RBFSurrogateModel extended feature vector must distinguish nose.taper_ratio and keel.crease_offset_u."""
    base = ParametricOrigamiConfig()
    f_base = extract_config_features(base, include_extended=True)
    f_taper = extract_config_features(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.80)),
        include_extended=True,
    )
    f_keel = extract_config_features(
        ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=0.515)),
        include_extended=True,
    )
    assert f_base.shape == (14,)
    assert float(np.linalg.norm(f_taper - f_base)) > 0.2
    assert float(np.linalg.norm(f_keel - f_base)) > 0.2
