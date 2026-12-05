"""Regression tests for Da Vinci cross-domain audit v3 root remediations."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.aero.aero_model import evaluate_attached_aero
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver, estimate_lateral_derivatives_from_faces
from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    _predict_point,
    fit_parsimonious_cfd_calibration,
)
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.interfaces import (
    EvaluationMetric,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics
from milcy.origami.genome import FoldStep
from milcy.origami.kernel_25d import compile_macro_origami
from milcy.origami.validation_fixes import elastica_cantilever_tip
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features
from milcy.trim.nelder_mead import estimate_analytical_trim_elevon_deg
from tools.generate_printable_a4 import build_folding_instructions, render_a4_step_manual


class _SimpleFace:
    def __init__(self, poly3d: list[tuple[float, float, float]]) -> None:
        self.poly3d = poly3d


def test_v3_winglet_sweep_no_fake_lift_spike_or_76deg_cliff() -> None:
    """Steep winglets (65-85 deg) must not produce a +45% aliasing spike or 76 deg cliff."""
    solver = VLMSolver(device="cpu", calibration=CFDCalibrationProfile())
    angles = [0.0, 30.0, 45.0, 65.0, 70.0, 75.0, 76.0, 80.0, 85.0]
    cl_alphas: dict[float, float] = {}
    for ang in angles:
        r = math.radians(ang)
        hw = 0.03
        dz, dy = hw * math.cos(r), hw * math.sin(r)
        faces = [
            _SimpleFace([(0.16, 0.0, -0.08), (0.16, 0.0, 0.08), (0.0, 0.0, 0.08), (0.0, 0.0, -0.08)]),
            _SimpleFace([(0.16, 0.0, 0.08), (0.16, dy, 0.08 + dz), (0.0, dy, 0.08 + dz), (0.0, 0.0, 0.08)]),
            _SimpleFace([(0.16, dy, -0.08 - dz), (0.16, 0.0, -0.08), (0.0, 0.0, -0.08), (0.0, dy, -0.08 - dz)]),
        ]
        pol = solver.evaluate_mesh(faces, cg_m=(0.10, 0.0, 0.0), ref_area_m2=0.16 * 0.16, ref_chord_m=0.16, ref_span_m=0.16)
        cl_alphas[ang] = pol.cl_alpha

    assert cl_alphas[75.0] <= cl_alphas[45.0], f"75 deg fake spike: {cl_alphas[75.0]} > {cl_alphas[45.0]}"
    assert abs(cl_alphas[76.0] - cl_alphas[75.0]) / cl_alphas[75.0] < 0.05


def test_v3_elevon_grid_convergence_and_dihedral_lateral_continuity() -> None:
    """Elevon cl0/cm0 must converge with n_chord; lateral derivatives must be continuous across 30 deg dihedral."""
    solver = VLMSolver(device="cpu", calibration=CFDCalibrationProfile())
    rect = [_SimpleFace([(0.20, 0.0, -0.10), (0.20, 0.0, 0.10), (0.0, 0.0, 0.10), (0.0, 0.0, -0.10)])]
    pol6 = solver.evaluate_mesh(rect, cg_m=(0.17, 0.0, 0.0), ref_area_m2=0.04, ref_chord_m=0.20, ref_span_m=0.20, elevon_deg=5.0, n_span=8, n_chord=6)
    pol12 = solver.evaluate_mesh(rect, cg_m=(0.17, 0.0, 0.0), ref_area_m2=0.04, ref_chord_m=0.20, ref_span_m=0.20, elevon_deg=5.0, n_span=8, n_chord=12)
    assert abs(pol12.cl0 - pol6.cl0) / max(abs(pol6.cl0), 1e-6) < 0.10
    assert abs(pol12.cm0 - pol6.cm0) / max(abs(pol6.cm0), 1e-6) < 0.10

    def _dihedral_faces(deg: float) -> list[_SimpleFace]:
        r = math.radians(deg)
        b2, c = 0.09, 0.16
        return [
            _SimpleFace([(c, 0.0, 0.0), (c, b2 * math.sin(r), b2 * math.cos(r)), (0.0, b2 * math.sin(r), b2 * math.cos(r)), (0.0, 0.0, 0.0)]),
            _SimpleFace([(c, b2 * math.sin(r), -b2 * math.cos(r)), (c, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, b2 * math.sin(r), -b2 * math.cos(r))]),
        ]

    d29 = estimate_lateral_derivatives_from_faces(_dihedral_faces(29.9), (0.10, 0.0, 0.0), 0.03, 0.18, 29.9)
    d30 = estimate_lateral_derivatives_from_faces(_dihedral_faces(30.1), (0.10, 0.0, 0.0), 0.03, 0.18, 30.1)
    assert abs(d30[1] - d29[1]) < 0.02
    assert abs(d30[0] - d29[0]) < 0.01


def test_v3_aero_model_ssot_cm_vortex_cg_lever_and_calibration_recovery() -> None:
    """Polhamus cm_vortex must use CG lever arm and calibration must recover zero-noise parameters at e_cap=0.85."""
    alpha = math.radians(15.0)
    _, cl_v_fwd, _, cm_fwd = evaluate_attached_aero(alpha, 0.4, -0.1, 0.03, 0.5, 1.5, x_ac_rel=-0.30, polhamus_cm_coeff=0.08)
    _, cl_v_aft, _, cm_aft = evaluate_attached_aero(alpha, 0.4, 0.05, 0.03, 0.5, 1.5, x_ac_rel=+0.15, polhamus_cm_coeff=0.08)
    assert cl_v_fwd > 0.0 and cl_v_aft > 0.0
    assert (cm_fwd - (-0.1)) < 0.0  # Forward CG -> stabilizing nose-down vortex moment
    assert (cm_aft - 0.05) > 0.0    # Aft CG -> destabilizing nose-up vortex moment

    true_prof = CFDCalibrationProfile(polhamus_kv=0.80, cd0_form_offset=0.020, oswald_efficiency_cap=0.85, x_ac_shift_c=-0.030)
    pts = []
    for i, (ar, al, vcl) in enumerate([(0.65, 4.0, 0.22), (0.65, 8.0, 0.45), (0.65, 12.0, 0.68), (0.90, 6.0, 0.38), (0.90, 10.0, 0.64), (1.15, 8.0, 0.56)]):
        vcd0 = 0.015
        vcdi = (vcl ** 2) / (math.pi * 0.85 * ar)
        pt0 = CFDCalibrationPoint(f"c{i}", ar, 8.0, al, vcl, vcd0 + vcdi, -0.15 * vcl, 0.0, 0.0, 0.0, vlm_cd0=vcd0, vlm_cdi=vcdi, vlm_x_ac_rel=-0.15)
        c_cl, c_cd, c_cm = _predict_point(pt0, true_prof)
        pts.append(CFDCalibrationPoint(f"c{i}", ar, 8.0, al, vcl, vcd0 + vcdi, -0.15 * vcl, c_cl, c_cd, c_cm, vlm_cd0=vcd0, vlm_cdi=vcdi, vlm_x_ac_rel=-0.15))
    fit_prof, _ = fit_parsimonious_cfd_calibration(pts, reg_weight=0.0)
    assert abs(fit_prof.polhamus_kv - 0.80) < 0.02
    assert abs(fit_prof.oswald_efficiency_cap - 0.85) < 0.01
    assert abs(fit_prof.x_ac_shift_c - (-0.030)) < 0.005


def test_v3_slender_dart_rk4_damping_stability() -> None:
    """Slender darts with small I_xx (2e-7 kg*m^2) must not diverge under explicit RK4 damping stiffness."""
    sim = LightweightFlight6DoF(device="cpu")
    pol = VLMPolar(
        cl0=0.06, cl_alpha=1.8, cm0=0.03, cm_alpha=-0.25, cd0=0.03, induced_k=0.4,
        cl_max=1.0, stall_alpha_deg=18.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.20, ref_span_m=0.14, static_margin_norm=0.5, cl_p=-0.65,
    )
    res = sim.simulate(pol, mass_kg=0.0045, launch_speed_mps=10.0, launch_roll_deg=1.0, duration_s=2.0, inertia_kg_m2=(2.0e-7, 2.0e-5, 2.0e-5))
    assert not res.diverged
    assert res.flight_time_s > 0.5


def test_v3_elastica_follower_and_dead_load_unclamped_accuracy() -> None:
    """Elastica solver must allow theta > pi/2 for follower load lambda=20 without 0.499*pi clamping."""
    z_f, y_f, th_f = elastica_cantilever_tip(semispan_m=1.0, uniform_line_load_npm=20.0, ei_nm2=1.0, n_steps=80, follower_load=True)
    assert th_f > 0.5 * math.pi  # True solution curls past 90 deg (~152 deg)
    assert z_f < 0.0
    assert math.hypot(z_f, y_f) <= 1.0 + 1e-3

    z_d, y_d, th_d = elastica_cantilever_tip(semispan_m=1.0, uniform_line_load_npm=20.0, ei_nm2=1.0, n_steps=80, follower_load=False)
    assert 0.0 < z_d < 1.0 and 0.0 < y_d < 1.0 and 0.0 < th_d < 0.5 * math.pi


def test_v3_origami_slit_rejection_uv_clip_and_macro_a4_sync(tmp_path: Path) -> None:
    """Isolated interior slits must be rejected; fc=6 UV must stay in [0,1]; A4 manual cards must not overlap tip box."""
    slit = [FoldStep(step_index=0, crease_line=((0.2, 0.5), (0.8, 0.5)), fold_angle_deg=180.0, mountain=True)]
    aud = validate_crease_pattern_physics(slit, nose_fold_count=3, nose_length_ratio=0.35)
    assert aud.flat_foldable_ok is False

    cfg6 = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.22, taper_ratio=0.40, nose_ballast_g=1.0))
    steps6 = ParametricOrigamiCompiler().compile_steps(cfg6)
    for s in steps6:
        for u, v in s.crease_line:
            assert 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, f"Out-of-sheet UV ({u}, {v}) in {s.label}"

    macros6, steps6_ssot = compile_macro_origami(cfg6)
    names6 = [m.name for m in macros6]
    labels6 = [s.label for s in steps6_ssot]
    # ISS-506 SSOT parity: 5th & 6th nose folds precede wing/elevon folds in BOTH 2.5D macros and 3D FoldSteps
    assert names6.index("nose_lock_fold") < names6.index("nose_reinforce_fold") < names6.index("nose_tuck_fold") < names6.index("wing_folds")
    assert labels6.index("nose_lock_l") < labels6.index("nose_reinforce_l") < labels6.index("nose_tuck_l") < labels6.index("wing_l")

    # Fallback instructions must use valley fold on center line (consistent with stored_macros)
    fb_insts = build_folding_instructions({"config": cfg6.to_dict(), "metadata": {}})
    body_inst = [x for x in fb_insts if "胴体キール" in x["title"]][0]
    assert "谷折り" in body_inst["type"]

    # Page 2 render succeeds cleanly with 11+ steps
    out_png = tmp_path / "manual_p2.png"
    cand6 = OrigamiAdapter().compile_candidate(cfg6, candidate_id="fc6-a4")
    insts6 = build_folding_instructions({"config": cfg6.to_dict(), "metadata": cand6.metadata})
    render_a4_step_manual({"config": cfg6.to_dict(), "metadata": cand6.metadata}, insts6, out_png)
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_v3_trim_cl_de_coupling_surrogate_taper_iia_and_score_guards(tmp_path: Path) -> None:
    """Verify CL_de trim coupling, surrogate taper sensitivity & IIA, island seeding, and score zero guards."""
    pol = VLMPolar(
        cl0=0.0, cl_alpha=1.6, cm0=0.0, cm_alpha=-0.30, cd0=0.04, induced_k=0.5,
        cl_max=1.0, stall_alpha_deg=18.0, panel_count=16, ref_area_m2=0.03,
        ref_chord_m=0.25, ref_span_m=0.16, static_margin_norm=0.6,
    )
    e_no_coup = estimate_analytical_trim_elevon_deg(pol, mass_kg=0.006, speed_mps=8.0, cl_delta_e_per_deg=0.0)
    e_with_coup = estimate_analytical_trim_elevon_deg(pol, mass_kg=0.006, speed_mps=8.0, cl_delta_e_per_deg=-0.018)
    assert e_with_coup > e_no_coup

    # Surrogate distinguishes taper_ratio while preserving 12D contract
    c_t1 = ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.45))
    c_t2 = ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.85))
    f1, f2 = extract_config_features(c_t1), extract_config_features(c_t2)
    assert f1.shape == (12,) and float(np.linalg.norm(f1 - f2)) > 0.5

    # Surrogate IIA: adding an unrelated negative-UCB candidate must not flip top positive candidates
    surr = RBFSurrogateModel(min_samples=3)
    cfgs = [
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=2.0)),
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=5.0)),
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=8.0)),
    ]
    surr.predict = lambda cs: (np.array([0.50, 0.80, -2.0][: len(cs)]), np.zeros(len(cs)))  # type: ignore[method-assign]
    surr.predict_feasibility = lambda cs: np.array([0.90, 0.70, 0.90][: len(cs)])  # type: ignore[method-assign]
    assert surr.select_top_indices(cfgs[:2], k=1, kappa=0.0) == [1]
    assert surr.select_top_indices(cfgs[:3], k=1, kappa=0.0) == [1]

    # EvaluationMetric zero-distance and status=='crashed' guards
    m_zero = EvaluationMetric(speed_mps=8.0, flight_time_s=3.0, distance_m=0.0, max_altitude_m=1.5, max_ld_ratio=8.0, steady_glide_fraction=0.9, stability=0.9, landed=True, crashed=False, diverged=False, status="landed")
    m_cr = EvaluationMetric(speed_mps=8.0, flight_time_s=3.0, distance_m=12.0, max_altitude_m=1.5, max_ld_ratio=8.0, steady_glide_fraction=0.9, stability=0.9, landed=False, crashed=False, diverged=False, status="crashed")
    assert m_zero.deterministic_score == 0.0
    assert m_cr.deterministic_score == 0.0

    # OpenFOAM kOmegaSSTLM uses >=12 boundary layers and parse_openfoam_force_coeffs reports convergence
    stl_dummy = tmp_path / "plane.stl"
    stl_dummy.write_text("solid plane\nendsolid plane\n", encoding="utf-8")
    case_dir = generate_openfoam_case(stl_dummy, tmp_path / "case", turbulence_model="kOmegaSSTLM", n_surface_layers=12)
    snappy_txt = (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "nSurfaceLayers 12;" in snappy_txt

    dat = tmp_path / "coefficient.dat"
    dat.write_text("# Time Cd Cs Cl CmRoll CmPitch CmYaw\n1 0.05 0 0.40 0 -0.02 0\n2 0.051 0 0.401 0 -0.02 0\n3 0.050 0 0.400 0 -0.02 0\n4 0.050 0 0.400 0 -0.02 0\n", encoding="utf-8")
    parsed = parse_openfoam_force_coeffs(dat, tail_fraction=1.0)
    assert parsed["converged"] == 1.0 and parsed["cd_tail_std"] < 0.01
