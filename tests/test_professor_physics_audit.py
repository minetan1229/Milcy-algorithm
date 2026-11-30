"""Physics-invariant regression tests verifying all professor-level architecture audit fixes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver, extract_vlm_panels_from_faces
from milcy.cfd.calibration import CFDCalibrationPoint, CFDCalibrationProfile, _predict_point
from milcy.cfd.openfoam_case import generate_openfoam_case
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter, _compute_mesh_inertia_tensor
from milcy.origami.compiler import ParametricOrigamiCompiler
from milcy.origami.kernel_25d import compile_macro_origami
from milcy.origami.validation_fixes import elastica_cantilever_tip


class _Face:
    def __init__(self, poly3d: list[tuple[float, float, float]]) -> None:
        self.poly3d = poly3d


def test_single_source_of_truth_and_fold_count_6() -> None:
    """compiler.py and kernel_25d.py must emit identical FoldSteps across fold_count=3..6."""
    comp = ParametricOrigamiCompiler()
    adapter = OrigamiAdapter()

    for fc in (3, 4, 5, 6):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35),
        )
        c_steps = comp.compile_steps(cfg)
        macro_steps, m_steps = compile_macro_origami(cfg)
        assert len(c_steps) == len(m_steps)
        for cs, ms in zip(c_steps, m_steps):
            assert cs.label == ms.label
            assert cs.crease_line == ms.crease_line
            assert cs.fold_angle_deg == ms.fold_angle_deg

        if fc == 6:
            labels = {s.label for s in c_steps}
            assert "nose_tuck_l" in labels and "nose_tuck_r" in labels
            assert any(m.name == "nose_tuck_fold" for m in macro_steps)
            cand = adapter.compile_candidate(cfg, candidate_id="fc6-check")
            assert cand.geometry is not None
            assert cand.geometry.penetrations == 0


def test_vlm_panel_continuity_and_quadratic_moment_arm_cn_r() -> None:
    """Adjacent VLM strips must share continuous bound-vortex endpoints; Cn_r must scale with arm^2."""
    c, b = 0.20, 0.16
    wing = [_Face([(c / 2, 0.0, -b / 2), (c / 2, 0.0, b / 2), (-c / 2, 0.0, b / 2), (-c / 2, 0.0, -b / 2)])]
    panels = extract_vlm_panels_from_faces(wing, n_span=6, n_chord=3)
    assert len(panels) == 18
    # Strip j panel ic bound_b must match strip j+1 panel ic bound_a (Helmholtz continuity)
    for j in range(5):
        for ic in range(3):
            p_left = panels[j * 3 + ic]
            p_right = panels[(j + 1) * 3 + ic]
            assert float(np.linalg.norm(p_left.bound_b - p_right.bound_a)) < 1.0e-6

    # Same-area vertical fin placed further aft from CG must yield strictly stronger yaw damping |Cn_r|
    fin_near = [_Face([(-0.02, 0.0, 0.0), (-0.06, 0.0, 0.0), (-0.06, 0.04, 0.0), (-0.02, 0.04, 0.0)])]
    fin_far = [_Face([(-0.10, 0.0, 0.0), (-0.14, 0.0, 0.0), (-0.14, 0.04, 0.0), (-0.10, 0.04, 0.0)])]
    vlm = VLMSolver(device="cpu")
    p_near = vlm.evaluate_mesh(wing + fin_near, (0.0, 0.0, 0.0), b * c, c, b)
    p_far = vlm.evaluate_mesh(wing + fin_far, (0.0, 0.0, 0.0), b * c, c, b)
    assert abs(p_far.cn_r) > abs(p_near.cn_r) + 1.0e-3


def test_full_3x3_inertia_tensor_and_quaternion_loop_stability() -> None:
    """Folded airframes must compute nonzero Ixy; quaternion 6DoF must survive steep +88 deg climb."""
    adapter = OrigamiAdapter()
    c0 = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=0.0)), candidate_id="i0")
    c1 = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.2)), candidate_id="i1")
    assert c0.geometry is not None and c1.geometry is not None
    assert c0.geometry.inertia_products_kg_m2 is not None
    assert c1.geometry.inertia_products_kg_m2 is not None
    # Ballast below CG at nose must change Ixy via parallel axis theorem
    assert c1.geometry.inertia_products_kg_m2[0] != c0.geometry.inertia_products_kg_m2[0]

    polar = VLMPolar(
        cl0=0.08, cl_alpha=2.2, cm0=0.04, cm_alpha=-0.25, cd0=0.028, induced_k=0.35,
        cl_max=1.0, stall_alpha_deg=18.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.20, ref_span_m=0.16, static_margin_norm=0.7, dihedral_deg=4.0,
        polhamus_kv=1.5, x_ac_shift_c=-0.03, polhamus_cm_coeff=0.08,
    )
    sim = LightweightFlight6DoF(device="cpu")
    # Steep +88 deg launch passes right through the old Euler gimbal-lock zone (theta -> 90 deg)
    res_loop = sim.simulate(
        polar=polar,
        mass_kg=0.006,
        launch_speed_mps=10.0,
        launch_pitch_deg=88.0,
        launch_roll_deg=5.0,
        duration_s=3.0,
        inertia_kg_m2=c1.geometry.inertia_kg_m2,
        inertia_products_kg_m2=c1.geometry.inertia_products_kg_m2,
    )
    assert not res_loop.diverged
    assert math.isfinite(res_loop.distance_m) and math.isfinite(res_loop.max_altitude_m)

    # Strong crosswind + yawed launch tests 3D wind-axis orthogonality and Dryden gust filter
    res_cross = sim.simulate(
        polar=polar,
        mass_kg=0.006,
        launch_speed_mps=8.0,
        launch_yaw_deg=25.0,
        wind_mps=(-1.0, 0.2, 2.5),
        gust_intensity=0.8,
        duration_s=3.0,
        inertia_kg_m2=c1.geometry.inertia_kg_m2,
        inertia_products_kg_m2=c1.geometry.inertia_products_kg_m2,
    )
    assert not res_cross.diverged
    assert res_cross.flight_time_s > 0.3


def test_nonlinear_elastica_bvp_matches_small_deflection_and_foreshortens_at_large_load() -> None:
    """True nonlinear elastica BVP must match w*L^4/(8*EI) at small load and soften at large load."""
    L = 0.10
    ei = 1.0e-3
    # Small load regime: y_tip ~ w * L^4 / (8 * EI)
    w_small = 0.05
    z_s, y_s, th_s = elastica_cantilever_tip(L, w_small, ei, n_steps=80)
    y_linear = w_small * (L ** 4) / (8.0 * ei)
    assert abs(y_s - y_linear) / y_linear < 0.015
    assert math.hypot(z_s, y_s) <= L + 1.0e-9

    # Large load regime (alpha = w*L^3/EI = 10): linear moment gives theta_lin = 10/6 = 1.667 > pi/2,
    # whereas true nonlinear elastica foreshortening yields a strictly smaller equilibrium tip angle.
    w_large = 10.0
    z_l, y_l, th_l = elastica_cantilever_tip(L, w_large, ei, n_steps=80)
    assert 0.0 < z_l < L
    assert 0.0 < y_l < L
    assert math.hypot(z_l, y_l) <= L + 1.0e-9
    assert th_l < 1.30


def test_calibration_forward_model_parity_and_openfoam_upgrades(tmp_path: Path) -> None:
    """Calibration _predict_point must include nose thickness drag & Polhamus Cm; OpenFOAM uses 2nd-order k/omega."""
    prof = CFDCalibrationProfile(polhamus_kv=1.8, x_ac_shift_c=-0.03)
    pt_thin = CFDCalibrationPoint(
        candidate_id="t0", ar=1.0, speed_mps=8.0, alpha_deg=10.0,
        vlm_cl=0.25, vlm_cd=0.025, vlm_cm=-0.02, cfd_cl=0.3, cfd_cd=0.05, cfd_cm=-0.03,
        nose_thickness_m=0.001, ref_chord_m=0.20,
    )
    pt_thick = CFDCalibrationPoint(
        candidate_id="t1", ar=1.0, speed_mps=8.0, alpha_deg=10.0,
        vlm_cl=0.25, vlm_cd=0.025, vlm_cm=-0.02, cfd_cl=0.3, cfd_cd=0.05, cfd_cm=-0.03,
        nose_thickness_m=0.006, ref_chord_m=0.20,
    )
    _, cd_thin, cm_kv = _predict_point(pt_thin, prof)
    _, cd_thick, _ = _predict_point(pt_thick, prof)
    assert cd_thick > cd_thin + 0.003

    _, _, cm_nokv = _predict_point(pt_thin, CFDCalibrationProfile(polhamus_kv=0.0, x_ac_shift_c=-0.03))
    # Positive Polhamus vortex lift produces a distinct pitch moment contribution (+0.08 + x_ac_shift_c) * cl_vortex
    assert cm_kv > cm_nokv

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="of-up")
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl")
    case_dir = generate_openfoam_case(
        stl_path=stl_path,
        case_dir=tmp_path / "of_lm",
        turbulence_model="kOmegaSSTLM",
    )
    assert "kOmegaSSTLM" in (case_dir / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
    assert "limitedLinear 1" in (case_dir / "system" / "fvSchemes").read_text(encoding="utf-8")
    assert "nSurfaceLayers 6" in (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
