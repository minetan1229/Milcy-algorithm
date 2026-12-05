"""Regression tests for ISS-508: post-stall CL ceiling & attached aero parity,
roll-yaw damping passivity (D_s <= 0), VLM inverted normal handling, and OpenFOAM
alpha wind->body moment transform & low-Re kOmegaSSTLM default.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.aero.aero_model import evaluate_attached_aero, evaluate_attached_aero_scalar
from milcy.aero.benchmark import DeterministicFlightBenchmark
import pytest

from milcy.aero.vlm import extract_vlm_panels_from_faces
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import FoldedFace


def test_iss508_poststall_cl_bounded_by_cl_max_and_vector_scalar_parity() -> None:
    """PHY-3: Across [-180, +180] deg, |CL(alpha)| <= cl_max + 1e-6 and vector == scalar within < 1e-12."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss508-polar")
    pol = bench.build_polar(cand, speed_mps=8.0)

    alphas_deg = np.linspace(-180.0, 180.0, 721)
    alphas = np.radians(alphas_deg)
    a_stall = math.radians(float(pol.stall_alpha_deg))
    inv_st = 1.0 / max(math.radians(45.0) - a_stall, 1.0e-6)
    t_s = np.clip((np.abs(alphas) - a_stall) * inv_st, 0.0, 1.0)
    w_s = t_s * t_s * (3.0 - 2.0 * t_s)
    sa, ca = np.sin(alphas), np.cos(alphas)
    x_ac = pol.cm_alpha / max(pol.cl_alpha, 0.2)

    cl_att_v, cl_v_v, cd_att_v, cm_att_v = evaluate_attached_aero(
        alpha=alphas,
        cl_lin=pol.cl0 + pol.cl_alpha * alphas,
        cm_lin=pol.cm0 + pol.cm_alpha * alphas,
        cd0=pol.cd0,
        induced_k=pol.induced_k,
        polhamus_kv=pol.polhamus_kv,
        x_ac_rel=x_ac,
        polhamus_cm_coeff=pol.polhamus_cm_coeff,
        cl_max=pol.cl_max,
        xp=np,
        sin_alpha=sa,
        cos_alpha=ca,
    )
    cl_plate_amp = min(2.0, 2.0 * (pol.cl_max / 0.77) * 0.90)
    cl_total = (1.0 - w_s) * cl_att_v + w_s * (cl_plate_amp * sa * ca * np.abs(ca))
    assert float(np.max(np.abs(cl_total))) <= pol.cl_max + 1.0e-6

    # Bit-level parity between vector and scalar paths, plus continuous vortex drag & bounded Cm at saturation
    prev_cd = 0.0
    for idx in range(0, len(alphas), 12):
        a = float(alphas[idx])
        c_a, c_v, d_a, m_a = evaluate_attached_aero_scalar(
            a,
            pol.cl0 + pol.cl_alpha * a,
            pol.cm0 + pol.cm_alpha * a,
            pol.cd0,
            pol.induced_k,
            pol.polhamus_kv,
            x_ac,
            pol.polhamus_cm_coeff,
            pol.cl_max,
            float(sa[idx]),
            float(ca[idx]),
        )
        assert abs(c_a - float(cl_att_v[idx])) < 1.0e-12
        assert abs(c_v - float(cl_v_v[idx])) < 1.0e-12
        assert abs(d_a - float(cd_att_v[idx])) < 1.0e-12
        assert abs(m_a - float(cm_att_v[idx])) < 1.0e-12

    # At high positive alpha (10 -> 20 deg) with low cl_max, cd_att must not drop and cm_att stays bounded
    for deg in (10.0, 14.0, 20.0):
        ar = math.radians(deg)
        _, _, cd_val, cm_val = evaluate_attached_aero_scalar(ar, 2.5 * ar, -0.35 * ar, 0.03, 0.4, 1.5, -0.14, 0.08, 0.5575)
        assert cd_val >= prev_cd
        prev_cd = cd_val
        assert abs(cm_val) < 0.12


def test_iss508_roll_yaw_damping_matrix_strictly_passive() -> None:
    """PHY-4: For extreme low-damping clip (cl_p=-0.06, cn_r=-0.015, CL=0.8), rotational damping power <= 0."""
    cl_p, cn_r, cl = -0.06, -0.015, 0.8
    passivity_s = min(1.0, (0.9 * math.sqrt(max(cl_p * cn_r, 0.0))) / (0.0625 * abs(cl) + 1.0e-12))
    D = np.array([[cl_p, -0.25 * cl * passivity_s], [0.125 * cl * passivity_s, cn_r]], dtype=np.float64)
    Ds = 0.5 * (D + D.T)
    max_eig = float(np.max(np.linalg.eigvalsh(Ds)))
    assert max_eig <= 0.0, f"Non-passive damping matrix: max_eig(Ds)={max_eig}"

    # Verify negative power tau_damp . omega <= 0 at the worst-case eigenvector (p=5.33, q=-8.46)
    omega = np.array([5.33, -8.46], dtype=np.float64)
    p_rot = float(omega @ D @ omega)
    assert p_rot <= 0.0


def test_iss508_vlm_distinguishes_explicitly_inverted_mesh() -> None:
    """CHAOS-10: An explicitly upside-down (-Y normal) wing mesh must warn and preserve -Y panel normals."""
    poly_up = [(0.10, 0.0, -0.08), (-0.10, 0.0, -0.08), (-0.10, 0.0, 0.08), (0.10, 0.0, 0.08)]
    n_up = np.cross(np.array(poly_up[1]) - np.array(poly_up[0]), np.array(poly_up[2]) - np.array(poly_up[0]))
    if n_up[1] < 0.0:
        poly_up = list(reversed(poly_up))
    poly_down = list(reversed(poly_up))

    f_up = FoldedFace(fid=0, poly3d=poly_up, normal=(0.0, 1.0, 0.0), centroid3d=(0.0, 0.0, 0.0), area_m2=0.032, front=True, group="wing_l", level=0, role="w", parent=None)
    f_dn = FoldedFace(fid=0, poly3d=poly_down, normal=(0.0, -1.0, 0.0), centroid3d=(0.0, 0.0, 0.0), area_m2=0.032, front=True, group="wing_l", level=0, role="w", parent=None)

    panels_up = extract_vlm_panels_from_faces([f_up], n_span=6, n_chord=3)
    assert panels_up and all(float(p.normal[1]) > 0.5 for p in panels_up)

    with pytest.warns(UserWarning, match="inverted"):
        panels_dn = extract_vlm_panels_from_faces([f_dn], n_span=6, n_chord=3)
    assert panels_dn and all(float(p.normal[1]) < -0.5 for p in panels_dn)


def test_iss508_openfoam_alpha_moment_transform_and_low_re_default(tmp_path: Path) -> None:
    """PHY-5 & PHY-6: parse_openfoam_force_coeffs restores body (Cl, Cn) at alpha=15 deg; default model is kOmegaSSTLM."""
    coeff_path = tmp_path / "coefficient.dat"
    a15 = math.radians(15.0)
    # True body-frame (Cl=0.0, Cn=-0.05) -> wind-axis OpenFOAM (CmRoll_OF, CmYaw_OF)
    cmr_of = -math.cos(a15) * 0.0 + math.sin(a15) * (-0.05)
    cmy_of = math.sin(a15) * 0.0 + math.cos(a15) * (-0.05)
    coeff_path.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        f"100 0.05 0.0 0.3 {cmr_of:.10f} -0.01 {cmy_of:.10f}\n"
        f"200 0.05 0.0 0.3 {cmr_of:.10f} -0.01 {cmy_of:.10f}\n"
        f"300 0.05 0.0 0.3 {cmr_of:.10f} -0.01 {cmy_of:.10f}\n",
        encoding="utf-8",
    )
    parsed = parse_openfoam_force_coeffs(coeff_path, body_frame_signs=True, alpha_deg=15.0)
    assert abs(parsed["cm_roll"] - 0.0) < 1.0e-6
    assert abs(parsed["cm_yaw"] - (-0.05)) < 1.0e-6

    # Default generate_openfoam_case must use low-Re transitional kOmegaSSTLM + low-Re wall BCs
    stl_dummy = tmp_path / "plane.stl"
    stl_dummy.write_text("solid plane\nendsolid plane\n", encoding="utf-8")
    case_dir = generate_openfoam_case(stl_dummy, tmp_path / "of_default")
    turb_txt = (case_dir / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
    k_txt = (case_dir / "0" / "k").read_text(encoding="utf-8")
    nut_txt = (case_dir / "0" / "nut").read_text(encoding="utf-8")
    assert "kOmegaSSTLM" in turb_txt
    assert "kLowReWallFunction" in k_txt
    assert "nutLowReWallFunction" in nut_txt


def test_iss508_zero_lift_preserves_cm0_without_sat_scale_singularity() -> None:
    """BUG-508-1: At cl_raw == 0.0 and |cl_raw| == 1e-13 (unsaturated), sat_scale must be strictly 1.0 preserving cm0."""
    cl_vals = np.array([-1.0e-6, -1.0e-11, -1.0e-13, 0.0, 1.0e-13, 1.0e-11, 1.0e-6], dtype=np.float64)
    zeros = np.zeros_like(cl_vals)
    cm_in = np.full_like(cl_vals, 0.05)
    cl_att_v, cl_v_v, cd_att_v, cm_att_v = evaluate_attached_aero(
        alpha=zeros,
        cl_lin=cl_vals,
        cm_lin=cm_in,
        cd0=0.03,
        induced_k=0.4,
        polhamus_kv=1.5,
        x_ac_rel=-0.14,
        polhamus_cm_coeff=0.08,
        cl_max=0.6,
        xp=np,
    )
    for idx, cl_val in enumerate(cl_vals):
        cl_a_s, cl_v_s, cd_a_s, cm_a_s = evaluate_attached_aero_scalar(
            0.0, float(cl_val), 0.05, 0.03, 0.4, 1.5, -0.14, 0.08, 0.6
        )
        assert abs(float(cm_att_v[idx]) - 0.05) < 1.0e-15, f"vec cm_att lost at cl_lin={cl_val}: {cm_att_v[idx]}"
        assert abs(cm_a_s - 0.05) < 1.0e-15, f"scalar cm_att lost at cl_lin={cl_val}: {cm_a_s}"
        assert abs(float(cl_att_v[idx]) - cl_a_s) < 1.0e-15
        assert abs(float(cl_v_v[idx]) - cl_v_s) < 1.0e-15
        assert abs(float(cd_att_v[idx]) - cd_a_s) < 1.0e-15
