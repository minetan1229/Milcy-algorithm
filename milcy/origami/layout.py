"""Canonical parametric origami layout coordinates (SSOT for 3D compiler, 2.5D kernel, and benchmark)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M, collar_crease, corner_crease, mirror_crease


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return 0.5 * (lo + hi)
    return max(lo, min(hi, val))


@dataclass(frozen=True)
class OrigamiLayoutParams:
    """Single Source of Truth geometric parameters shared by 3D compiler and 2.5D macro instructions."""

    keel_depth_ratio: float
    keel_beta: float
    keel_offset_u: float
    span_ratio: float
    wing_u: float
    dihedral: float
    elevon_left: float
    elevon_right: float
    winglet_u: float
    winglet_angle: float
    has_winglet: bool
    body_angle: float
    body_half: float
    wing_angle: float
    nose_len: float
    taper: float
    fold_count: int
    eff_nose_v: float
    crease_l: Tuple[Tuple[float, float], Tuple[float, float]]
    crease_r: Tuple[Tuple[float, float], Tuple[float, float]]
    collar_l: Tuple[Tuple[float, float], Tuple[float, float]]
    collar_r: Tuple[Tuple[float, float], Tuple[float, float]]
    wing_l_nose: float
    wing_r_nose: float
    elevon_v: float
    winglet_v_top: float
    winglet_v_top_r: float
    elevon_u_outer: float
    has_winglet_eff: bool
    winglet_l: Tuple[Tuple[float, float], Tuple[float, float]]
    winglet_r: Tuple[Tuple[float, float], Tuple[float, float]]
    elevon_l: Tuple[Tuple[float, float], Tuple[float, float]]
    elevon_r: Tuple[Tuple[float, float], Tuple[float, float]]
    tip_v: float
    tip_v2: float
    tip_v3: float
    nose_lock_l: Tuple[Tuple[float, float], Tuple[float, float]]
    nose_lock_r: Tuple[Tuple[float, float], Tuple[float, float]]
    nose_reinforce_l: Tuple[Tuple[float, float], Tuple[float, float]]
    nose_reinforce_r: Tuple[Tuple[float, float], Tuple[float, float]]
    nose_tuck_l: Tuple[Tuple[float, float], Tuple[float, float]]
    nose_tuck_r: Tuple[Tuple[float, float], Tuple[float, float]]


def compute_origami_layout_params(config: ParametricOrigamiConfig) -> OrigamiLayoutParams:
    """Compute canonical origami fold coordinates used identically by 3D VLM/6DoF and A4 macro steps."""
    keel_cfg = config.keel
    wing_cfg = config.wing
    nose_cfg = config.nose

    keel_depth_ratio = _clamp(float(keel_cfg.keel_depth_ratio), 0.05, 0.15)
    keel_beta = _clamp(keel_depth_ratio * 40.0, 1.0, 15.0)
    keel_offset_u = _clamp(float(keel_cfg.crease_offset_u), 0.48, 0.52)

    span_ratio = _clamp(float(wing_cfg.wingspan_ratio), 0.5, 0.9)
    keel_half_u = 0.5 - _clamp(0.30 + 0.18 * span_ratio, 0.30, 0.48)
    wing_u = _clamp(keel_offset_u - keel_half_u, 0.28, keel_offset_u - 0.02)
    dihedral = _clamp(float(wing_cfg.dihedral_deg), -5.0, 15.0)
    elevon_left = _clamp(float(wing_cfg.elevon_left_deg), -15.0, 15.0)
    elevon_right = _clamp(float(wing_cfg.elevon_right_deg), -15.0, 15.0)
    winglet_u = _clamp(0.115 * (1.0 - span_ratio * 0.15), 0.085, 0.125)
    winglet_angle = _clamp(float(wing_cfg.winglet_angle_deg), 10.0, 85.0)
    has_winglet = bool(wing_cfg.has_winglet)

    body_angle = 180.0 - keel_beta
    body_half = body_angle * 0.5
    wing_angle = body_half - dihedral

    nose_len = _clamp(float(nose_cfg.nose_length_ratio), 0.22, 0.55)
    taper = _clamp(float(nose_cfg.taper_ratio), 0.40, 0.85)
    fold_count = int(_clamp(float(nose_cfg.fold_count), 3, 6))

    # Uncut A4 sheet constraint: bisector must hit top edge v=1.0 (requires v >= 1 - 105/297 = 0.6465)
    eff_nose_v = _clamp(0.71 - 0.08 * nose_len - 0.04 * (taper - 0.65), 0.6465, 0.72)

    crease_l = corner_crease(eff_nose_v, center_u=keel_offset_u, side="left")
    crease_r = corner_crease(eff_nose_v, center_u=keel_offset_u, side="right")
    collar_l = collar_crease(crease_l[0], crease_l[1], center_u=keel_offset_u, side="left")
    collar_r = collar_crease(crease_r[0], crease_r[1], center_u=keel_offset_u, side="right")

    # Parallel wing fold (wing_l_nose == wing_u) mirrored across keel_offset_u keeps equal keel height
    wing_l_nose = wing_u
    wing_r_nose = _clamp(2.0 * keel_offset_u - wing_l_nose, keel_offset_u + 0.02, 0.72)
    # Uncut diagonal trailing-edge elevon & swept winglet geometry (zero internal T-junctions)
    collar_v_out_l = float(collar_l[0][1])
    collar_v_out_r = float(collar_r[1][1])
    v_el_out_l = min(0.075, 0.72 * collar_v_out_l)
    v_el_out_r = min(0.075, 0.72 * collar_v_out_r)
    elevon_v = min(v_el_out_l, v_el_out_r)
    elevon_u_outer = 0.0

    col_du = collar_l[1][0] - collar_l[0][0]
    col_dv = collar_l[1][1] - collar_l[0][1]
    if abs(col_du) > 1.0e-6:
        t_wl = (winglet_u - collar_l[0][0]) / col_du
        winglet_v_top = _clamp(collar_l[0][1] + t_wl * col_dv, v_el_out_l + 0.08, 0.96)
    else:
        winglet_v_top = 0.75

    wl_u_r = 1.0 - winglet_u
    col_r_du = collar_r[1][0] - collar_r[0][0]
    col_r_dv = collar_r[1][1] - collar_r[0][1]
    if abs(col_r_du) > 1.0e-6:
        t_wl_r = (wl_u_r - collar_r[0][0]) / col_r_du
        winglet_v_top_r = _clamp(collar_r[0][1] + t_wl_r * col_r_dv, v_el_out_r + 0.08, 0.96)
    else:
        winglet_v_top_r = 0.75

    el_l_inner_u = _clamp(wing_u - 0.005, 0.02, wing_u - 0.005)
    el_r_inner_u = _clamp(wing_r_nose + 0.005, wing_r_nose + 0.005, 0.98)
    elevon_l_seg = ((0.0, v_el_out_l), (el_l_inner_u, 0.0))
    elevon_r_seg = ((el_r_inner_u, 0.0), (1.0, v_el_out_r))
    winglet_l_seg = ((0.0, v_el_out_l + 0.005), (winglet_u, winglet_v_top))
    winglet_r_seg = ((1.0, v_el_out_r + 0.005), (wl_u_r, winglet_v_top_r))
    has_winglet_eff = bool(
        has_winglet
        and winglet_v_top >= (v_el_out_l + 0.06)
        and winglet_v_top_r >= (v_el_out_r + 0.06)
    )

    tip_v = _clamp(eff_nose_v + 0.25, 0.88, 0.92)
    tip_v2 = _clamp(eff_nose_v - 0.02, 0.62, 0.70)
    tip_v3 = _clamp(eff_nose_v + 0.12, 0.76, 0.84)

    # Canonical 3D-truth nose lock / reinforce / tuck creases (SSOT shared by compiler & 2.5D kernel)
    from milcy.origami.compiler import _clip_line_to_unit_square, _segment_intersection_2d
    from milcy.origami.kernel_25d import make_reflection_matrix, matvec3

    u_cl = _clamp(collar_l[0][0] + ((tip_v - collar_l[0][1]) / (collar_l[1][1] - collar_l[0][1])) * (collar_l[1][0] - collar_l[0][0]), 0.0, keel_offset_u - 1.0e-3)
    u_cr = _clamp(collar_r[0][0] + ((tip_v - collar_r[0][1]) / (collar_r[1][1] - collar_r[0][1])) * (collar_r[1][0] - collar_r[0][0]), keel_offset_u + 1.0e-3, 1.0)
    nose_lock_l = ((u_cl, tip_v), (keel_offset_u, tip_v))
    nose_lock_r = ((u_cr, tip_v), (keel_offset_u, tip_v))

    c_du, c_dv = collar_l[1][0] - collar_l[0][0], collar_l[1][1] - collar_l[0][1]
    m_col = make_reflection_matrix(collar_l[0], (c_du, c_dv), SHEET_WIDTH_M, SHEET_LENGTH_M)
    b5 = (keel_offset_u - 0.01, min(tip_v - 0.03, tip_v2 + 0.20))
    rf_p0, rf_p1 = _clip_line_to_unit_square(matvec3(m_col, (b5[0], b5[1], 1.0))[:2], matvec3(m_col, (b5[0] - 0.02 * c_du, b5[1] - 0.02 * c_dv, 1.0))[:2])
    hit_crn, pt_crn = _segment_intersection_2d(rf_p0, rf_p1, crease_l[0], crease_l[1])
    nose_reinforce_l = (pt_crn if hit_crn else rf_p0, rf_p1)
    if abs(keel_offset_u - 0.5) < 1.0e-9:
        nose_reinforce_r = mirror_crease(nose_reinforce_l)
    else:
        cr_du, cr_dv = collar_r[0][0] - collar_r[1][0], collar_r[0][1] - collar_r[1][1]
        m_col_r = make_reflection_matrix(collar_r[1], (cr_du, cr_dv), SHEET_WIDTH_M, SHEET_LENGTH_M)
        b5r = (keel_offset_u + 0.01, min(tip_v - 0.03, tip_v2 + 0.20))
        rfr0, rfr1 = _clip_line_to_unit_square(matvec3(m_col_r, (b5r[0] - 0.02 * cr_du, b5r[1] - 0.02 * cr_dv, 1.0))[:2], matvec3(m_col_r, (b5r[0], b5r[1], 1.0))[:2])
        hit_crnr, pt_crnr = _segment_intersection_2d(rfr0, rfr1, crease_r[0], crease_r[1])
        nose_reinforce_r = (rfr0, pt_crnr if hit_crnr else rfr1)

    m_crn = make_reflection_matrix(crease_l[0], (crease_l[1][0] - crease_l[0][0], crease_l[1][1] - crease_l[0][1]), SHEET_WIDTH_M, SHEET_LENGTH_M)
    b6 = (keel_offset_u - 0.02, eff_nose_v + 0.50 * (tip_v - eff_nose_v))
    nose_tuck_l = _clip_line_to_unit_square(matvec3(m_crn, (b6[0], b6[1], 1.0))[:2], matvec3(m_crn, (b6[0] - 0.02 * c_du, b6[1] - 0.02 * c_dv, 1.0))[:2])
    if abs(keel_offset_u - 0.5) < 1.0e-9:
        nose_tuck_r = mirror_crease(nose_tuck_l)
    else:
        cr_du, cr_dv = collar_r[0][0] - collar_r[1][0], collar_r[0][1] - collar_r[1][1]
        m_crn_r = make_reflection_matrix(crease_r[1], (crease_r[0][0] - crease_r[1][0], crease_r[0][1] - crease_r[1][1]), SHEET_WIDTH_M, SHEET_LENGTH_M)
        b6r = (keel_offset_u + 0.02, eff_nose_v + 0.50 * (tip_v - eff_nose_v))
        nose_tuck_r = _clip_line_to_unit_square(matvec3(m_crn_r, (b6r[0] - 0.02 * cr_du, b6r[1] - 0.02 * cr_dv, 1.0))[:2], matvec3(m_crn_r, (b6r[0], b6r[1], 1.0))[:2])

    return OrigamiLayoutParams(
        keel_depth_ratio=keel_depth_ratio,
        keel_beta=keel_beta,
        keel_offset_u=keel_offset_u,
        span_ratio=span_ratio,
        wing_u=wing_u,
        dihedral=dihedral,
        elevon_left=elevon_left,
        elevon_right=elevon_right,
        winglet_u=winglet_u,
        winglet_angle=winglet_angle,
        has_winglet=has_winglet,
        body_angle=body_angle,
        body_half=body_half,
        wing_angle=wing_angle,
        nose_len=nose_len,
        taper=taper,
        fold_count=fold_count,
        eff_nose_v=eff_nose_v,
        crease_l=crease_l,
        crease_r=crease_r,
        collar_l=collar_l,
        collar_r=collar_r,
        wing_l_nose=wing_l_nose,
        wing_r_nose=wing_r_nose,
        elevon_v=elevon_v,
        winglet_v_top=winglet_v_top,
        winglet_v_top_r=winglet_v_top_r,
        elevon_u_outer=elevon_u_outer,
        has_winglet_eff=has_winglet_eff,
        winglet_l=winglet_l_seg,
        winglet_r=winglet_r_seg,
        elevon_l=elevon_l_seg,
        elevon_r=elevon_r_seg,
        tip_v=tip_v,
        tip_v2=tip_v2,
        tip_v3=tip_v3,
        nose_lock_l=nose_lock_l,
        nose_lock_r=nose_lock_r,
        nose_reinforce_l=nose_reinforce_l,
        nose_reinforce_r=nose_reinforce_r,
        nose_tuck_l=nose_tuck_l,
        nose_tuck_r=nose_tuck_r,
    )


