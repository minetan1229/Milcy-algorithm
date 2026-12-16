"""Canonical parametric origami layout coordinates (SSOT for 3D compiler, 2.5D kernel, and benchmark)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M, collar_crease, corner_crease


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))




def _rodrigues_3d(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm <= 1.0e-15 or abs(angle_rad) <= 1.0e-15:
        return np.eye(3, dtype=float)
    a = axis / norm
    k_mat = np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]],
        dtype=float,
    )
    return np.eye(3, dtype=float) + math.sin(angle_rad) * k_mat + (1.0 - math.cos(angle_rad)) * (k_mat @ k_mat)


def _solve_4valent_winglet_gusset_left(
    v_u: float,
    v_v: float,
    wing_u: float,
    winglet_angle_deg: float,
    elevon_deg: float,
    *,
    on_keel: bool = False,
    u_limit: float = 0.0,
) -> Tuple[Tuple[float, float], Tuple[float, float], float, bool]:
    """Closed-form 4-valent rigid-origami gusset crease e4 at V=(v_u, v_v).

    Solves R(e1, phi1) @ R(e4, phi4) @ e1 = R(e2, phi2) @ e1 in flat-sheet coordinates
    so the trailing shared seam along e3 = -e1 closes with 0.000000 mm gap.
    When on_keel=True (elevon_deg < 0), anchors the vertex on body_l so the upward winglet stays undeformed.
    """
    dx2 = (0.0 - v_v) * SHEET_LENGTH_M
    dz2 = (wing_u - v_u) * SHEET_WIDTH_M
    l2 = math.hypot(dx2, dz2)
    e2 = np.array([dx2 / l2, 0.0, dz2 / l2], dtype=float)
    e1 = np.array([1.0, 0.0, 0.0], dtype=float)

    phi1 = math.radians(winglet_angle_deg)
    phi2 = math.radians(elevon_deg) if on_keel else -math.radians(elevon_deg)
    r_wl = _rodrigues_3d(e1, phi1)
    r_el = _rodrigues_3d(e2, phi2)

    v_img = (r_wl.T @ r_el) @ e1
    w = v_img - e1
    th4 = math.atan2(-float(w[0]), float(w[2]))
    if (math.sin(th4) < 0.0) if on_keel else (math.sin(th4) > 0.0):
        th4 += math.pi
    e4 = np.array([math.cos(th4), 0.0, math.sin(th4)], dtype=float)

    u_ref = e1 - float(np.dot(e1, e4)) * e4
    v_ref = v_img - float(np.dot(v_img, e4)) * e4
    phi4 = math.atan2(
        float(np.dot(e4, np.cross(u_ref, v_ref))),
        float(np.dot(u_ref, v_ref)),
    )

    du_ds = float(e4[2]) / SHEET_WIDTH_M
    dv_ds = float(e4[0]) / SHEET_LENGTH_M
    s_cands = []
    if on_keel and du_ds > 1.0e-12:
        s_cands.append((u_limit - v_u) / du_ds)
    elif not on_keel and du_ds < -1.0e-12:
        s_cands.append((0.0 - v_u) / du_ds)
    if dv_ds < -1.0e-12:
        s_cands.append((0.0 - v_v) / dv_ds)
    elif not on_keel and dv_ds > 1.0e-12:
        s_cands.append((1.0 - v_v) / dv_ds)
    s_hit = min((s for s in s_cands if s > 1.0e-12), default=0.1)
    u_hit = _clamp(v_u + s_hit * du_ds, v_u, u_limit) if on_keel else _clamp(v_u + s_hit * du_ds, 0.0, v_u)
    v_hit = _clamp(v_v + s_hit * dv_ds, 0.0, 1.0)
    if on_keel:
        return (v_u, v_v), (u_hit, v_hit), math.degrees(abs(phi4)), (phi4 < 0.0)
    return (u_hit, v_hit), (v_u, v_v), math.degrees(abs(phi4)), (phi4 >= 0.0)


def validate_4valent_gusset_vertex(
    v_u: float,
    v_v: float,
    wing_u: float,
    winglet_angle_deg: float,
    elevon_deg: float,
    *,
    on_keel: bool = False,
    u_limit: float = 0.0,
    min_sector_deg: float = 5.0,
    max_gusset_fold_deg: float = 175.0,
) -> dict[str, object]:
    """Verify spherical closure, 360-deg sector sum, and non-sliver geometry of a 4-valent gusset."""
    p0, p1, phi4_deg, is_up = _solve_4valent_winglet_gusset_left(
        v_u, v_v, wing_u, winglet_angle_deg, elevon_deg, on_keel=on_keel, u_limit=u_limit,
    )
    dx2 = (0.0 - v_v) * SHEET_LENGTH_M
    dz2 = (wing_u - v_u) * SHEET_WIDTH_M
    l2 = max(math.hypot(dx2, dz2), 1.0e-12)
    e1 = np.array([1.0, 0.0, 0.0], dtype=float)
    e2 = np.array([dx2 / l2, 0.0, dz2 / l2], dtype=float)
    e3 = -e1
    phi1 = math.radians(winglet_angle_deg)
    phi2 = math.radians(elevon_deg) if on_keel else -math.radians(elevon_deg)
    r_wl = _rodrigues_3d(e1, phi1)
    r_el = _rodrigues_3d(e2, phi2)
    v_img = (r_wl.T @ r_el) @ e1
    w = v_img - e1
    th4 = math.atan2(-float(w[0]), float(w[2]))
    if (math.sin(th4) < 0.0) if on_keel else (math.sin(th4) > 0.0):
        th4 += math.pi
    e4 = np.array([math.cos(th4), 0.0, math.sin(th4)], dtype=float)
    u_ref = e1 - float(np.dot(e1, e4)) * e4
    v_ref = v_img - float(np.dot(v_img, e4)) * e4
    phi4 = math.atan2(float(np.dot(e4, np.cross(u_ref, v_ref))), float(np.dot(u_ref, v_ref)))
    # Full SO(3) 4-crease loop closure: M = R(e2,-phi2) R(e1,phi1) R(e4,phi4) must be a pure rotation about e1 (closing e3=-e1)
    m_loop = r_el.T @ r_wl @ _rodrigues_3d(e4, phi4)
    phi3_rad = math.atan2(float(m_loop[2, 1]), float(m_loop[1, 1]))
    so3_res = float(np.linalg.norm(_rodrigues_3d(e1, -phi3_rad) @ m_loop - np.eye(3, dtype=float), ord="fro"))
    angles = sorted(math.degrees(math.atan2(float(vec[2]), float(vec[0]))) % 360.0 for vec in (e1, e2, e3, e4))
    sectors = [(angles[(i + 1) % 4] - angles[i]) % 360.0 for i in range(4)]
    sector_sum = float(sum(sectors))
    min_sec = float(min(sectors))
    in_bounds = all(0.0 <= c <= 1.0 for pt in (p0, p1) for c in pt)
    reasons: list[str] = []
    if not math.isfinite(so3_res) or so3_res >= 1.0e-6:
        reasons.append(f"4-valent gusset SO(3) loop closure residual {so3_res:.3e} >= 1e-6")
    if abs(sector_sum - 360.0) >= 1.0e-4:
        reasons.append(f"4-valent gusset sector angle sum {sector_sum:.4f} deg != 360 deg")
    if min_sec < float(min_sector_deg):
        reasons.append(f"4-valent gusset sliver sector {min_sec:.2f} deg < {min_sector_deg:.1f} deg")
    if float(phi4_deg) >= float(max_gusset_fold_deg):
        reasons.append(f"4-valent gusset fold angle {phi4_deg:.2f} deg >= {max_gusset_fold_deg:.1f} deg self-penetration limit")
    if not in_bounds:
        reasons.append("4-valent gusset crease endpoint outside unit sheet [0, 1]^2")
    return {
        "valid": len(reasons) == 0,
        "closure_residual": so3_res,
        "so3_closure_residual": so3_res,
        "induced_seam_fold_deg": math.degrees(phi3_rad),
        "sector_sum_deg": sector_sum,
        "min_sector_deg": min_sec,
        "gusset_angle_deg": float(phi4_deg),
        "mountain": bool(is_up),
        "reasons": reasons,
    }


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
    elevon_u_outer: float
    tip_v: float
    tip_v2: float
    tip_v3: float
    has_winglet_eff: bool
    elevon_l_crease: Tuple[Tuple[float, float], Tuple[float, float]]
    elevon_r_crease: Tuple[Tuple[float, float], Tuple[float, float]]
    elevon_gusset_l_crease: Optional[Tuple[Tuple[float, float], Tuple[float, float]]]
    elevon_gusset_l_angle_deg: float
    elevon_gusset_l_up: bool
    elevon_gusset_r_crease: Optional[Tuple[Tuple[float, float], Tuple[float, float]]]
    elevon_gusset_r_angle_deg: float
    elevon_gusset_r_up: bool
    elevon_gusset_l_group: str = "winglet_l"
    elevon_gusset_r_group: str = "winglet_r"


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

    # Uncut A4 sheet constraint: both bisectors must hit top edge v=1.0 (v >= 1 - (W/L)*min(u_c, 1-u_c))
    min_eff_nose_v = max(0.6465, 1.0 - (SHEET_WIDTH_M / SHEET_LENGTH_M) * min(keel_offset_u, 1.0 - keel_offset_u) + 3.5e-5)
    eff_nose_v = _clamp(0.71 - 0.08 * nose_len - 0.04 * (taper - 0.65), min_eff_nose_v, 0.72)

    crease_l = corner_crease(eff_nose_v, center_u=keel_offset_u, side="left")
    crease_r = corner_crease(eff_nose_v, center_u=keel_offset_u, side="right")
    collar_l = collar_crease(crease_l[0], crease_l[1], center_u=keel_offset_u, side="left")
    collar_r = collar_crease(crease_r[0], crease_r[1], center_u=keel_offset_u, side="right")

    # Parallel wing fold (wing_l_nose == wing_u) mirrored across keel_offset_u keeps equal keel height
    wing_l_nose = wing_u
    wing_r_nose = _clamp(2.0 * keel_offset_u - wing_l_nose, keel_offset_u + 0.02, 0.72)
    elevon_v = 0.16

    col_du = collar_l[1][0] - collar_l[0][0]
    col_dv = collar_l[1][1] - collar_l[0][1]
    if abs(col_du) > 1.0e-6:
        t_wl = (winglet_u - collar_l[0][0]) / col_du
        winglet_v_top = _clamp(collar_l[0][1] + t_wl * col_dv, elevon_v + 0.08, 0.96)
    else:
        winglet_v_top = 0.75
    if abs(col_dv) > 1.0e-6:
        t_el = (elevon_v - collar_l[0][1]) / col_dv
        elevon_u_outer = _clamp(collar_l[0][0] + t_el * col_du, 0.0, wing_u - 0.05)
    else:
        elevon_u_outer = 0.0

    tip_v = _clamp(eff_nose_v + 0.25, 0.88, 0.92)
    tip_v2 = _clamp(eff_nose_v - 0.02, 0.62, 0.70)
    tip_v3 = _clamp(eff_nose_v + 0.12, 0.76, 0.84)

    # ISS-801: Vertical winglet preserved + strict uncut diagonal elevon + closed-form 4-valent gusset
    has_winglet_eff = bool(has_winglet and winglet_v_top >= (elevon_v + 0.06))
    elevon_gusset_l_crease: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    elevon_gusset_l_angle_deg = 0.0
    elevon_gusset_l_up = True
    elevon_gusset_l_group = "winglet_l"
    elevon_gusset_r_crease: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    elevon_gusset_r_angle_deg = 0.0
    elevon_gusset_r_up = True
    elevon_gusset_r_group = "winglet_r"

    if has_winglet_eff:
        if elevon_left < -1.0e-6:
            elevon_l_crease = ((winglet_u, 0.0), (wing_u, elevon_v))
            gl0, gl1, gl_ang, gl_up = _solve_4valent_winglet_gusset_left(
                wing_u, elevon_v, winglet_u, wing_angle, elevon_left, on_keel=True, u_limit=keel_offset_u
            )
            elevon_gusset_l_crease = (gl0, gl1)
            elevon_gusset_l_angle_deg = gl_ang
            elevon_gusset_l_up = gl_up
            elevon_gusset_l_group = "body_l"
        else:
            elevon_l_crease = ((winglet_u, elevon_v), (wing_u, 0.0))
            if elevon_left > 1.0e-6:
                gl0, gl1, gl_ang, gl_up = _solve_4valent_winglet_gusset_left(
                    winglet_u, elevon_v, wing_u, winglet_angle, elevon_left
                )
                elevon_gusset_l_crease = (gl0, gl1)
                elevon_gusset_l_angle_deg = gl_ang
                elevon_gusset_l_up = gl_up
        if elevon_right < -1.0e-6:
            elevon_r_crease = ((wing_r_nose, elevon_v), (1.0 - winglet_u, 0.0))
            gr0, gr1, gr_ang, gr_up = _solve_4valent_winglet_gusset_left(
                1.0 - wing_r_nose, elevon_v, winglet_u, wing_angle, elevon_right, on_keel=True, u_limit=1.0 - keel_offset_u
            )
            elevon_gusset_r_crease = ((1.0 - gr1[0], gr1[1]), (1.0 - gr0[0], gr0[1]))
            elevon_gusset_r_angle_deg = gr_ang
            elevon_gusset_r_up = gr_up
            elevon_gusset_r_group = "body_r"
        else:
            elevon_r_crease = ((wing_r_nose, 0.0), (1.0 - winglet_u, elevon_v))
            if elevon_right > 1.0e-6:
                gr0, gr1, gr_ang, gr_up = _solve_4valent_winglet_gusset_left(
                    winglet_u, elevon_v, 1.0 - wing_r_nose, winglet_angle, elevon_right
                )
                # Mirror across u = 0.5 with p0 -> p1 going outboard so side=-1 stays trailing edge
                elevon_gusset_r_crease = ((1.0 - gr1[0], gr1[1]), (1.0 - gr0[0], gr0[1]))
                elevon_gusset_r_angle_deg = gr_ang
                elevon_gusset_r_up = gr_up
    else:
        elevon_l_crease = ((0.0, elevon_v), (wing_u, 0.0))
        elevon_r_crease = ((wing_r_nose, 0.0), (1.0, elevon_v))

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
        elevon_u_outer=elevon_u_outer,
        tip_v=tip_v,
        tip_v2=tip_v2,
        tip_v3=tip_v3,
        has_winglet_eff=has_winglet_eff,
        elevon_l_crease=elevon_l_crease,
        elevon_r_crease=elevon_r_crease,
        elevon_gusset_l_crease=elevon_gusset_l_crease,
        elevon_gusset_l_angle_deg=elevon_gusset_l_angle_deg,
        elevon_gusset_l_up=elevon_gusset_l_up,
        elevon_gusset_r_crease=elevon_gusset_r_crease,
        elevon_gusset_r_angle_deg=elevon_gusset_r_angle_deg,
        elevon_gusset_r_up=elevon_gusset_r_up,
        elevon_gusset_l_group=elevon_gusset_l_group,
        elevon_gusset_r_group=elevon_gusset_r_group,
    )


