"""Canonical parametric origami layout coordinates (SSOT for 3D compiler, 2.5D kernel, and benchmark)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.domain import collar_crease, corner_crease


def _clamp(val: float, lo: float, hi: float) -> float:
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
    elevon_u_outer: float
    tip_v: float
    tip_v2: float
    tip_v3: float


def compute_origami_layout_params(config: ParametricOrigamiConfig) -> OrigamiLayoutParams:
    """Compute canonical origami fold coordinates used identically by 3D VLM/6DoF and A4 macro steps."""
    keel_cfg = config.keel
    wing_cfg = config.wing
    nose_cfg = config.nose

    nose_len = _clamp(float(nose_cfg.nose_length_ratio), 0.22, 0.55)
    taper = _clamp(float(nose_cfg.taper_ratio), 0.40, 0.85)
    fold_count = int(_clamp(float(nose_cfg.fold_count), 3, 6))

    keel_depth_ratio = _clamp(float(keel_cfg.keel_depth_ratio), 0.05, 0.15)
    keel_beta_nom = _clamp(keel_depth_ratio * 40.0, 1.0, 15.0)
    has_lock_fold = bool(getattr(keel_cfg, "has_lock_fold", True))
    paper_gsm = _clamp(float(getattr(config, "paper_gsm", 100.0)), 40.0, 200.0)
    # Without a dedicated mechanical Nakamura lock crease in the current grammar, even
    # tightly-creased/nose-clamped keels (has_lock_fold=True) retain non-zero elastic
    # residual spring-back scaling with fold stack and paper thickness (stronger clamping
    # when fold_count >= 4 includes nose_lock); has_lock_fold=False opens at full spring-back.
    base_spring_deg = 2.5 * max(1, fold_count - 2) * (paper_gsm / 100.0)
    if has_lock_fold:
        clamp_retention = 0.25 if fold_count >= 4 else 0.40
        spring_back_deg = _clamp(clamp_retention * base_spring_deg, 0.5, 8.0)
    else:
        spring_back_deg = _clamp(base_spring_deg, 0.0, 20.0)
    keel_beta = _clamp(keel_beta_nom + spring_back_deg, 1.0, 35.0)
    keel_offset_u = _clamp(float(keel_cfg.crease_offset_u), 0.48, 0.52)

    span_ratio = _clamp(float(wing_cfg.wingspan_ratio), 0.5, 0.9)
    keel_half_u = 0.5 - _clamp(0.30 + 0.18 * span_ratio, 0.30, 0.48)
    wing_u = _clamp(keel_offset_u - keel_half_u, 0.28, keel_offset_u - 0.02)
    dihedral_nom = _clamp(float(wing_cfg.dihedral_deg), -5.0, 15.0)
    dihedral_loss_deg = 0.0 if has_lock_fold else 0.5 * spring_back_deg
    dihedral = _clamp(dihedral_nom - dihedral_loss_deg, -15.0, 15.0)
    elevon_left = _clamp(float(wing_cfg.elevon_left_deg), -15.0, 15.0)
    elevon_right = _clamp(float(wing_cfg.elevon_right_deg), -15.0, 15.0)
    winglet_u = _clamp(0.115 * (1.0 - span_ratio * 0.15), 0.085, 0.125)
    winglet_angle = _clamp(float(wing_cfg.winglet_angle_deg), 10.0, 85.0)
    has_winglet = bool(wing_cfg.has_winglet)

    body_angle = 180.0 - keel_beta
    body_half = body_angle * 0.5
    wing_angle = body_half - dihedral

    # Uncut A4 sheet constraint: bisector must hit top edge v=1.0 (requires v >= 1 - 105/297 = 0.6465)
    eff_nose_v = _clamp(0.71 - 0.08 * nose_len - 0.04 * (taper - 0.65), 0.6465, 0.72)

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
    )


