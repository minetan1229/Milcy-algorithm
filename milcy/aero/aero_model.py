"""Single-source-of-truth calibrated aerodynamic forward model.

Shared across 3D VLM polar assembly (`milcy/aero/vlm.py`), vectorized 6DoF
integration (`milcy/aero/flight_6dof.py`), and CFD parameter calibration
(`milcy/cfd/calibration.py`) so forward equations cannot drift apart.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np


def low_ar_cl_scale(ar: float, low_ar_cl_alpha_blend: float) -> float:
    """Low-AR viscous lift-slope scaling factor matching Helmbold/CFD trend."""
    ar_safe = max(float(ar), 0.2)
    ratio = 1.0 / (1.0 + 0.34 / (1.0 + (ar_safe / 0.85) ** 2))
    blend = float(low_ar_cl_alpha_blend)
    return (1.0 - blend) + blend * ratio


def polhamus_kv_effective(ar: float, polhamus_kv: float) -> float:
    """Effective Polhamus leading-edge suction-analogy coefficient K_v(AR)."""
    ar_f = float(ar)
    if math.isnan(ar_f):
        return float("nan")
    ar_safe = max(ar_f, 0.2)
    return float(polhamus_kv) * max(0.0, 1.0 - ar_safe / 3.0)


def induced_k_effective(ar: float, oswald_efficiency_cap: float, e_vlm: float) -> float:
    """Effective induced drag factor k = 1 / (pi * e_cap * min(e_vlm, 1.15) * AR)."""
    ar_f = float(ar)
    cap_f = float(oswald_efficiency_cap)
    ev_f = float(e_vlm)
    if math.isnan(ar_f) or math.isnan(cap_f) or math.isnan(ev_f):
        return float("nan")
    ar_safe = max(ar_f, 0.2)
    e_cap = max(0.45, min(0.95, cap_f))
    e_inviscid = max(0.35, min(1.15, ev_f))
    return 1.0 / (math.pi * e_cap * e_inviscid * ar_safe)


def evaluate_attached_aero(
    alpha: Any,
    cl_lin: Any,
    cm_lin: Any,
    cd0: Any,
    induced_k: Any,
    polhamus_kv: Any,
    x_ac_rel: Any,
    polhamus_cm_coeff: Any = 0.08,
    cl_max: Optional[Any] = None,
    xp: Any = np, sin_alpha: Optional[Any] = None, cos_alpha: Optional[Any] = None,
) -> Tuple[Any, Any, Any, Any]:
    """Evaluate attached-flow (CL, CL_vortex, CD, Cm) with exact VLM/6DoF/CFD parity.

    Args:
        alpha: Angle of attack [rad] (scalar or array).
        cl_lin: Linear calibrated lift coefficient (cl0 + cl_alpha * alpha).
        cm_lin: Linear calibrated pitching moment coefficient (cm0 + cm_alpha * alpha).
        cd0: Zero-lift drag coefficient (already Re/form/thickness scaled).
        induced_k: Effective induced drag factor k_eff.
        polhamus_kv: Effective Polhamus K_v(AR).
        x_ac_rel: Aerodynamic center position relative to CG normalized by chord,
            i.e., (x_ac - x_cg) / c == cm_alpha / cl_alpha (already includes x_ac_shift_c).
        polhamus_cm_coeff: Forward shift of leading-edge vortex center of pressure
            relative to linear AC in chord fractions (default +0.08).
        cl_max: Optional symmetric magnitude clip for attached CL.
        xp: Array module (numpy or cupy).

    Returns:
        Tuple of (cl_att, cl_vortex, cd_att, cm_att).
    """
    sa, ca = (xp.sin(alpha) if sin_alpha is None else sin_alpha), (xp.cos(alpha) if cos_alpha is None else cos_alpha)
    sign_a = xp.where(alpha >= 0.0, 1.0, -1.0)
    cl_vortex_raw = polhamus_kv * (sa * sa) * xp.abs(ca) * sign_a

    if cl_max is not None:
        cl_cap = xp.where(xp.isnan(cl_max), cl_max, xp.maximum(cl_max, 0.0))
        cl_lin_eff = xp.clip(cl_lin, -cl_cap, cl_cap)
        cl_att = xp.clip(cl_lin_eff + cl_vortex_raw, -cl_cap, cl_cap)
        cl_vortex = cl_att - cl_lin_eff
    else:
        cl_lin_eff = cl_lin
        cl_att = cl_lin_eff + cl_vortex_raw
        cl_vortex = cl_vortex_raw

    cd_vortex = xp.abs(cl_vortex * xp.tan(xp.minimum(xp.maximum(alpha, -1.2), 1.2)))
    cd_att = cd0 + induced_k * (cl_lin_eff * cl_lin_eff) + cd_vortex
    cm_vortex = (x_ac_rel + polhamus_cm_coeff) * cl_vortex
    cm_att = cm_lin + cm_vortex
    return cl_att, cl_vortex, cd_att, cm_att
def evaluate_attached_aero_scalar(alpha: float, cl_lin: float, cm_lin: float, cd0: float, induced_k: float, polhamus_kv: float, x_ac_rel: float, polhamus_cm_coeff: float = 0.08, cl_max: Optional[float] = None, sa: Optional[float] = None, ca: Optional[float] = None) -> Tuple[float, float, float, float]:
    """NaN-preserving scalar SSOT mirror of evaluate_attached_aero for CPU 6DoF fastpath."""
    if not math.isfinite(alpha):
        nan = float("nan")
        return nan, nan, nan, nan
    s_a, c_a = (math.sin(alpha) if sa is None else sa), (math.cos(alpha) if ca is None else ca)
    cl_cap = (float("nan") if math.isnan(cl_max) else (0.0 if cl_max < 0.0 else cl_max)) if cl_max is not None else None
    cl_lin_eff, cl_v_raw = ((float("nan") if math.isnan(cl_cap) else (-cl_cap if cl_lin < -cl_cap else (cl_cap if cl_lin > cl_cap else cl_lin))) if cl_cap is not None else cl_lin), polhamus_kv * (s_a * s_a) * abs(c_a) * (1.0 if alpha >= 0.0 else -1.0)
    cl_sum = cl_lin_eff + cl_v_raw
    cl_att = ((float("nan") if math.isnan(cl_cap) else (-cl_cap if cl_sum < -cl_cap else (cl_cap if cl_sum > cl_cap else cl_sum))) if cl_cap is not None else cl_sum)
    cl_v = cl_att - cl_lin_eff
    return cl_att, cl_v, cd0 + induced_k * (cl_lin_eff * cl_lin_eff) + abs(cl_v * math.tan(-1.2 if alpha < -1.2 else (1.2 if alpha > 1.2 else alpha))), cm_lin + (x_ac_rel + polhamus_cm_coeff) * cl_v
