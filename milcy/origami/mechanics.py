"""Paper structural mechanics, sheet/stack thickness, and aeroelastic elastica models.

Single source of truth for paper physical thickness, Gallivan folding length limit,
folded nose/keel stack thickness, orthotropic laminate modulus, nonlinear cantilever
elastica deflection, and origami-to-FRD inertia frame conversion.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np

PAPER_BULK_DENSITY_KGM3: float = 800.0


def paper_thickness_m(paper_gsm: float) -> float:
    """Compute physical sheet thickness t = (gsm * 1e-3) / rho in metres."""
    safe_gsm = max(float(paper_gsm), 20.0)
    return (safe_gsm * 1.0e-3) / PAPER_BULK_DENSITY_KGM3


def gallivan_min_fold_length_m(thickness_m: float, fold_count: int) -> float:
    """Gallivan's single-direction paper-folding length lower bound."""
    n = max(0, int(fold_count))
    if n == 0:
        return 0.0
    two_n = float(1 << min(n, 20))
    return (math.pi * max(thickness_m, 1.0e-6) / 6.0) * (two_n + 4.0) * (two_n - 1.0)


def folded_nose_thickness_m(
    paper_gsm: float,
    fold_count: int,
    min_thickness_m: float = 0.0008,
    max_thickness_m: float = 0.0080,
    springback_factor: float = 1.8,
) -> float:
    """Estimate physical folded nose/keel stack thickness [m] including paper springback."""
    n_folds = max(1, min(6, int(fold_count)))
    t_sheet = paper_thickness_m(float(paper_gsm))
    t_stack = float(springback_factor) * t_sheet * float(1 << n_folds)
    return max(float(min_thickness_m), min(float(max_thickness_m), t_stack))


def origami_to_frd_inertia(tensor_orig: Sequence[Sequence[float]]) -> Dict[str, float]:
    """Transform inertia tensor from origami frame to FRD frame.

    Origami frame: x=forward (nose), y=up, z=span (right wing)
    FRD frame:     x=forward, y=right, z=down

    Rotation: R = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    I_frd = R @ I_orig @ R.T
    """
    I = np.asarray(tensor_orig, dtype=np.float64)
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    I_frd = R @ I @ R.T
    return {
        "roll_inertia_kgm2": max(float(I_frd[0, 0]), 1.0e-12),   # I_xx (unchanged)
        "pitch_inertia_kgm2": max(float(I_frd[1, 1]), 1.0e-12),  # I_yy = old I_zz
        "yaw_inertia_kgm2": max(float(I_frd[2, 2]), 1.0e-12),    # I_zz = old I_yy
        "inertia_xy_kgm2": float(I_frd[0, 1]),
        "inertia_xz_kgm2": float(I_frd[0, 2]),
        "inertia_yz_kgm2": float(I_frd[1, 2]),
    }


def orthotropic_spanwise_modulus(
    e_md_pa: float,
    anisotropy_ratio: float,
    grain_angle_deg: float,
    nu_md_cd: float = 0.25,
) -> float:
    """Compute effective Young's modulus in the wing spanwise direction.

    Uses the full 4th-order compliance tensor transformation for orthotropic
    materials (Classical Lamination Theory):
        1/E(φ) = cos⁴φ/E_MD + (1/G_12 - 2ν_12/E_MD) sin²φ cos²φ + sin⁴φ/E_CD

    Args:
        e_md_pa: Young's modulus in machine direction (MD) [Pa]
        anisotropy_ratio: E_MD / E_CD (typically 1.5–2.2)
        grain_angle_deg: Angle of MD relative to aircraft x-axis (forward).
                         0° = MD along fuselage, 90° = MD along span.
        nu_md_cd: Poisson's ratio ν_MD,CD (typical ~0.25)

    Returns:
        Effective Young's modulus in the spanwise (bending) direction [Pa].

    Note: Wing bending stress acts along the span (z-axis in origami frame).
          The angle φ in the formula is the angle between the span direction
          and the material MD direction. If grain_angle_deg=0 (MD along x),
          then φ = 90° for spanwise bending.
    """
    e_cd = e_md_pa / max(anisotropy_ratio, 1.0)
    # Poisson's ratio in the transverse direction
    nu_cd_md = nu_md_cd * (e_cd / e_md_pa)
    # In-plane shear modulus approximation (Campbell)
    g_12 = math.sqrt(e_md_pa * e_cd) / (2.0 * (1.0 + math.sqrt(max(nu_md_cd * nu_cd_md, 0.0))))

    # Spanwise direction is +90° from fuselage forward (x-axis)
    phi = math.radians(grain_angle_deg + 90.0)
    c, s = math.cos(phi), math.sin(phi)
    inv_e = (c**4) / e_md_pa + (1.0 / g_12 - 2.0 * nu_md_cd / e_md_pa) * (s**2) * (c**2) + (s**4) / e_cd
    return 1.0 / max(inv_e, 1.0e-30)


def elastica_cantilever_tip(
    semispan_m: float,
    uniform_line_load_npm: float,
    ei_nm2: float,
    n_steps: int = 80,
    follower_load: bool = False,
) -> Tuple[float, float, float]:
    """Compute tip deflection of an inextensible elastica cantilever.

    Boundary conditions:
    - Root (s=0): θ=0 (clamped)
    - Tip (s=L): M(L)=0, N_x(L)=0 (free end, no axial force)

    The elastica equations ensure inextensibility: sqrt(z_tip² + y_tip²) ≤ L

    Args:
        semispan_m: Half-span length L [m]
        uniform_line_load_npm: Distributed load w [N/m] (lift per unit span)
        ei_nm2: Bending stiffness EI [N·m²]
        n_steps: Integration steps (default 80)

    Returns:
        (z_tip, y_tip, theta_tip_rad) where z is along the original span axis
        and y is the out-of-plane deflection. z_tip < L due to foreshortening.
    """
    L = max(float(semispan_m), 1.0e-6)
    ei = max(float(ei_nm2), 1.0e-15)
    w = float(uniform_line_load_npm)
    n = max(8, int(n_steps))
    if abs(w) < 1.0e-15:
        return L, 0.0, 0.0

    ds = L / n
    # Solve the true nonlinear inextensible elastica BVP:
    #   d(theta)/ds = M(s) / EI,  dM/ds = -w * (L - s) * cos(theta(s))
    #   (equivalently M(s) = integral_s^L w * (z(xi) - z(s)) dxi)
    #   theta(0) = 0, M(L) = 0, dz/ds = cos(theta), dy/ds = sin(theta)
    # via under-relaxed fixed-point iteration on theta(s).
    theta = np.zeros(n + 1, dtype=np.float64)
    z = np.linspace(0.0, L, n + 1, dtype=np.float64)
    y = np.zeros(n + 1, dtype=np.float64)
    max_theta = math.pi * 0.499

    for _ in range(60):
        z_mid = 0.5 * (z[:-1] + z[1:])
        if follower_load:
            # Normal follower aerodynamic lift f_n(xi) = w * (-sin(theta(xi)), cos(theta(xi)))
            # Exact moment M(s_i) = sum_{j>=i} [(z_j - z_i) * w*cos(th_j) + (y_j - y_i) * w*sin(th_j)] * ds
            y_mid = 0.5 * (y[:-1] + y[1:])
            th_m = 0.5 * (theta[:-1] + theta[1:])
            fy = w * ds * np.cos(th_m)
            fz = -w * ds * np.sin(th_m)
            fy_tail = np.cumsum(fy[::-1])[::-1]
            fz_tail = np.cumsum(fz[::-1])[::-1]
            z_fy_tail = np.cumsum((z_mid * fy)[::-1])[::-1]
            y_fz_tail = np.cumsum((y_mid * fz)[::-1])[::-1]
            moment = (z_fy_tail - z[:-1] * fy_tail) - (y_fz_tail - y[:-1] * fz_tail)
        else:
            # Dead vertical load: M(s_i) = sum_{j>=i} w * (z_mid_j - z_i) * ds
            load_tail = w * ds * np.arange(n, 0, -1, dtype=np.float64)
            z_load_tail = np.cumsum((w * ds * z_mid)[::-1])[::-1]
            moment = z_load_tail - z[:-1] * load_tail
        moment_end = np.append(moment, 0.0)
        kappa_mid = 0.5 * (moment_end[:-1] + moment_end[1:]) / ei

        theta_new = np.zeros(n + 1, dtype=np.float64)
        theta_new[1:] = np.clip(np.cumsum(kappa_mid * ds), -max_theta, max_theta)

        diff = float(np.max(np.abs(theta_new - theta)))
        # Adaptive under-relaxation for large-deflection stability
        omega = 0.45 if diff > 0.1 else 0.65
        theta = (1.0 - omega) * theta + omega * theta_new

        theta_mid = 0.5 * (theta[:-1] + theta[1:])
        z[0] = 0.0
        y[0] = 0.0
        z[1:] = np.cumsum(np.cos(theta_mid) * ds)
        y[1:] = np.cumsum(np.sin(theta_mid) * ds)
        if diff < 1.0e-7:
            break

    return float(z[-1]), float(y[-1]), float(theta[-1])
