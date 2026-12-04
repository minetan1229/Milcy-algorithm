"""Quasi-static aeroelasticity & orthotropic paper stiffness models.

Provides Classical Lamination Theory (4th-order compliance tensor) spanwise
modulus estimation and nonlinear inextensible elastica cantilever tip deflection.
Used by milcy/aero/benchmark.py during Stage 2 evaluation.
"""

from __future__ import annotations

import math
from typing import Tuple
import numpy as np


# ---------------------------------------------------------------------------
# 4. Orthotropic stiffness via Classical Lamination Theory (4th-order)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 5. Inextensible elastica cantilever tip deflection
# ---------------------------------------------------------------------------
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
    sign_w = 1.0 if w >= 0.0 else -1.0
    w_abs = abs(w)

    if follower_load:
        # Cosserat/elastica exact 1-pass backward IVP for normal follower load:
        #   dN/ds = kappa * Q,  dQ/ds = -kappa * N - w_abs,  dkappa/ds = -Q / EI
        # with free-tip IC at s=L: N(L)=0, Q(L)=0, kappa(L)=0 (decoupled from theta!).
        h = -ds
        N_val = 0.0
        Q_val = 0.0
        kap_val = 0.0
        kappas = np.zeros(n + 1, dtype=np.float64)
        kappas[n] = 0.0

        def _rhs_f(nv: float, qv: float, kv: float) -> Tuple[float, float, float]:
            return (kv * qv, -kv * nv - w_abs, -qv / ei)

        for i in range(n - 1, -1, -1):
            k1 = _rhs_f(N_val, Q_val, kap_val)
            k2 = _rhs_f(N_val + 0.5 * h * k1[0], Q_val + 0.5 * h * k1[1], kap_val + 0.5 * h * k1[2])
            k3 = _rhs_f(N_val + 0.5 * h * k2[0], Q_val + 0.5 * h * k2[1], kap_val + 0.5 * h * k2[2])
            k4 = _rhs_f(N_val + h * k3[0], Q_val + h * k3[1], kap_val + h * k3[2])
            N_val += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            Q_val += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            kap_val += (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            kappas[i] = kap_val

        theta = np.zeros(n + 1, dtype=np.float64)
        theta[1:] = sign_w * np.cumsum(0.5 * (kappas[:-1] + kappas[1:]) * ds)
        th_mid = 0.5 * (theta[:-1] + theta[1:])
        z_tip = float(np.sum(np.cos(th_mid) * ds))
        y_tip = float(np.sum(np.sin(th_mid) * ds))
        return z_tip, y_tip, float(theta[-1])

    # Dead vertical load: exact 1D shooting from free tip s=L (kappa=0, theta=theta_tip) to s=0 (theta(0)=0)
    def _shoot_dead(th_tip: float) -> Tuple[float, np.ndarray]:
        h = -ds
        th = th_tip
        kap = 0.0
        thetas = np.empty(n + 1, dtype=np.float64)
        thetas[n] = th
        for i in range(n - 1, -1, -1):
            s_cur = (i + 1) * ds
            s_mid = (i + 0.5) * ds
            s_nxt = i * ds
            k1_t = kap
            k1_k = -w_abs * (L - s_cur) * math.cos(th) / ei
            k2_t = kap + 0.5 * h * k1_k
            k2_k = -w_abs * (L - s_mid) * math.cos(th + 0.5 * h * k1_t) / ei
            k3_t = kap + 0.5 * h * k2_k
            k3_k = -w_abs * (L - s_mid) * math.cos(th + 0.5 * h * k2_t) / ei
            k4_t = kap + h * k3_k
            k4_k = -w_abs * (L - s_nxt) * math.cos(th + h * k3_t) / ei
            th += (h / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
            kap += (h / 6.0) * (k1_k + 2.0 * k2_k + 2.0 * k3_k + k4_k)
            thetas[i] = th
        return th, thetas

    def _eval_fundamental(th_tip: float) -> Tuple[float, np.ndarray]:
        th0, thetas = _shoot_dead(th_tip)
        min_th = float(np.min(thetas))
        # Reject higher-order self-looping modes where theta(s) dips negative along the span
        if min_th < -1.0e-9:
            return -1.0 - abs(min_th), thetas
        return th0, thetas

    # Scan from tip angle near pi/2 downward on a log-spaced grid in (pi/2 - th_tip)
    # to bracket the monotonic fundamental branch even at extreme loads (lambda >= 160).
    half_pi = 0.5 * math.pi
    deltas = np.concatenate((np.geomspace(1.0e-12, 0.25, 48), np.linspace(0.26, half_pi, 32)))
    grid_th = [max(0.0, half_pi - float(d)) for d in deltas]
    grid_th.append(0.0)
    # Evaluate from th_tip near pi/2 (f > 0) downward until first non-positive residual
    hi_th = grid_th[0]
    f_hi, thetas_sol = _eval_fundamental(hi_th)
    lo_th = hi_th
    bracketed = False
    for cand_th in grid_th[1:]:
        f_cand, th_cand = _eval_fundamental(cand_th)
        if f_hi >= 0.0 and f_cand <= 0.0:
            lo_th = cand_th
            bracketed = True
            break
        hi_th, f_hi, thetas_sol = cand_th, f_cand, th_cand

    if bracketed:
        for _ in range(60):
            mid_th = 0.5 * (lo_th + hi_th)
            f_mid, thetas_sol = _eval_fundamental(mid_th)
            if abs(f_mid) < 1.0e-10 or (hi_th - lo_th) < 1.0e-12:
                break
            if f_mid > 0.0:
                hi_th = mid_th
            else:
                lo_th = mid_th
    theta = sign_w * thetas_sol
    th_mid = 0.5 * (theta[:-1] + theta[1:])
    z_tip = float(np.sum(np.cos(th_mid) * ds))
    y_tip = float(np.sum(np.sin(th_mid) * ds))
    return z_tip, y_tip, float(theta[-1])
