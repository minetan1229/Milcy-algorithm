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
    if not (
        math.isfinite(e_md_pa)
        and math.isfinite(anisotropy_ratio)
        and math.isfinite(grain_angle_deg)
        and math.isfinite(nu_md_cd)
        and e_md_pa > 0.0
    ):
        return float("nan")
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
    raw_L = float(semispan_m)
    raw_ei = float(ei_nm2)
    w = float(uniform_line_load_npm)
    if not (math.isfinite(raw_L) and math.isfinite(raw_ei)) or math.isnan(w):
        safe_L = max(raw_L, 1.0e-6) if math.isfinite(raw_L) else 1.0e-6
        return safe_L, 0.0, 0.0
    L = max(raw_L, 1.0e-6)
    ei = max(raw_ei, 1.0e-15)
    n = max(8, int(n_steps))
    if abs(w) < 1.0e-15:
        return L, 0.0, 0.0

    ds = L / n
    sign_w = 1.0 if w >= 0.0 else -1.0
    w_abs = abs(w)

    if follower_load:
        if not math.isfinite(w_abs):
            return 0.0, sign_w * L, sign_w * math.pi
        # Cosserat/elastica exact 1-pass backward IVP for normal follower load:
        #   dN/ds = kappa * Q,  dQ/ds = -kappa * N - w_abs,  dkappa/ds = -Q / EI
        # with free-tip IC at s=L: N(L)=0, Q(L)=0, kappa(L)=0 (decoupled from theta!).
        # Zero-overhead fast path at n_steps; refine up to max_n_steps only on divergence.
        def _rhs_f(nv: float, qv: float, kv: float) -> Tuple[float, float, float]:
            return (kv * qv, -kv * nv - w_abs, -qv / ei)

        max_n_steps = max(n, 640)
        kap_limit = 1.0e4 / L
        n_cur = n
        while True:
            ds_cur = L / n_cur
            h = -ds_cur
            N_val = 0.0
            Q_val = 0.0
            kap_val = 0.0
            kappas = np.zeros(n_cur + 1, dtype=np.float64)
            kappas[n_cur] = 0.0
            diverged = False
            for i in range(n_cur - 1, -1, -1):
                k1 = _rhs_f(N_val, Q_val, kap_val)
                k2 = _rhs_f(N_val + 0.5 * h * k1[0], Q_val + 0.5 * h * k1[1], kap_val + 0.5 * h * k1[2])
                k3 = _rhs_f(N_val + 0.5 * h * k2[0], Q_val + 0.5 * h * k2[1], kap_val + 0.5 * h * k2[2])
                k4 = _rhs_f(N_val + h * k3[0], Q_val + h * k3[1], kap_val + h * k3[2])
                N_val += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                Q_val += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                kap_val += (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
                if not math.isfinite(kap_val) or abs(kap_val) > kap_limit:
                    diverged = True
                    break
                kappas[i] = kap_val
            if not diverged:
                theta = np.zeros(n_cur + 1, dtype=np.float64)
                theta[1:] = sign_w * np.cumsum(0.5 * (kappas[:-1] + kappas[1:]) * ds_cur)
                th_mid = 0.5 * (theta[:-1] + theta[1:])
                z_tip = float(np.sum(np.cos(th_mid) * ds_cur))
                y_tip = float(np.sum(np.sin(th_mid) * ds_cur))
                th_end = float(theta[-1])
                if math.isfinite(z_tip) and math.isfinite(y_tip) and math.isfinite(th_end):
                    return z_tip, y_tip, th_end
            if n_cur >= max_n_steps:
                return 0.0, sign_w * L, sign_w * math.pi
            n_cur = min(max_n_steps, n_cur * 2)

    # Dead vertical load: exact 1D shooting from free tip s=L (kappa=0, theta=theta_tip) to s=0 (theta(0)=0)
    if not math.isfinite(w_abs):
        return 0.0, sign_w * L, sign_w * 0.5 * math.pi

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

    lo_th, hi_th = 0.0, 0.5 * math.pi - 1.0e-9
    f_lo, _ = _shoot_dead(lo_th)
    f_hi, _ = _shoot_dead(hi_th)
    thetas_sol = np.zeros(n + 1, dtype=np.float64)
    if f_lo * f_hi <= 0.0:
        for _ in range(52):
            mid_th = 0.5 * (lo_th + hi_th)
            f_mid, thetas_sol = _shoot_dead(mid_th)
            if abs(f_mid) < 1.0e-10 or (hi_th - lo_th) < 1.0e-10:
                break
            if f_lo * f_mid <= 0.0:
                hi_th = mid_th
            else:
                lo_th = mid_th
                f_lo = f_mid
    else:
        _, thetas_sol = _shoot_dead(hi_th)
    theta = sign_w * thetas_sol
    th_mid = 0.5 * (theta[:-1] + theta[1:])
    z_tip = float(np.sum(np.cos(th_mid) * ds))
    y_tip = float(np.sum(np.sin(th_mid) * ds))
    th_end = float(theta[-1])
    root_res = float(abs(thetas_sol[0]))
    if not (math.isfinite(z_tip) and math.isfinite(y_tip) and math.isfinite(th_end) and math.isfinite(root_res)) or z_tip < 0.0 or root_res > 0.05:
        return 0.0, sign_w * L, sign_w * 0.5 * math.pi
    return z_tip, y_tip, th_end
