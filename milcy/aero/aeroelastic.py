"""Quasi-static aeroelasticity & orthotropic paper stiffness models.

Provides Classical Lamination Theory (4th-order compliance tensor) spanwise
modulus estimation and nonlinear inextensible elastica cantilever tip deflection.
Used by milcy/aero/benchmark.py during Stage 2 evaluation.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple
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
    ei_profile_nm2: Optional[Sequence[float]] = None,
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
    semispan_f = float(semispan_m)
    ei_f = float(ei_nm2)
    w_f = float(uniform_line_load_npm)
    if not (math.isfinite(semispan_f) and math.isfinite(ei_f) and math.isfinite(w_f)):
        safe_l = semispan_f if (math.isfinite(semispan_f) and semispan_f > 0.0) else 1.0e-6
        sign_b = -1.0 if (math.isfinite(w_f) and w_f < 0.0) else 1.0
        return 0.0, sign_b * safe_l, sign_b * math.pi

    L = max(semispan_f, 1.0e-6)
    ei = max(ei_f, 1.0e-15)
    w = w_f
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

        ei_arr: Optional[np.ndarray] = None
        if ei_profile_nm2 is not None and len(ei_profile_nm2) > 0:
            raw_prof = np.asarray(ei_profile_nm2, dtype=np.float64)
            if not np.all(np.isfinite(raw_prof)):
                return 0.0, sign_w * L, sign_w * math.pi
            src_x = np.linspace(0.0, 1.0, len(raw_prof))
            dst_x = np.linspace(0.0, 1.0, n + 1)
            ei_arr = np.maximum(np.interp(dst_x, src_x, raw_prof), 1.0e-15)

        def _ei_at(idx_f: float) -> float:
            if ei_arr is None:
                return ei
            idx_c = max(0.0, min(float(n), idx_f))
            i0 = int(math.floor(idx_c))
            i1 = min(n, i0 + 1)
            frac = idx_c - i0
            return float(ei_arr[i0] * (1.0 - frac) + ei_arr[i1] * frac)

        def _rhs_f(nv: float, qv: float, kv: float, ei_loc: float) -> Tuple[float, float, float]:
            return (kv * qv, -kv * nv - w_abs, -qv / ei_loc)

        for i in range(n - 1, -1, -1):
            ei_cur = _ei_at(float(i + 1))
            ei_mid = _ei_at(float(i) + 0.5)
            ei_nxt = _ei_at(float(i))
            k1 = _rhs_f(N_val, Q_val, kap_val, ei_cur)
            k2 = _rhs_f(N_val + 0.5 * h * k1[0], Q_val + 0.5 * h * k1[1], kap_val + 0.5 * h * k1[2], ei_mid)
            k3 = _rhs_f(N_val + 0.5 * h * k2[0], Q_val + 0.5 * h * k2[1], kap_val + 0.5 * h * k2[2], ei_mid)
            k4 = _rhs_f(N_val + h * k3[0], Q_val + h * k3[1], kap_val + h * k3[2], ei_nxt)
            N_val += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            Q_val += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            kap_val += (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            if (
                not (math.isfinite(N_val) and math.isfinite(Q_val) and math.isfinite(kap_val))
                or abs(N_val) > 1.0e12
                or abs(Q_val) > 1.0e12
                or abs(kap_val) > 1.0e12
            ):
                return 0.0, sign_w * L, sign_w * math.pi
            kappas[i] = kap_val

        theta = np.zeros(n + 1, dtype=np.float64)
        theta[1:] = sign_w * np.cumsum(0.5 * (kappas[:-1] + kappas[1:]) * ds)
        th_mid = 0.5 * (theta[:-1] + theta[1:])
        z_tip = float(np.sum(np.cos(th_mid) * ds))
        y_tip = float(np.sum(np.sin(th_mid) * ds))
        theta_tip = float(theta[-1])
        if not (math.isfinite(z_tip) and math.isfinite(y_tip) and math.isfinite(theta_tip)):
            return 0.0, sign_w * L, sign_w * math.pi
        return z_tip, y_tip, theta_tip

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
            if not (math.isfinite(th) and math.isfinite(kap)) or abs(kap) > 1.0e12:
                thetas[: i + 1] = float("nan")
                return float("nan"), thetas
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
    theta_tip = float(theta[-1])
    if not (math.isfinite(z_tip) and math.isfinite(y_tip) and math.isfinite(theta_tip)):
        return 0.0, sign_w * L, sign_w * math.pi
    return z_tip, y_tip, theta_tip


# ---------------------------------------------------------------------------
# 6. Torsional divergence & launch-thrust keel plate buckling
# ---------------------------------------------------------------------------
def torsional_divergence_speed_mps(
    semispan_m: float,
    mean_chord_m: float,
    thickness_m: float,
    cl_alpha_per_rad: float = 3.0,
    e_md_pa: float = 4.5e9,
    anisotropy_ratio: float = 1.8,
    nu_md_cd: float = 0.25,
    leading_edge_layers: float = 1.0,
    leading_edge_chord_frac: float = 0.25,
    rho_kg_m3: float = 1.225,
    sweep_deg: float = 0.0,
) -> Tuple[float, float]:
    """Estimate cantilever wing torsional divergence speed V_div [m/s] and GJ_eff [N*m^2].

    Models:
      1. Folded leading-edge multi-ply semi-closed torsion-box rigidity over
         ``leading_edge_chord_frac`` (reduces smoothly to single-ply Saint-Venant
         when ``leading_edge_layers == 1.0``).
      2. Forward elastic-axis shift toward the multi-ply leading edge.
      3. Swept-wing bending-torsion washout stabilization (Diederich-Budiansky)
         for aft-swept delta wings (``sweep_deg > 0``) and wash-in destabilization
         for forward-swept wings (``sweep_deg < 0``).
    """
    L = max(float(semispan_m), 1.0e-3)
    c = max(float(mean_chord_m), 1.0e-3)
    t = max(float(thickness_m), 1.0e-6)
    cl_a = max(abs(float(cl_alpha_per_rad)), 0.5)
    e_cd = float(e_md_pa) / max(float(anisotropy_ratio), 1.0)
    nu_cd_md = float(nu_md_cd) * (e_cd / max(float(e_md_pa), 1.0))
    g_12 = math.sqrt(float(e_md_pa) * e_cd) / (2.0 * (1.0 + math.sqrt(max(float(nu_md_cd) * nu_cd_md, 0.0))))

    n_le = max(1.0, float(leading_edge_layers))
    f_le = max(0.0, min(1.0, float(leading_edge_chord_frac)))
    # Folded LE crease couples stacked plies into a semi-closed torsion box;
    # reduces identically to n_box = 1.0 for single-ply (n_le == 1.0).
    n_box = n_le * (1.0 + 0.85 * (max(0.0, n_le - 1.0) ** 1.35))
    n_torsion_eff = n_box * f_le + (1.0 - f_le)
    gj_eff = (1.0 / 3.0) * g_12 * c * (t ** 3) * n_torsion_eff

    # Elastic axis shifts forward toward multi-ply leading edge as n_le increases,
    # shrinking the AC-to-EA offset e from 0.25c (uniform single ply) toward 0.10c.
    e_frac = max(0.10, 0.25 - 0.035 * min(n_le - 1.0, 4.3))
    e_m = e_frac * c

    sweep_val = float(sweep_deg) if math.isfinite(float(sweep_deg)) else 0.0
    sweep_clamped = max(-30.0, min(70.0, sweep_val))
    lam = math.radians(sweep_clamped)
    tan_lam = math.tan(lam)
    if sweep_clamped >= 0.0:
        # Aft-swept delta washout stabilization (bending reduces streamwise AoA).
        k_washout = 2.5
        sweep_fac = (1.0 + k_washout * (tan_lam ** 2)) / max(math.cos(lam), 0.25)
    else:
        # Forward-swept wash-in destabilization.
        sweep_fac = 1.0 / (1.0 + 2.0 * abs(tan_lam))

    q_d = (math.pi ** 2) * gj_eff * sweep_fac / max(4.0 * e_m * c * (L ** 2) * cl_a, 1.0e-18)
    v_div = math.sqrt(max(2.0 * q_d / max(float(rho_kg_m3), 0.1), 0.0))
    return float(v_div), float(gj_eff)


def launch_keel_buckling_safety_factor(
    mass_kg: float,
    keel_height_m: float,
    thickness_m: float,
    keel_layers: int = 2,
    launch_speed_mps: float = 10.0,
    arm_stroke_m: float = 0.50,
    e_longitudinal_pa: float = 4.5e9,
    nu: float = 0.25,
) -> Tuple[float, float, float]:
    """Evaluate rear keel plate compressive buckling safety factor under hand-launch thrust.

    Uses Roark/Timoshenko plate buckling for a long strip with one free edge (k_c = 0.425):
        P_cr = n_k * (k_c * pi^2 * E_x * t^3) / (12 * (1 - nu^2) * h_k)
        F_launch = m * v_launch^2 / (2 * d_arm)
    Returns ``(safety_factor, p_cr_n, f_launch_n)``.
    """
    m = max(float(mass_kg), 1.0e-6)
    h_k = max(float(keel_height_m), 2.0e-3)
    t = max(float(thickness_m), 1.0e-6)
    n_k = max(1, int(keel_layers))
    a_launch = (float(launch_speed_mps) ** 2) / max(2.0 * float(arm_stroke_m), 0.1)
    f_launch = m * a_launch
    k_c = 0.425
    p_cr = float(n_k) * (k_c * (math.pi ** 2) * float(e_longitudinal_pa) * (t ** 3)) / (
        12.0 * (1.0 - float(nu) ** 2) * h_k
    )
    sf = p_cr / max(f_launch, 1.0e-9)
    return float(sf), float(p_cr), float(f_launch)
