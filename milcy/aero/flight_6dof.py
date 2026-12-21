"""Minimal 6-DoF RK4 flight integrator driven by VLM polars (passive in translation and principal-axis damping over the physical A4 envelope; coupled lateral-directional terms at synthetic lower-clipped damping bounds are not globally sign-definite).

Features:
  - Singularity-free unit-quaternion attitude integration (zero gimbal lock at +-90 deg loops)
  - Full 3x3 symmetric inertia tensor Euler equations (including products of inertia Ixy, Ixz, Iyz)
  - Strictly orthogonal 3D wind-axis force triad (Lift, Drag, Side force orthogonal to relative wind)
  - Polhamus leading-edge vortex pitch-moment coupling & unsteady downwash-lag pitch damping
  - Airspeed-dependent Dryden turbulence shaping filter with spanwise roll-rate gust disturbance

Supports both single-trajectory ``simulate(...)`` and vectorized / GPU-accelerated
``simulate_batch(...)`` on NumPy (CPU) or CuPy (CUDA GPU) via ``milcy.aero.backend``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from milcy.aero.aero_model import evaluate_attached_aero
from milcy.aero.backend import ComputeBackend, resolve_backend
from milcy.aero.flight_6dof_c99 import run_c99_scalar_batch
from milcy.aero.vlm import VLMPolar


@dataclass(frozen=True)
class FlightState:
    """Compact 6-DoF rigid-body state (world frame: +X forward, +Y up, +Z right)."""

    pos: np.ndarray
    vel: np.ndarray
    euler: np.ndarray
    omega: np.ndarray


@dataclass(frozen=True)
class FlightSummary:
    """Deterministic trajectory summary from lightweight 6-DoF integration."""

    flight_time_s: float
    distance_m: float
    max_altitude_m: float
    max_ld_ratio: float
    steady_glide_fraction: float
    stability: float
    max_abs_roll_deg: float
    ground_skim_fraction: float
    landed: bool
    crashed: bool
    diverged: bool
    status: str


def _rotation_body_to_world(phi: float, theta: float, psi: float) -> np.ndarray:
    cphi, sphi = math.cos(phi), math.sin(phi)
    cth, sth = math.cos(theta), math.sin(theta)
    cpsi, spsi = math.cos(psi), math.sin(psi)

    r_yaw = np.array([[cpsi, 0.0, spsi], [0.0, 1.0, 0.0], [-spsi, 0.0, cpsi]], dtype=float)
    r_pitch = np.array([[cth, -sth, 0.0], [sth, cth, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    r_roll = np.array([[1.0, 0.0, 0.0], [0.0, cphi, -sphi], [0.0, sphi, cphi]], dtype=float)
    return r_yaw @ r_pitch @ r_roll


def _quat_mul_scalar(
    q1: Tuple[float, float, float, float],
    q2: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_from_euler(phi: float, theta: float, psi: float) -> Tuple[float, float, float, float]:
    """Unit quaternion (w, x, y, z) matching R = R_y(psi) @ R_z(theta) @ R_x(phi)."""
    qy = (math.cos(0.5 * psi), 0.0, math.sin(0.5 * psi), 0.0)
    qz = (math.cos(0.5 * theta), 0.0, 0.0, math.sin(0.5 * theta))
    qx = (math.cos(0.5 * phi), math.sin(0.5 * phi), 0.0, 0.0)
    q = _quat_mul_scalar(_quat_mul_scalar(qy, qz), qx)
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1.0e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def euler_rates_from_body_omega(
    phi: float, theta: float, p: float, q: float, r: float
) -> Tuple[float, float, float]:
    """Exact Euler angle rates (dphi, dtheta, dpsi) for R = R_y(psi) @ R_z(theta) @ R_x(phi)."""
    cphi, sphi = math.cos(phi), math.sin(phi)
    cth = math.cos(theta)
    cth_safe = math.copysign(max(abs(cth), 0.05), cth if cth != 0.0 else 1.0)
    tan_th = math.sin(theta) / cth_safe

    dtheta = sphi * q + cphi * r
    dpsi = (cphi * q - sphi * r) / cth_safe
    dphi = p - tan_th * (cphi * q - sphi * r)
    return dphi, dtheta, dpsi


def _safe_symmetric_inertia_inv(
    ixx: float, iyy: float, izz: float, ixy: float, ixz: float, iyz: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return strictly positive-definite 3x3 inertia matrix I and its inverse I^{-1}."""
    if not (math.isfinite(ixx) and math.isfinite(iyy) and math.isfinite(izz)) or ixx <= 0.0 or iyy <= 0.0 or izz <= 0.0:
        raise ValueError(f"Principal moments of inertia must be positive and finite, got {(ixx, iyy, izz)}")
    tol = 1.0e-12 * max(ixx, iyy, izz)
    if (ixx + iyy + tol < izz) or (iyy + izz + tol < ixx) or (izz + ixx + tol < iyy):
        raise ValueError(f"Inertia tensor {(ixx, iyy, izz)} violates rigid-body triangle inequality")
    mat = np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
        dtype=np.float64,
    )
    # Guarantee positive-definiteness if extreme/malformed off-diagonals are passed
    eigvals = np.linalg.eigvalsh(mat)
    if float(np.min(eigvals)) <= 1.0e-9:
        # Attenuate off-diagonals while preserving diagonal inertia
        scale = 0.5
        while scale > 1.0e-3:
            trial = np.array(
                [[ixx, ixy * scale, ixz * scale], [ixy * scale, iyy, iyz * scale], [ixz * scale, iyz * scale, izz]],
                dtype=np.float64,
            )
            if float(np.min(np.linalg.eigvalsh(trial))) > 1.0e-9:
                mat = trial
                break
            scale *= 0.5
        else:
            mat = np.diag([ixx, iyy, izz]).astype(np.float64)
    return mat, np.linalg.inv(mat)




def quaternion_from_euler(phi: float, theta: float, psi: float) -> Tuple[float, float, float, float]:
    """Convert Euler angles (phi, theta, psi) to unit quaternion (qw, qx, qy, qz) for R = R_y(psi) @ R_z(theta) @ R_x(phi)."""
    return _quat_from_euler(phi, theta, psi)


def rotation_matrix_from_quaternion(q: Tuple[float, float, float, float]) -> np.ndarray:
    """Convert unit quaternion (qw, qx, qy, qz) to 3x3 body-to-world rotation matrix R."""
    qw, qx, qy, qz = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1.0e-12:
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=float,
    )


def quaternion_rates_from_body_omega(
    quat: Sequence[float], p: float, q: float, r: float
) -> Tuple[float, float, float, float]:
    """Exact singularity-free quaternion derivative dq/dt = 0.5 * q (*) (0, p, q, r)."""
    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    dqw = 0.5 * (-qx * p - qy * q - qz * r)
    dqx = 0.5 * (qw * p + qy * r - qz * q)
    dqy = 0.5 * (qw * q - qx * r + qz * p)
    dqz = 0.5 * (qw * r + qx * q - qy * p)
    return dqw, dqx, dqy, dqz


def _resolve_cd0_components(p: VLMPolar) -> Tuple[bool, float, float, float]:
    c_lam, c_rf, c_co = getattr(p, "cd0_lam", None), getattr(p, "cd0_re_form", None), getattr(p, "cd0_const", None)
    if c_lam is None or c_rf is None or c_co is None:
        return False, 0.0, 0.0, 0.0
    lam_v, rf_v, co_v, cd0_v = float(c_lam), float(c_rf), float(c_co), float(p.cd0)
    c_sum = lam_v + rf_v + co_v
    if abs(c_sum - cd0_v) > 1.0e-6:
        return (True, lam_v * (cd0_v / c_sum), rf_v * (cd0_v / c_sum), co_v * (cd0_v / c_sum)) if c_sum > 1.0e-12 else (False, 0.0, 0.0, 0.0)
    return True, lam_v, rf_v, co_v


def _compute_n_sub_vectorized(xp: Any, lam_dt: Any) -> Any:
    """Compute RK4 sub-step counts matching CPU scalar path without NaN/inf int64 casts."""
    finite_mid = xp.where(xp.isfinite(lam_dt), xp.minimum(xp.maximum(lam_dt, 0.0), 192.0), 3.0)
    n_mid = xp.minimum(128, xp.maximum(2, xp.ceil(finite_mid / 1.5).astype(xp.int64)))
    return xp.where(
        lam_dt <= 1.5,
        1,
        xp.where(lam_dt >= 192.0, 128, xp.where(xp.isnan(lam_dt), 2, n_mid)),
    )


def _parse_dynamic_flex_param(flex_p: Any) -> Optional[Tuple[float, float, float, float]]:
    """Validate (v_ref, cd0_delta, cl_beta_delta, ind_k_delta) and return (1/v_ref^2, cd0_d, clb_d, indk_d) or None."""
    if not isinstance(flex_p, (tuple, list, np.ndarray)):
        return None
    try:
        if len(flex_p) != 4:
            return None
    except TypeError:
        return None
    if any(isinstance(fv, (bool, np.bool_)) for fv in flex_p):
        return None
    try:
        v_ref, cd0_d, clb_d, indk_d = (float(flex_p[0]), float(flex_p[1]), float(flex_p[2]), float(flex_p[3]))
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(v_ref) and math.isfinite(cd0_d) and math.isfinite(clb_d) and math.isfinite(indk_d)):
        return None
    if v_ref <= 0.0 or cd0_d < 0.0 or indk_d < 0.0:
        return None
    v_ref2 = v_ref * v_ref
    if not (v_ref2 > 0.0 and math.isfinite(1.0 / v_ref2)):
        return None
    return (1.0 / v_ref2, cd0_d, clb_d, indk_d)


def compute_low_ar_added_mass_inertia(rho: float, area_m2: float, chord_m: float, span_m: float) -> Tuple[float, float, float]:
    """3D low-AR flat-plate normal added mass m_yy and roll/pitch added inertias (Ixx_add, Izz_add)."""
    s, b = max(float(area_m2), 1.0e-9), max(float(span_m), 1.0e-6)
    c_mean = max(s / b, 1.0e-6)
    ar = max((b * b) / s, 1.0e-6)
    k3 = ar / math.sqrt(1.0 + ar * ar)
    k_roll = ar / math.sqrt((8.0 / 3.0) ** 2 + ar * ar)
    rho_f = float(rho)
    return (
        0.25 * math.pi * rho_f * s * c_mean * k3,
        (math.pi / 48.0) * rho_f * s * b * b * c_mean * k_roll,
        (math.pi / 64.0) * rho_f * s * (c_mean ** 3) * k3,
    )


class LightweightFlight6DoF:
    _SCALAR_FASTPATH_MAX_BATCH: int = 128
    _USE_C99_KERNEL: bool = True
    """Vectorized 6-DoF RK4 trajectory integrator (CPU NumPy / CUDA CuPy; translational/principal-axis passive over physical A4 regimes)."""

    def __init__(self, rho: float = 1.225, gravity: float = 9.80665, device: str = "auto", enable_added_mass: bool = False) -> None:
        if isinstance(rho, (bool, np.bool_)) or not (math.isfinite(float(rho)) and float(rho) > 0.0):
            raise ValueError(f"Invalid rho={rho!r}: must be finite non-bool and > 0")
        if isinstance(gravity, (bool, np.bool_)) or not (math.isfinite(float(gravity)) and float(gravity) > 0.0):
            raise ValueError(f"Invalid gravity={gravity!r}: must be finite non-bool and > 0")
        self.rho = float(rho)
        self.g = float(gravity)
        self.enable_added_mass = bool(enable_added_mass)
        self.backend: ComputeBackend = resolve_backend(device)

    def simulate_batch(
        self,
        polars: Sequence[VLMPolar],
        masses_kg: Sequence[float],
        launch_speeds_mps: Sequence[float],
        launch_pitches_deg: Optional[Sequence[float]] = None,
        launch_rolls_deg: Optional[Sequence[float]] = None,
        launch_yaws_deg: Optional[Sequence[float]] = None,
        launch_altitudes_m: Optional[Sequence[float]] = None,
        duration_s: float = 6.0,
        dt: float = 0.002,
        winds_mps: Optional[Sequence[Tuple[float, float, float]]] = None,
        gust_intensities: Optional[Sequence[float]] = None,
        seeds: Optional[Sequence[int]] = None,
        inertias_kg_m2: Optional[Sequence[Optional[Tuple[float, float, float]]]] = None,
        inertia_products_kg_m2: Optional[Sequence[Optional[Tuple[float, float, float]]]] = None,
        dynamic_flex_params: Optional[Sequence[Optional[Tuple[float, float, float, float]]]] = None,
    ) -> List[FlightSummary]:
        """Integrate B 6-DoF flights simultaneously as (B, 13) quaternion tensors on CPU or CUDA GPU."""
        B = len(polars)
        if B == 0:
            return []

        if isinstance(dt, (bool, np.bool_)) or not (math.isfinite(float(dt)) and float(dt) > 0.0):
            raise ValueError(f"Invalid dt={dt!r}: must be finite non-bool and > 0")
        if isinstance(duration_s, (bool, np.bool_)) or not (math.isfinite(float(duration_s)) and float(duration_s) > 0.0):
            raise ValueError(f"Invalid duration_s={duration_s!r}: must be finite non-bool and > 0")

        pitches_in = launch_pitches_deg if launch_pitches_deg is not None else [0.0] * B
        rolls_in = launch_rolls_deg if launch_rolls_deg is not None else [0.0] * B
        yaws_in = launch_yaws_deg if launch_yaws_deg is not None else [0.0] * B
        alts_in = launch_altitudes_m if launch_altitudes_m is not None else [1.5] * B
        winds_in = winds_mps if winds_mps is not None else [(0.0, 0.0, 0.0)] * B
        gusts_in = gust_intensities if gust_intensities is not None else [0.0] * B
        seeds_in = seeds if seeds is not None else [42 + i for i in range(B)]

        def _invalid_summary() -> FlightSummary:
            return FlightSummary(
                flight_time_s=0.0, distance_m=0.0, max_altitude_m=0.0,
                max_ld_ratio=0.0, steady_glide_fraction=0.0, stability=0.0,
                max_abs_roll_deg=0.0, ground_skim_fraction=0.0,
                landed=False, crashed=True, diverged=True, status="invalid_input",
            )

        def _is_bool_like(v) -> bool:
            return isinstance(v, (bool, np.bool_))

        valid_idx: List[int] = []
        for i in range(B):
            p_i = polars[i]
            raw_m, raw_v, raw_alt, raw_g = masses_kg[i], launch_speeds_mps[i], alts_in[i], gusts_in[i]
            w_i = winds_in[i]
            inert_i = inertias_kg_m2[i] if inertias_kg_m2 is not None else None
            prod_i = inertia_products_kg_m2[i] if inertia_products_kg_m2 is not None else None
            flex_i = dynamic_flex_params[i] if dynamic_flex_params is not None else None
            if (
                not bool(getattr(p_i, "valid", True))
                or any(_is_bool_like(x) for x in (raw_m, raw_v, raw_alt, raw_g, pitches_in[i], rolls_in[i], yaws_in[i]))
                or any(_is_bool_like(wc) for wc in w_i)
                or (inert_i is not None and any(_is_bool_like(iv) for iv in inert_i))
                or (prod_i is not None and any(_is_bool_like(pv) for pv in prod_i))
            ):
                continue
            m_i = float(raw_m)
            v_i = float(raw_v)
            alt_i = float(raw_alt)
            g_i = float(raw_g)
            ok_i = (
                math.isfinite(m_i) and m_i > 0.0
                and math.isfinite(v_i) and 0.0 <= v_i <= 1.0e4
                and math.isfinite(alt_i) and alt_i > 0.0
                and math.isfinite(float(pitches_in[i]))
                and math.isfinite(float(rolls_in[i]))
                and math.isfinite(float(yaws_in[i]))
                and math.isfinite(g_i) and g_i >= 0.0
                and all(math.isfinite(float(wc)) for wc in w_i)
                and math.isfinite(float(p_i.ref_area_m2)) and float(p_i.ref_area_m2) > 0.0
                and math.isfinite(float(p_i.ref_chord_m)) and float(p_i.ref_chord_m) > 0.0
                and math.isfinite(float(p_i.ref_span_m)) and float(p_i.ref_span_m) > 0.0
                and all(
                    math.isfinite(float(val))
                    for val in (
                        p_i.cl0, p_i.cl_alpha, p_i.cm0, p_i.cm_alpha, p_i.cd0,
                        p_i.induced_k, p_i.cl_max, p_i.stall_alpha_deg,
                        p_i.static_margin_norm, p_i.dihedral_deg,
                        p_i.cl_roll0, p_i.cn_yaw0, p_i.cn_beta, p_i.cy_beta,
                        getattr(p_i, "polhamus_kv", 0.0),
                        getattr(p_i, "polhamus_cm_coeff", 0.08),
                        getattr(p_i, "cm_q", -0.95),
                        getattr(p_i, "cm_alpha_dot", -0.20),
                        getattr(p_i, "cl_p", -0.50),
                        getattr(p_i, "cn_r", -0.22),
                        getattr(p_i, "ref_speed_mps", 8.0),
                        getattr(p_i, "cd0_re_exp", 0.35),
                    )
                )
                and bool(getattr(p_i, "valid", True)) and float(p_i.stall_alpha_deg) > 0.0 and float(p_i.cl_max) > 0.0
                and all(cv is None or (math.isfinite(float(cv)) and float(cv) >= 0.0) for cv in (getattr(p_i, "cd0_lam", None), getattr(p_i, "cd0_re_form", None), getattr(p_i, "cd0_const", None)))
                and float(p_i.cd0) >= 0.0
                and float(p_i.induced_k) >= 0.0
                and abs(float(p_i.static_margin_norm)) <= 5.0
                and (p_i.cl_beta is None or math.isfinite(float(p_i.cl_beta)))
                and (getattr(p_i, "cl_p", -0.50) is None or float(getattr(p_i, "cl_p", -0.50)) <= 0.0)
                and (getattr(p_i, "cm_q", -0.95) is None or float(getattr(p_i, "cm_q", -0.95)) <= 0.0)
                and (getattr(p_i, "cm_alpha_dot", -0.20) is None or float(getattr(p_i, "cm_alpha_dot", -0.20)) <= 0.0)
                and (getattr(p_i, "cn_r", -0.22) is None or float(getattr(p_i, "cn_r", -0.22)) <= 0.0)
                and float(p_i.cy_beta) <= 0.0
                and (getattr(p_i, "ref_speed_mps", 8.0) is None or float(getattr(p_i, "ref_speed_mps", 8.0)) > 0.0)
                and (inert_i is None or (len(inert_i) == 3 and all(math.isfinite(float(iv)) and float(iv) > 0.0 for iv in inert_i)))
                and (prod_i is None or (len(prod_i) == 3 and all(math.isfinite(float(pv)) for pv in prod_i)))
                and (flex_i is None or _parse_dynamic_flex_param(flex_i) is not None)
            )
            if ok_i and (inert_i is not None or prod_i is not None):
                if inert_i is not None:
                    ixx_c, iyy_c, izz_c = float(inert_i[0]), float(inert_i[1]), float(inert_i[2])
                else:
                    b_c, c_c, m_c = float(p_i.ref_span_m), float(p_i.ref_chord_m), float(m_i)
                    ixx_c = max(m_c * b_c * b_c / 12.0, 1.0e-7)
                    iyy_c = max(m_c * (b_c * b_c + c_c * c_c) / 12.0, 1.0e-7)
                    izz_c = max(m_c * c_c * c_c / 12.0, 1.0e-7)
                tol_c = 1.0e-12 * max(ixx_c, iyy_c, izz_c)
                if (ixx_c + iyy_c + tol_c < izz_c) or (iyy_c + izz_c + tol_c < ixx_c) or (izz_c + ixx_c + tol_c < iyy_c):
                    ok_i = False
                elif prod_i is not None:
                    ixy_c, ixz_c, iyz_c = float(prod_i[0]), float(prod_i[1]), float(prod_i[2])
                    mat_c = np.array([[ixx_c, ixy_c, ixz_c], [ixy_c, iyy_c, iyz_c], [ixz_c, iyz_c, izz_c]], dtype=np.float64)
                    eigs_c = np.linalg.eigvalsh(mat_c)
                    tr_c = ixx_c + iyy_c + izz_c
                    if float(eigs_c[0]) <= 1.0e-12 * tr_c or float(eigs_c[0] + eigs_c[1]) + tol_c < float(eigs_c[2]):
                        ok_i = False
            if ok_i:
                valid_idx.append(i)

        if not valid_idx:
            return [_invalid_summary() for _ in range(B)]
        if len(valid_idx) < B:
            sub_res = self.simulate_batch(
                polars=[polars[i] for i in valid_idx],
                masses_kg=[masses_kg[i] for i in valid_idx],
                launch_speeds_mps=[launch_speeds_mps[i] for i in valid_idx],
                launch_pitches_deg=[pitches_in[i] for i in valid_idx],
                launch_rolls_deg=[rolls_in[i] for i in valid_idx],
                launch_yaws_deg=[yaws_in[i] for i in valid_idx],
                launch_altitudes_m=[alts_in[i] for i in valid_idx],
                winds_mps=[winds_in[i] for i in valid_idx],
                gust_intensities=[gusts_in[i] for i in valid_idx],
                seeds=[seeds_in[i] for i in valid_idx],
                duration_s=duration_s,
                dt=dt,
                inertias_kg_m2=[inertias_kg_m2[i] for i in valid_idx] if inertias_kg_m2 is not None else None,
                inertia_products_kg_m2=[inertia_products_kg_m2[i] for i in valid_idx] if inertia_products_kg_m2 is not None else None,
                dynamic_flex_params=[dynamic_flex_params[i] for i in valid_idx] if dynamic_flex_params is not None else None,
            )
            out_all: List[FlightSummary] = [_invalid_summary() for _ in range(B)]
            for k, orig_i in enumerate(valid_idx):
                out_all[orig_i] = sub_res[k]
            return out_all

        xp = self.backend.xp
        dt = min(float(dt), 0.002)
        steps = int(math.ceil(duration_s / dt))

        m = xp.maximum(xp.asarray(masses_kg, dtype=xp.float64), 1.0e-4)
        s_ref = xp.asarray([p.ref_area_m2 for p in polars], dtype=xp.float64)
        c_ref = xp.asarray([p.ref_chord_m for p in polars], dtype=xp.float64)
        b_ref = xp.asarray([p.ref_span_m for p in polars], dtype=xp.float64)

        cl0 = xp.asarray([p.cl0 for p in polars], dtype=xp.float64)
        cl_alpha = xp.asarray([p.cl_alpha for p in polars], dtype=xp.float64)
        cm0 = xp.asarray([p.cm0 for p in polars], dtype=xp.float64)
        cm_alpha = xp.asarray([p.cm_alpha for p in polars], dtype=xp.float64)
        cd0 = xp.asarray([p.cd0 for p in polars], dtype=xp.float64)
        induced_k = xp.asarray([p.induced_k for p in polars], dtype=xp.float64)
        cl_max = xp.asarray([p.cl_max for p in polars], dtype=xp.float64)
        a_stall = xp.radians(xp.asarray([p.stall_alpha_deg for p in polars], dtype=xp.float64))
        a_blend = math.radians(45.0)
        cl_roll0 = xp.asarray([p.cl_roll0 for p in polars], dtype=xp.float64)
        cn_yaw0 = xp.asarray([p.cn_yaw0 for p in polars], dtype=xp.float64)
        polhamus_kv = xp.asarray([float(getattr(p, "polhamus_kv", 0.0)) for p in polars], dtype=xp.float64)
        polhamus_cm_arr = xp.asarray([float(getattr(p, "polhamus_cm_coeff", 0.08)) for p in polars], dtype=xp.float64)
        cm_q_arr = xp.asarray([float(getattr(p, "cm_q", -0.95)) for p in polars], dtype=xp.float64)
        cm_adot_arr = xp.asarray([float(getattr(p, "cm_alpha_dot", -0.20)) for p in polars], dtype=xp.float64)
        cl_p_arr = xp.asarray([float(getattr(p, "cl_p", -0.50)) for p in polars], dtype=xp.float64)
        cn_r_arr = xp.asarray([float(getattr(p, "cn_r", -0.22)) for p in polars], dtype=xp.float64)
        ref_speed_arr = xp.asarray([max(float(getattr(p, "ref_speed_mps", 8.0)), 1.5) for p in polars], dtype=xp.float64)
        cd0_re_exp_arr = xp.asarray([float(getattr(p, "cd0_re_exp", 0.35)) for p in polars], dtype=xp.float64)
        cd0_comp_resolved = [_resolve_cd0_components(p) for p in polars]
        has_cd0_comp_arr = xp.asarray([c[0] for c in cd0_comp_resolved], dtype=bool)
        cd0_lam_arr = xp.asarray([c[1] for c in cd0_comp_resolved], dtype=xp.float64)
        cd0_rf_arr = xp.asarray([c[2] for c in cd0_comp_resolved], dtype=xp.float64)
        cd0_const_arr = xp.asarray([c[3] for c in cd0_comp_resolved], dtype=xp.float64)
        sm_norm = np.asarray([p.static_margin_norm for p in polars], dtype=np.float64)

        dihedral_rad_np = np.radians(np.asarray([p.dihedral_deg for p in polars], dtype=np.float64))
        cl_beta_list = [
            float(p.cl_beta) if p.cl_beta is not None else float(-0.8 * max(float(dihedral_rad_np[i]), -0.25))
            for i, p in enumerate(polars)
        ]
        cl_beta = xp.asarray(cl_beta_list, dtype=xp.float64)
        cn_beta = xp.asarray([float(p.cn_beta) for p in polars], dtype=xp.float64)
        cy_beta = xp.asarray([float(p.cy_beta) for p in polars], dtype=xp.float64)

        ixx_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_span_m for p in polars]) ** 2) / 12.0, 1.0e-7)
        iyy_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_span_m for p in polars]) ** 2 + np.asarray([p.ref_chord_m for p in polars]) ** 2) / 12.0, 1.0e-7)
        izz_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_chord_m for p in polars]) ** 2) / 12.0, 1.0e-7)

        I_mat_np = np.zeros((B, 3, 3), dtype=np.float64)
        I_inv_np = np.zeros((B, 3, 3), dtype=np.float64)
        for i in range(B):
            inert_i = inertias_kg_m2[i] if inertias_kg_m2 is not None else None
            if inert_i is not None:
                ixx_i = max(float(inert_i[0]), 1.0e-7)
                iyy_i = max(float(inert_i[1]), 1.0e-7)
                izz_i = max(float(inert_i[2]), 1.0e-7)
            else:
                ixx_i, iyy_i, izz_i = float(ixx_def[i]), float(iyy_def[i]), float(izz_def[i])

            prod_i = inertia_products_kg_m2[i] if inertia_products_kg_m2 is not None else None
            if prod_i is not None:
                ixy_i, ixz_i, iyz_i = float(prod_i[0]), float(prod_i[1]), float(prod_i[2])
            else:
                ixy_i = ixz_i = iyz_i = 0.0

            I_mat_np[i], I_inv_np[i] = _safe_symmetric_inertia_inv(ixx_i, iyy_i, izz_i, ixy_i, ixz_i, iyz_i)
            if self.enable_added_mass:
                _, _ixx_a, _izz_a = compute_low_ar_added_mass_inertia(self.rho, polars[i].ref_area_m2, polars[i].ref_chord_m, polars[i].ref_span_m)
                I_mat_np[i, 0, 0] += _ixx_a
                I_mat_np[i, 2, 2] += _izz_a
                I_inv_np[i] = np.linalg.inv(I_mat_np[i])

        m_np = np.maximum(np.asarray(masses_kg, dtype=np.float64), 1.0e-4)
        m_y_np = (m_np + np.asarray([compute_low_ar_added_mass_inertia(self.rho, p.ref_area_m2, p.ref_chord_m, p.ref_span_m)[0] for p in polars], dtype=np.float64)) if self.enable_added_mass else m_np
        inv_my_arr = xp.asarray(1.0 / m_y_np, dtype=xp.float64)
        m_over_my_arr = xp.asarray(m_np / m_y_np, dtype=xp.float64)

        I_mat = xp.asarray(I_mat_np, dtype=xp.float64)
        I_inv = xp.asarray(I_inv_np, dtype=xp.float64)
        flex_np = np.zeros((B, 4), dtype=np.float64)
        if dynamic_flex_params is not None:
            for i in range(B):
                fp = dynamic_flex_params[i]
                if fp is not None:
                    parsed_fp = _parse_dynamic_flex_param(fp)
                    assert parsed_fp is not None
                    flex_np[i, 0], flex_np[i, 1], flex_np[i, 2], flex_np[i, 3] = parsed_fp
        flex_inv_v2_arr = xp.asarray(flex_np[:, 0], dtype=xp.float64)
        flex_cd0_arr = xp.asarray(flex_np[:, 1], dtype=xp.float64)
        flex_clb_arr = xp.asarray(flex_np[:, 2], dtype=xp.float64)
        flex_indk_arr = xp.asarray(flex_np[:, 3], dtype=xp.float64)
        has_dynamic_flex = bool(np.any(flex_np[:, 0] > 0.0))

        pitches = launch_pitches_deg if launch_pitches_deg is not None else [0.0] * B
        rolls = launch_rolls_deg if launch_rolls_deg is not None else [0.0] * B
        yaws = launch_yaws_deg if launch_yaws_deg is not None else [0.0] * B
        alts = launch_altitudes_m if launch_altitudes_m is not None else [1.5] * B
        winds = winds_mps if winds_mps is not None else [(0.0, 0.0, 0.0)] * B
        gusts = gust_intensities if gust_intensities is not None else [0.0] * B
        seed_list = seeds if seeds is not None else [42 + i for i in range(B)]

        # Initial (B, 13) state: [x, y, z, vx, vy, vz, qw, qx, qy, qz, p, q, r]
        y0_np = np.zeros((B, 13), dtype=np.float64)
        for i in range(B):
            phi0 = math.radians(float(rolls[i]))
            th0 = math.radians(float(pitches[i]))
            psi0 = math.radians(float(yaws[i]))
            r0 = _rotation_body_to_world(phi0, th0, psi0)
            q0 = _quat_from_euler(phi0, th0, psi0)
            y0_np[i, 0:3] = [0.0, float(alts[i]), 0.0]
            y0_np[i, 3:6] = r0 @ np.array([float(launch_speeds_mps[i]), 0.0, 0.0])
            y0_np[i, 6:10] = q0

        y = xp.asarray(y0_np, dtype=xp.float64)
        base_wind = xp.asarray(winds, dtype=xp.float64)
        gust_amp = xp.asarray(gusts, dtype=xp.float64)
        has_gust = bool(np.any(np.asarray(gusts, dtype=np.float64) > 0.0))
        # Airspeed-dependent Dryden turbulence states: stage1/stage2 (B, 3) + independent roll-gust channel (B,)
        # Vertical/lateral transfer H(s) = sigma*sqrt(tau)*(1 + sqrt(3)*tau*s)/(1 + tau*s)^2
        # realized via linear combination g = c1*s1 + c2*s2 (stationary Var(g) == sigma^2).
        dryden_c1 = math.sqrt(1.5)
        dryden_c2 = (1.0 - math.sqrt(3.0)) / math.sqrt(2.0)
        gust_s1 = xp.zeros((B, 3), dtype=xp.float64)
        gust_s2 = xp.zeros((B, 3), dtype=xp.float64)
        gust_state = xp.zeros((B, 3), dtype=xp.float64)
        roll_gust_state = xp.zeros(B, dtype=xp.float64)
        if has_gust:
            rngs = [np.random.default_rng(int(s)) for s in seed_list]
            init_z = xp.asarray(
                np.stack([rng.standard_normal(6) for rng in rngs], axis=0),
                dtype=xp.float64,
            )
            gust_state[:, 0] = gust_amp * init_z[:, 0]
            gust_s1[:, 1] = gust_amp * init_z[:, 1]
            gust_s2[:, 1] = 0.5 * gust_amp * (init_z[:, 1] + init_z[:, 2])
            gust_state[:, 1] = dryden_c1 * gust_s1[:, 1] + dryden_c2 * gust_s2[:, 1]
            gust_s1[:, 2] = gust_amp * init_z[:, 3]
            gust_s2[:, 2] = 0.5 * gust_amp * (init_z[:, 3] + init_z[:, 4])
            gust_state[:, 2] = dryden_c1 * gust_s1[:, 2] + dryden_c2 * gust_s2[:, 2]
            roll_gust_state = gust_amp * init_z[:, 5]
            noise_all = xp.asarray(
                np.stack([rng.standard_normal((steps, 4)) for rng in rngs], axis=1),
                dtype=xp.float64,
            )
        else:
            noise_all = None

        if not self.backend.is_gpu and B <= self._SCALAR_FASTPATH_MAX_BATCH:
            return self._simulate_batch_cpu_scalar(B, steps, dt, polars, masses_kg, cl_beta_list, I_mat_np, I_inv_np, y0_np, winds, gusts, alts, rolls, sm_norm, self.backend.to_numpy(gust_s1), self.backend.to_numpy(gust_s2), self.backend.to_numpy(gust_state), self.backend.to_numpy(roll_gust_state), self.backend.to_numpy(noise_all) if noise_all is not None else None, flex_np)
        inv_stall_span, x_ac_rel, sm_post = 1.0 / xp.maximum(a_blend - a_stall, 1e-6), cm_alpha / xp.maximum(cl_alpha, 0.2), xp.where(cm_alpha < 0.0, xp.clip(-cm_alpha / xp.maximum(cl_alpha, 0.2) / 0.18, 0.0, 1.0), 0.0)
        def deriv_batch(state, wind_vec, roll_gust_rad_s):
            vel = state[:, 3:6]
            qw = state[:, 6]
            qx = state[:, 7]
            qy = state[:, 8]
            qz = state[:, 9]
            p = state[:, 10]
            q = state[:, 11]
            r = state[:, 12]

            # Normalize quaternion locally inside RK4 stages for exact SO(3) orthogonality
            q_norm = xp.maximum(xp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0e-12)
            qw, qx, qy, qz = qw / q_norm, qx / q_norm, qy / q_norm, qz / q_norm

            # Singularity-free quaternion kinematics: dq/dt = 0.5 * q (*) (0, p, q, r)
            dqw = 0.5 * (-qx * p - qy * q - qz * r)
            dqx = 0.5 * (qw * p + qy * r - qz * q)
            dqy = 0.5 * (qw * q - qx * r + qz * p)
            dqz = 0.5 * (qw * r + qx * q - qy * p)

            # Body-to-world rotation matrix R(q)
            r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
            r01 = 2.0 * (qx * qy - qw * qz)
            r02 = 2.0 * (qx * qz + qw * qy)
            r10 = 2.0 * (qx * qy + qw * qz)
            r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
            r12 = 2.0 * (qy * qz - qw * qx)
            r20 = 2.0 * (qx * qz - qw * qy)
            r21 = 2.0 * (qy * qz + qw * qx)
            r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

            # v_body = R^T @ (vel - wind_vec)
            va = vel - wind_vec
            vax, vay, vaz = va[:, 0], va[:, 1], va[:, 2]
            vx = r00 * vax + r10 * vay + r20 * vaz
            vy = r01 * vax + r11 * vay + r21 * vaz
            vz = r02 * vax + r12 * vay + r22 * vaz

            speed = xp.sqrt(vx * vx + vy * vy + vz * vz)
            moving = speed >= 0.15
            safe_speed = xp.where(moving, speed, 1.0)

            vx_safe = xp.where((xp.abs(vx) > 1e-6) | (xp.abs(vy) > 1e-6), vx, 1e-6)
            alpha = xp.arctan2(-vy, vx_safe)
            beta = xp.arcsin(xp.minimum(xp.maximum(vz / safe_speed, -0.999), 0.999))

            # Polar evaluation with smooth Hoerner post-stall blend
            a_abs = xp.abs(alpha)
            t_s = xp.minimum(xp.maximum((a_abs - a_stall) * inv_stall_span, 0.0), 1.0)
            w_stall = t_s * t_s * (3.0 - 2.0 * t_s)

            sa, ca = xp.sin(alpha), xp.cos(alpha)
            # Dynamic low-Re cd0 scaling (component-wise Re^-0.5 / Re^-exp / Re^0 when decomposed)
            v_ratio = ref_speed_arr / xp.maximum(safe_speed, 1.5)
            s_exp = xp.minimum(xp.maximum(v_ratio ** cd0_re_exp_arr, 0.70), 1.85)
            s_lam = xp.minimum(xp.maximum(xp.sqrt(v_ratio), 0.70), 1.85)
            cd0_dyn = xp.where(has_cd0_comp_arr, xp.maximum(cd0_lam_arr * s_lam + cd0_rf_arr * s_exp + cd0_const_arr, 0.008), cd0 * s_exp)
            if has_dynamic_flex:
                fq_arr = xp.where(moving & (flex_inv_v2_arr > 0.0), xp.minimum(1.5, speed * speed * flex_inv_v2_arr), 0.0)
                cd0_dyn = cd0_dyn + fq_arr * flex_cd0_arr
                ind_k_eff = induced_k + fq_arr * flex_indk_arr
                cl_beta_eff = xp.where(flex_inv_v2_arr > 0.0, xp.minimum(0.20, xp.maximum(-0.60, cl_beta + fq_arr * flex_clb_arr)), cl_beta)
            else:
                ind_k_eff = induced_k
                cl_beta_eff = cl_beta
            # SSOT calibrated attached-flow aerodynamics with CG-relative vortex lever arm
            cl_att, cl_vortex, cd_att, cm_att = evaluate_attached_aero(
                alpha=alpha,
                cl_lin=cl0 + cl_alpha * alpha,
                cm_lin=cm0 + cm_alpha * alpha,
                cd0=cd0_dyn,
                induced_k=ind_k_eff,
                polhamus_kv=polhamus_kv,
                x_ac_rel=x_ac_rel,
                polhamus_cm_coeff=polhamus_cm_arr,
                cl_max=cl_max,
                xp=xp, sin_alpha=sa, cos_alpha=ca,
            )
            # Scale flat-plate post-stall lift so peak 4/(3*sqrt(3)) never exceeds 0.85 * cl_max
            cl_plate_scale = xp.minimum(1.0, xp.maximum(cl_max, 0.0) * (0.85 / 0.769800358919501))
            cl_plate = cl_plate_scale * (2.0 * sa * ca * xp.abs(ca))
            cl = (1.0 - w_stall) * cl_att + w_stall * cl_plate

            cd_plate = cd0_dyn + 2.0 * (sa * sa)
            cd = xp.maximum(xp.maximum((1.0 - w_stall) * cd_att + w_stall * cd_plate, cd0_dyn), 0.01)
            # Scale post-stall restoring moment by static stability so aft-CG unstable planes do not self-stabilize
            cm_plate = -0.35 * sm_post * sa
            cm_static = (1.0 - w_stall) * cm_att + w_stall * cm_plate

            q_dyn = 0.5 * self.rho * speed * speed
            p_eff = p + roll_gust_rad_s
            p_hat = p_eff * b_ref / (2.0 * safe_speed)
            yaw_hat = q * b_ref / (2.0 * safe_speed)
            pitch_hat = r * c_ref / (2.0 * safe_speed)

            cy = cy_beta * beta

            # Strictly orthogonal 3D wind-axis force triad:
            #   e_D = -v_hat,  e_L = (-vy/v_xy, vx/v_xy, 0),  e_Y = v_hat x e_L (normalized)
            # Guarantees F_body . v_body = -drag_n * speed <= 0 at arbitrary 3D (alpha, beta).
            lift_n = xp.where(moving, q_dyn * s_ref * cl, 0.0)
            drag_n = xp.where(moving, q_dyn * s_ref * cd, 0.0)
            side_n = xp.where(moving, q_dyn * s_ref * cy, 0.0)

            vhx = vx / safe_speed
            vhy = vy / safe_speed
            vhz = vz / safe_speed

            v_xy = xp.sqrt(vx * vx + vy * vy)
            has_xy = v_xy > 1e-6
            safe_vxy = xp.where(has_xy, v_xy, 1.0)
            lx = xp.where(has_xy, -vy / safe_vxy, 0.0)
            ly = xp.where(has_xy, vx / safe_vxy, 1.0)
            # e_Y = v_hat x (lx, ly, 0) = (-vhz * ly, vhz * lx, vhx * ly - vhy * lx)
            sy_x = -vhz * ly
            sy_y = vhz * lx
            sy_z = vhx * ly - vhy * lx
            sy_norm = xp.maximum(xp.sqrt(sy_x * sy_x + sy_y * sy_y + sy_z * sy_z), 1.0e-9)
            sy_x = xp.where(has_xy, sy_x / sy_norm, 0.0)
            sy_y = xp.where(has_xy, sy_y / sy_norm, 0.0)
            sy_z = xp.where(has_xy, sy_z / sy_norm, 1.0)

            fbx = -drag_n * vhx + lift_n * lx + side_n * sy_x
            fby = -drag_n * vhy + lift_n * ly + side_n * sy_y
            fbz = -drag_n * vhz + side_n * sy_z

            if self.enable_added_mass:
                ma_arr = (1.0 / inv_my_arr) - m
                fbx_am = fbx + ma_arr * r * vy
                fby_am = fby + ma_arr * (r * vx - p * vz)
                fbz_am = fbz - ma_arr * p * vy
            else:
                fbx_am, fby_am, fbz_am = fbx, fby, fbz

            # Exact body-frame alpha_dot = (-vx * dv_by + vy * dv_bx) / (vx^2 + vy^2) for unsteady downwash lag
            abx = fbx_am / m - r10 * self.g
            aby = fby_am * inv_my_arr - m_over_my_arr * r11 * self.g
            dv_bx = abx + r * vy - q * vz
            dv_by = aby + p * vz - r * vx
            vxy_sq = xp.maximum(vx * vx + vy * vy, 0.25)
            alpha_dot = xp.where(moving, xp.minimum(xp.maximum((-vx * dv_by + vy * dv_bx) / vxy_sq, -25.0), 25.0), 0.0)
            alpha_dot_hat = alpha_dot * c_ref / (2.0 * safe_speed)

            # Analytical roll-yaw cross-coupling in (+X fwd, +Y up, +Z right) body frame
            cl_r_term = -0.25 * cl * yaw_hat
            cn_p_term = 0.125 * cl * p_hat
            cm = cm_static + cm_q_arr * pitch_hat + cm_adot_arr * alpha_dot_hat
            c_roll = cl_roll0 + cl_beta_eff * beta + cl_p_arr * p_hat + cl_r_term
            c_yaw = cn_yaw0 + cn_beta * beta + cn_r_arr * yaw_hat + cn_p_term

            # f_world = R @ f_body
            fwx = r00 * fbx + r01 * fby + r02 * fbz
            fwy = r10 * fbx + r11 * fby + r12 * fbz
            fwz = r20 * fbx + r21 * fby + r22 * fbz

            tx = xp.where(moving, q_dyn * s_ref * b_ref * c_roll, 0.0)
            ty = xp.where(moving, q_dyn * s_ref * b_ref * c_yaw, 0.0)
            tz = xp.where(moving, q_dyn * s_ref * c_ref * cm, 0.0)

            # Full 3x3 Euler rigid-body equations: I * d(omega)/dt = tau - omega x (I * omega)
            hx = I_mat[:, 0, 0] * p + I_mat[:, 0, 1] * q + I_mat[:, 0, 2] * r
            hy = I_mat[:, 1, 0] * p + I_mat[:, 1, 1] * q + I_mat[:, 1, 2] * r
            hz = I_mat[:, 2, 0] * p + I_mat[:, 2, 1] * q + I_mat[:, 2, 2] * r

            rhs_x = tx - (q * hz - r * hy)
            rhs_y = ty - (r * hx - p * hz)
            rhs_z = tz - (p * hy - q * hx)

            dp = I_inv[:, 0, 0] * rhs_x + I_inv[:, 0, 1] * rhs_y + I_inv[:, 0, 2] * rhs_z
            dq = I_inv[:, 1, 0] * rhs_x + I_inv[:, 1, 1] * rhs_y + I_inv[:, 1, 2] * rhs_z
            dr = I_inv[:, 2, 0] * rhs_x + I_inv[:, 2, 1] * rhs_y + I_inv[:, 2, 2] * rhs_z

            d = xp.empty_like(state)
            d[:, 0:3] = vel
            if self.enable_added_mass:
                gyc = (1.0 - m_over_my_arr) * self.g * r11
                d[:, 3] = r00 * (fbx_am / m) + r01 * (fby_am * inv_my_arr) + r02 * (fbz_am / m) + r01 * gyc
                d[:, 4] = r10 * (fbx_am / m) + r11 * (fby_am * inv_my_arr) + r12 * (fbz_am / m) - self.g + r11 * gyc
                d[:, 5] = r20 * (fbx_am / m) + r21 * (fby_am * inv_my_arr) + r22 * (fbz_am / m) + r21 * gyc
            else:
                d[:, 3] = fwx / m
                d[:, 4] = fwy / m - self.g
                d[:, 5] = fwz / m
            d[:, 6] = dqw
            d[:, 7] = dqx
            d[:, 8] = dqy
            d[:, 9] = dqz
            d[:, 10] = dp
            d[:, 11] = dq
            d[:, 12] = dr
            return d, cl / xp.maximum(cd, 1e-6), alpha, vx

        active = xp.ones(B, dtype=bool)
        flight_t = xp.zeros(B, dtype=xp.float64)
        max_alt = xp.asarray(alts, dtype=xp.float64)
        max_roll = xp.abs(xp.asarray(rolls, dtype=xp.float64))
        steady_steps = xp.zeros(B, dtype=xp.int64)
        steady_ld_sum = xp.zeros(B, dtype=xp.float64)
        skim_steps = xp.zeros(B, dtype=xp.int64)
        total_steps = xp.zeros(B, dtype=xp.int64)
        landed = xp.zeros(B, dtype=bool)
        crashed = xp.zeros(B, dtype=bool)
        diverged = xp.zeros(B, dtype=bool)

        deg_per_rad = 180.0 / math.pi
        # Dryden spatial turbulence length scales [m] for indoor/low-altitude paper airplanes
        L_u = 3.0
        L_vw = 1.5
        zero_roll_gust = xp.zeros(B, dtype=xp.float64)
        q_eff_c = 0.25 * self.rho * s_ref
        lam_dt_coeff_arr = xp.maximum(xp.maximum(xp.maximum(xp.maximum(q_eff_c * (b_ref * b_ref) * xp.abs(cl_p_arr) * xp.abs(I_inv[:, 0, 0]), q_eff_c * (c_ref * c_ref) * (xp.abs(cm_q_arr) + xp.abs(cm_adot_arr)) * xp.abs(I_inv[:, 2, 2])), q_eff_c * (b_ref * b_ref) * xp.abs(cn_r_arr) * xp.abs(I_inv[:, 1, 1])), (0.5 * self.rho * s_ref) * (xp.maximum(xp.abs(cl_alpha), 2.0) + cd0 + 2.0) / m), xp.maximum(xp.sqrt(0.5 * self.rho * s_ref * c_ref * xp.abs(cm_alpha) * xp.abs(I_inv[:, 2, 2])), xp.sqrt(0.5 * self.rho * s_ref * b_ref * xp.abs(cn_beta) * xp.abs(I_inv[:, 1, 1])))) * dt
        orig_idx = np.arange(B, dtype=np.intp)
        compacted = False

        sync_stride = 64 if self.backend.is_gpu else 1
        for step_idx in range(steps):
            if step_idx % sync_stride == 0 and not bool(xp.any(active)):
                break
            if not self.backend.is_gpu and int(np.count_nonzero(active)) < int(0.75 * len(active)):
                if not compacted:
                    out_y, out_t, out_max_alt, out_max_roll, out_steady, out_ld_sum, out_skim, out_tot, out_land, out_crash, out_div, compacted = y.copy(), flight_t.copy(), max_alt.copy(), max_roll.copy(), steady_steps.copy(), steady_ld_sum.copy(), skim_steps.copy(), total_steps.copy(), landed.copy(), crashed.copy(), diverged.copy(), True
                else:
                    di = orig_idx[~active]
                    if len(di):
                        out_y[di], out_t[di], out_max_alt[di], out_max_roll[di], out_steady[di], out_ld_sum[di], out_skim[di], out_tot[di], out_land[di], out_crash[di], out_div[di] = y[~active], flight_t[~active], max_alt[~active], max_roll[~active], steady_steps[~active], steady_ld_sum[~active], skim_steps[~active], total_steps[~active], landed[~active], crashed[~active], diverged[~active]
                k = active
                orig_idx, y, base_wind, gust_amp, gust_s1, gust_s2, gust_state, roll_gust_state, zero_roll_gust = orig_idx[k], y[k], base_wind[k], gust_amp[k], gust_s1[k], gust_s2[k], gust_state[k], roll_gust_state[k], zero_roll_gust[k]
                inv_my_arr, m_over_my_arr, flex_inv_v2_arr, flex_cd0_arr, flex_clb_arr, flex_indk_arr = inv_my_arr[k], m_over_my_arr[k], flex_inv_v2_arr[k], flex_cd0_arr[k], flex_clb_arr[k], flex_indk_arr[k]
                m, s_ref, c_ref, b_ref, cl0, cl_alpha, cm0, cm_alpha, cd0, induced_k, cl_max, a_stall, cl_roll0, cn_yaw0, polhamus_kv, polhamus_cm_arr = m[k], s_ref[k], c_ref[k], b_ref[k], cl0[k], cl_alpha[k], cm0[k], cm_alpha[k], cd0[k], induced_k[k], cl_max[k], a_stall[k], cl_roll0[k], cn_yaw0[k], polhamus_kv[k], polhamus_cm_arr[k]
                cm_q_arr, cm_adot_arr, cl_p_arr, cn_r_arr, ref_speed_arr, cd0_re_exp_arr, has_cd0_comp_arr, cd0_lam_arr, cd0_rf_arr, cd0_const_arr, cl_beta, cn_beta, cy_beta, I_mat, I_inv, inv_stall_span, x_ac_rel, sm_post, lam_dt_coeff_arr = cm_q_arr[k], cm_adot_arr[k], cl_p_arr[k], cn_r_arr[k], ref_speed_arr[k], cd0_re_exp_arr[k], has_cd0_comp_arr[k], cd0_lam_arr[k], cd0_rf_arr[k], cd0_const_arr[k], cl_beta[k], cn_beta[k], cy_beta[k], I_mat[k], I_inv[k], inv_stall_span[k], x_ac_rel[k], sm_post[k], lam_dt_coeff_arr[k]
                flight_t, max_alt, max_roll, steady_steps, steady_ld_sum, skim_steps, total_steps, active, landed, crashed, diverged = flight_t[k], max_alt[k], max_roll[k], steady_steps[k], steady_ld_sum[k], skim_steps[k], total_steps[k], active[k], landed[k], crashed[k], diverged[k]

            if noise_all is not None:
                n_step = noise_all[step_idx, orig_idx] if compacted else noise_all[step_idx]
                v_air = xp.maximum(xp.sqrt(xp.sum((y[:, 3:6] - base_wind) ** 2, axis=1)), 1.5)
                tau_u = xp.maximum(L_u / v_air, 4.0 * dt)
                tau_vw = xp.maximum(L_vw / v_air, 4.0 * dt)
                # Longitudinal u: 1st-order Dryden filter
                dec_u = xp.exp(-dt / tau_u)
                sig_u = xp.sqrt(xp.maximum(1.0 - dec_u * dec_u, 0.0))
                gust_state[:, 0] = dec_u * gust_state[:, 0] + sig_u * gust_amp * n_step[:, 0]
                # Vertical & lateral (v, w): exact 2nd-order Dryden shaping filter with numerator zero
                dec_vw = xp.exp(-dt / tau_vw)
                sig_vw = xp.sqrt(xp.maximum(1.0 - dec_vw * dec_vw, 0.0))
                for ax in (1, 2):
                    gust_s1[:, ax] = dec_vw * gust_s1[:, ax] + sig_vw * gust_amp * n_step[:, ax]
                    gust_s2[:, ax] = dec_vw * gust_s2[:, ax] + (1.0 - dec_vw) * gust_s1[:, ax]
                    gust_state[:, ax] = dryden_c1 * gust_s1[:, ax] + dryden_c2 * gust_s2[:, ax]
                # Decorrelated spanwise roll-gust channel (isotropic turbulence: <w_g * dw_g/dz> = 0)
                roll_gust_state = dec_vw * roll_gust_state + sig_vw * gust_amp * n_step[:, 3]
                roll_gust = 0.25 * roll_gust_state / L_vw
            else:
                roll_gust = zero_roll_gust

            wind_now = base_wind + gust_state

            # Adaptive RK4 sub-stepping using precomputed rotational + translational stiffness coefficient
            v_air_now = xp.sqrt(xp.sum((y[:, 3:6] - wind_now) ** 2, axis=1))
            lam_dt = xp.where(active, lam_dt_coeff_arr * v_air_now, 0.0)
            n_sub_arr = _compute_n_sub_vectorized(xp, lam_dt)
            max_n_sub = int(self.backend.to_numpy(xp.max(n_sub_arr)))
            sub_dt_col = (dt / n_sub_arr.astype(xp.float64))[:, None]

            y_cur = y
            k1, ld1, alpha1, vx1 = deriv_batch(y_cur, wind_now, roll_gust)
            for sub_idx in range(max_n_sub):
                sub_mask = active & (n_sub_arr > sub_idx)
                sub_dt_eff = xp.where(sub_mask, sub_dt_col[:, 0], 0.0)[:, None]
                if sub_idx > 0:
                    k1, _, _, _ = deriv_batch(y_cur, wind_now, roll_gust)
                k2, _, _, _ = deriv_batch(y_cur + 0.5 * sub_dt_eff * k1, wind_now, roll_gust)
                k3, _, _, _ = deriv_batch(y_cur + 0.5 * sub_dt_eff * k2, wind_now, roll_gust)
                k4, _, _, _ = deriv_batch(y_cur + sub_dt_eff * k3, wind_now, roll_gust)
                y_step = y_cur + (sub_dt_eff / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                q_n = xp.maximum(xp.sqrt(xp.sum(y_step[:, 6:10] ** 2, axis=1, keepdims=True)), 1.0e-12)
                y_step[:, 6:10] = y_step[:, 6:10] / q_n
                y_cur = xp.where(sub_mask[:, None], y_step, y_cur)
            y_next = y_cur

            v_norm = xp.sqrt(xp.sum(y_next[:, 3:6] ** 2, axis=1))
            w_norm = xp.sqrt(xp.sum(y_next[:, 10:13] ** 2, axis=1))
            finite_ok = xp.all(xp.isfinite(y_next), axis=1)
            bad_now = active & ((~finite_ok) | (v_norm > 80.0) | (w_norm > 90.0))
            diverged = diverged | bad_now
            still_ok = active & (~bad_now)

            y = xp.where(still_ok[:, None], y_next, y)
            flight_t = xp.where(still_ok, flight_t + dt, flight_t)
            total_steps = xp.where(still_ok, total_steps + 1, total_steps)

            alt = y[:, 1]
            max_alt = xp.where(still_ok, xp.maximum(max_alt, alt), max_alt)

            # Extract Euler roll & pitch cleanly from unit quaternion (no gimbal singularity)
            qw_s, qx_s, qy_s, qz_s = y[:, 6], y[:, 7], y[:, 8], y[:, 9]
            r10_s = 2.0 * (qx_s * qy_s + qw_s * qz_s)
            r11_s = 1.0 - 2.0 * (qx_s * qx_s + qz_s * qz_s)
            r12_s = 2.0 * (qy_s * qz_s - qw_s * qx_s)
            roll_rad = xp.arctan2(-r12_s, r11_s)
            pitch_rad = xp.arcsin(xp.minimum(xp.maximum(r10_s, -1.0), 1.0))

            roll_deg = xp.abs(roll_rad) * deg_per_rad
            max_roll = xp.where(still_ok, xp.maximum(max_roll, roll_deg), max_roll)

            pitch_deg = xp.abs(pitch_rad) * deg_per_rad
            is_steady = still_ok & (xp.abs(alpha1) * deg_per_rad < 15.0) & (roll_deg < 35.0) & (pitch_deg < 35.0) & (vx1 > 1.0)
            steady_steps = xp.where(is_steady, steady_steps + 1, steady_steps)
            steady_ld_sum = xp.where(is_steady, steady_ld_sum + xp.minimum(xp.maximum(ld1, 0.0), 25.0), steady_ld_sum)
            skim_steps = xp.where(still_ok & (alt < 0.15), skim_steps + 1, skim_steps)

            hit_ground = still_ok & (alt <= 0.0)
            is_crash = hit_ground & ((v_norm > 20.0) | (pitch_deg > 45.0) | (roll_deg > 85.0) | (y[:, 4] < -4.0))
            is_land = hit_ground & (~is_crash)
            crashed = crashed | is_crash
            landed = landed | is_land
            y[:, 1] = xp.where(hit_ground, 0.0, y[:, 1])

            active = still_ok & (~hit_ground)

        if compacted:
            out_y[orig_idx], out_t[orig_idx], out_max_alt[orig_idx], out_max_roll[orig_idx], out_steady[orig_idx], out_ld_sum[orig_idx], out_skim[orig_idx], out_tot[orig_idx], out_land[orig_idx], out_crash[orig_idx], out_div[orig_idx] = y, flight_t, max_alt, max_roll, steady_steps, steady_ld_sum, skim_steps, total_steps, landed, crashed, diverged
            y, flight_t, max_alt, max_roll, steady_steps, steady_ld_sum, skim_steps, total_steps, landed, crashed, diverged = out_y, out_t, out_max_alt, out_max_roll, out_steady, out_ld_sum, out_skim, out_tot, out_land, out_crash, out_div

        # Transfer final summary arrays back to host once
        y_h = self.backend.to_numpy(y)
        t_h = self.backend.to_numpy(flight_t)
        max_alt_h = self.backend.to_numpy(max_alt)
        max_roll_h = self.backend.to_numpy(max_roll)
        steady_h = self.backend.to_numpy(steady_steps)
        ld_sum_h = self.backend.to_numpy(steady_ld_sum)
        skim_h = self.backend.to_numpy(skim_steps)
        tot_h = np.maximum(self.backend.to_numpy(total_steps), 1)
        land_h = self.backend.to_numpy(landed)
        crash_h = self.backend.to_numpy(crashed)
        div_h = self.backend.to_numpy(diverged)

        summaries: List[FlightSummary] = []
        for i in range(B):
            dist = math.hypot(float(y_h[i, 0]), float(y_h[i, 2]))
            s_frac = float(steady_h[i]) / float(tot_h[i])
            skim_frac = float(skim_h[i]) / float(tot_h[i])
            roll_pen = max(0.0, 1.0 - float(max_roll_h[i]) / 90.0)
            raw_stab = 0.5 * float(sm_norm[i]) + 0.3 * s_frac + 0.2 * roll_pen
            stab = max(0.0, min(1.0, raw_stab)) if math.isfinite(raw_stab) else 0.0
            eff_ld = float(ld_sum_h[i]) / float(steady_h[i]) if steady_h[i] > 0 else 0.0
            st = "diverged" if div_h[i] else ("crashed" if crash_h[i] else ("landed" if land_h[i] else "timeout"))
            summaries.append(
                FlightSummary(
                    flight_time_s=float(t_h[i]),
                    distance_m=dist,
                    max_altitude_m=float(max_alt_h[i]),
                    max_ld_ratio=eff_ld,
                    steady_glide_fraction=s_frac,
                    stability=stab,
                    max_abs_roll_deg=float(max_roll_h[i]),
                    ground_skim_fraction=skim_frac,
                    landed=bool(land_h[i]),
                    crashed=bool(crash_h[i]),
                    diverged=bool(div_h[i]),
                    status=st,
                )
            )
        return summaries

    def _simulate_batch_cpu_scalar(self, B: int, steps: int, dt: float, polars: Sequence[VLMPolar], masses_kg: Sequence[float], cl_beta_list: Sequence[float], I_mat_np: np.ndarray, I_inv_np: np.ndarray, y0_np: np.ndarray, winds: Sequence[Tuple[float, float, float]], gusts: Sequence[float], alts: Sequence[float], rolls: Sequence[float], sm_norm: np.ndarray, gs1_np: np.ndarray, gs2_np: np.ndarray, gst_np: np.ndarray, rg_np: np.ndarray, noise_np: Optional[np.ndarray], flex_np: Optional[np.ndarray] = None) -> List[FlightSummary]:
        if self._USE_C99_KERNEL:
            c99_out = run_c99_scalar_batch(
                B=B, steps=steps, dt=dt, rho=self.rho, g=self.g,
                polars=polars, masses_kg=masses_kg, cl_beta_list=cl_beta_list,
                I_mat_np=I_mat_np, I_inv_np=I_inv_np, y0_np=y0_np,
                winds=winds, gusts=gusts, alts=alts, rolls=rolls,
                gs1_np=gs1_np, gs2_np=gs2_np, gst_np=gst_np, rg_np=rg_np, noise_np=noise_np,
                enable_added_mass=self.enable_added_mass,
                flex_np=flex_np,
            )
            if c99_out is not None:
                out_f, out_i = c99_out
                c99_summaries: List[FlightSummary] = []
                for i in range(B):
                    ft, px_f, pz_f, m_alt, m_roll, s_ld = (float(out_f[i, j]) for j in range(6))
                    st_s, sk_s, tot_s_i, lnd, crs, div = (int(out_i[i, j]) for j in range(6))
                    s_frac = st_s / float(tot_s_i or 1)
                    raw_s = 0.5 * float(sm_norm[i]) + 0.3 * s_frac + 0.2 * max(0.0, 1.0 - m_roll / 90.0)
                    c99_summaries.append(FlightSummary(
                        flight_time_s=ft, distance_m=math.hypot(px_f, pz_f), max_altitude_m=m_alt,
                        max_ld_ratio=(s_ld / st_s if st_s > 0 else 0.0), steady_glide_fraction=s_frac,
                        stability=(max(0.0, min(1.0, raw_s)) if math.isfinite(raw_s) else 0.0),
                        max_abs_roll_deg=m_roll, ground_skim_fraction=sk_s / float(tot_s_i or 1),
                        landed=bool(lnd), crashed=bool(crs), diverged=bool(div),
                        status=("diverged" if div else ("crashed" if crs else ("landed" if lnd else "timeout"))),
                    ))
                return c99_summaries
        sqrt, sin, cos, tan, atan2, asin, exp, ceil, isfinite, isnan, fabs = math.sqrt, math.sin, math.cos, math.tan, math.atan2, math.asin, math.exp, math.ceil, math.isfinite, math.isnan, math.fabs
        rho, g, deg_per_rad, d_c1, d_c2 = self.rho, self.g, 180.0 / math.pi, math.sqrt(1.5), (1.0 - math.sqrt(3.0)) / math.sqrt(2.0)
        summaries: List[FlightSummary] = []
        noise_list = noise_np.tolist() if noise_np is not None else None
        for i in range(B):
            pol, Im, Ii = polars[i], I_mat_np[i], I_inv_np[i]
            m_i = max(float(masses_kg[i]), 1e-4)
            inv_m, s_ref, c_ref, b_ref = 1.0 / m_i, float(pol.ref_area_m2), float(pol.ref_chord_m), float(pol.ref_span_m)
            inv_my = 1.0 / (m_i + (compute_low_ar_added_mass_inertia(rho, s_ref, c_ref, b_ref)[0] if self.enable_added_mass else 0.0))
            m_over_my = m_i * inv_my
            cl0, cl_a, cd0, ind_k, cm0, cm_a, cl_mx, a_st = float(pol.cl0), float(pol.cl_alpha), float(pol.cd0), float(pol.induced_k), float(pol.cm0), float(pol.cm_alpha), float(pol.cl_max), math.radians(float(pol.stall_alpha_deg))
            cl_mx_nan = isnan(cl_mx)
            cl_cap = cl_mx if cl_mx_nan else (0.0 if cl_mx < 0.0 else cl_mx)
            neg_cl_cap = -cl_cap
            cl_pl_2 = min(1.0, max(cl_mx, 0.0) * (0.85 / 0.769800358919501)) * 2.0
            inv_st = 1.0 / max(math.radians(45.0) - a_st, 1e-6)
            pkv, pcm = float(getattr(pol, "polhamus_kv", 0.0)), float(getattr(pol, "polhamus_cm_coeff", 0.08))
            ref_v, cd0_e = max(float(getattr(pol, "ref_speed_mps", 8.0)), 1.5), float(getattr(pol, "cd0_re_exp", 0.35))
            has_cd0_c, cd0_l, cd0_rf, cd0_co = _resolve_cd0_components(pol)
            cl_p, cm_q, cm_ad, cn_r = float(getattr(pol, "cl_p", -0.50)), float(getattr(pol, "cm_q", -0.95)), float(getattr(pol, "cm_alpha_dot", -0.20)), float(getattr(pol, "cn_r", -0.22))
            cl_b, cn_b, cy_b, cl_r0, cn_y0 = float(cl_beta_list[i]), float(pol.cn_beta), float(pol.cy_beta), float(pol.cl_roll0), float(pol.cn_yaw0)
            f_inv_v2, f_cd0_d, f_clb_d, f_indk_d = (float(flex_np[i, 0]), float(flex_np[i, 1]), float(flex_np[i, 2]), float(flex_np[i, 3])) if flex_np is not None else (0.0, 0.0, 0.0, 0.0)
            x_ac = cm_a / max(cl_a, 0.2)
            x_ac_pcm = x_ac + pcm
            sm_raw = -x_ac / 0.18
            sm_p = 0.0 if cm_a >= 0.0 else (0.0 if sm_raw < 0.0 else (1.0 if sm_raw > 1.0 else sm_raw))
            cm_pl_c = -0.35 * sm_p
            half_rho_s, half_b, half_c = 0.5 * rho * s_ref, 0.5 * b_ref, 0.5 * c_ref
            im00, im01, im02, im10, im11, im12, im20, im21, im22 = float(Im[0, 0]), float(Im[0, 1]), float(Im[0, 2]), float(Im[1, 0]), float(Im[1, 1]), float(Im[1, 2]), float(Im[2, 0]), float(Im[2, 1]), float(Im[2, 2])
            ii00, ii01, ii02, ii10, ii11, ii12, ii20, ii21, ii22 = float(Ii[0, 0]), float(Ii[0, 1]), float(Ii[0, 2]), float(Ii[1, 0]), float(Ii[1, 1]), float(Ii[1, 2]), float(Ii[2, 0]), float(Ii[2, 1]), float(Ii[2, 2])
            lp_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cl_p) * fabs(ii00)
            lq_c = 0.25 * rho * s_ref * c_ref * c_ref * (fabs(cm_q) + fabs(cm_ad)) * fabs(ii22)
            lr_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cn_r) * fabs(ii11)
            wp_c = half_rho_s * c_ref * fabs(cm_a) * fabs(ii22)
            wy_c = half_rho_s * b_ref * fabs(cn_b) * fabs(ii11)
            lv_c = half_rho_s * ((float("nan") if isnan(cl_a) else (fabs(cl_a) if fabs(cl_a) > 2.0 else 2.0)) + cd0 + 2.0) * inv_m
            stiff_k = (
                (float("nan") if (isnan(lp_c) or isnan(lq_c) or isnan(lr_c) or isnan(lv_c) or isnan(wp_c) or isnan(wy_c)) else float("inf"))
                if not isfinite(lp_c * 0.0 + lq_c * 0.0 + lr_c * 0.0 + lv_c * 0.0 + wp_c * 0.0 + wy_c * 0.0)
                else max(lp_c, lq_c, lr_c, lv_c, sqrt(wp_c), sqrt(wy_c)) * dt
            )
            y0i = y0_np[i]
            px, py, pz, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r = float(y0i[0]), float(y0i[1]), float(y0i[2]), float(y0i[3]), float(y0i[4]), float(y0i[5]), float(y0i[6]), float(y0i[7]), float(y0i[8]), float(y0i[9]), float(y0i[10]), float(y0i[11]), float(y0i[12])
            bwx, bwy, bwz, g_amp = float(winds[i][0]), float(winds[i][1]), float(winds[i][2]), float(gusts[i])
            gs1_y, gs1_z, gs2_y, gs2_z = float(gs1_np[i, 1]), float(gs1_np[i, 2]), float(gs2_np[i, 1]), float(gs2_np[i, 2])
            gx, gy, gz, rg_s = float(gst_np[i, 0]), float(gst_np[i, 1]), float(gst_np[i, 2]), float(rg_np[i])
            flight_t, max_alt, max_roll, steady_s, steady_ld, skim_s, tot_s, landed, crashed, diverged = 0.0, float(alts[i]), fabs(float(rolls[i])), 0, 0.0, 0, 0, False, False, False

            def _d(svx: float, svy: float, svz: float, sqw: float, sqx: float, sqy: float, sqz: float, sp: float, sq: float, sr: float, wx: float, wy: float, wz: float, rg: float) -> Tuple[float, ...]:
                qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz)
                inv_qn = 1.0 / (1.0e-12 if qn < 1.0e-12 else qn)
                nw, nx, ny, nz = sqw * inv_qn, sqx * inv_qn, sqy * inv_qn, sqz * inv_qn
                r00, r01, r02 = 1.0 - 2.0 * (ny * ny + nz * nz), 2.0 * (nx * ny - nw * nz), 2.0 * (nx * nz + nw * ny)
                r10, r11, r12 = 2.0 * (nx * ny + nw * nz), 1.0 - 2.0 * (nx * nx + nz * nz), 2.0 * (ny * nz - nw * nx)
                r20, r21, r22 = 2.0 * (nx * nz - nw * ny), 2.0 * (ny * nz + nw * nx), 1.0 - 2.0 * (nx * nx + ny * ny)
                vax, vay, vaz = svx - wx, svy - wy, svz - wz
                vx = r00 * vax + r10 * vay + r20 * vaz
                vy = r01 * vax + r11 * vay + r21 * vaz
                vz = r02 * vax + r12 * vay + r22 * vaz
                vxy2 = vx * vx + vy * vy
                spd = sqrt(vxy2 + vz * vz)
                mov = spd >= 0.15
                s_spd = spd if mov else 1.0
                inv_s = 1.0 / s_spd
                vx_s = vx if (fabs(vx) > 1e-6 or fabs(vy) > 1e-6) else 1e-6
                alpha = atan2(-vy, vx_s)
                b_arg = vz * inv_s
                beta = asin(-0.999 if b_arg < -0.999 else (0.999 if b_arg > 0.999 else b_arg))
                sa, ca = sin(alpha), cos(alpha)
                v_r = ref_v / (1.5 if s_spd < 1.5 else s_spd)
                re_r = v_r ** cd0_e
                s_e = 0.70 if re_r < 0.70 else (1.85 if re_r > 1.85 else re_r)
                if has_cd0_c:
                    s_l = sqrt(v_r)
                    s_l = 0.70 if s_l < 0.70 else (1.85 if s_l > 1.85 else s_l)
                    cd0_d = cd0_l * s_l + cd0_rf * s_e + cd0_co
                    if cd0_d < 0.008:
                        cd0_d = 0.008
                else:
                    cd0_d = cd0 * s_e
                if f_inv_v2 > 0.0:
                    fq_s = (1.5 if (spd * spd * f_inv_v2) > 1.5 else (spd * spd * f_inv_v2)) if mov else 0.0
                    cd0_d += fq_s * f_cd0_d
                    ind_k_e = ind_k + fq_s * f_indk_d
                    cl_b_raw = cl_b + fq_s * f_clb_d
                    cl_b_e = -0.60 if cl_b_raw < -0.60 else (0.20 if cl_b_raw > 0.20 else cl_b_raw)
                else:
                    ind_k_e = ind_k
                    cl_b_e = cl_b
                ts = (fabs(alpha) - a_st) * inv_st
                # Inlined attached/post-stall blend preserving cl_max=NaN propagation & ISS-304/ISS-602 parity
                if not cl_mx_nan and ts >= 1.0 and isfinite(alpha):
                    cl = cl_pl_2 * sa * ca * fabs(ca)
                    cd_t = cd0_d + 2.0 * sa * sa
                    cm_st = cm_pl_c * sa
                else:
                    cl_lin = cl0 + cl_a * alpha
                    if cl_mx_nan:
                        cl_lin_eff = float("nan")
                        cl_a_ = float("nan")
                    else:
                        cl_lin_eff = neg_cl_cap if cl_lin < neg_cl_cap else (cl_cap if cl_lin > cl_cap else cl_lin)
                        cl_sum = cl_lin_eff + pkv * (sa * sa) * fabs(ca) * (1.0 if alpha >= 0.0 else -1.0)
                        cl_a_ = neg_cl_cap if cl_sum < neg_cl_cap else (cl_cap if cl_sum > cl_cap else cl_sum)
                    cl_v = cl_a_ - cl_lin_eff
                    cd_v = 0.0 if cl_v == 0.0 else fabs(cl_v * tan(-1.2 if alpha < -1.2 else (1.2 if alpha > 1.2 else alpha)))
                    cd_a_ = cd0_d + ind_k_e * (cl_lin_eff * cl_lin_eff) + cd_v
                    cm_a_ = cm0 + cm_a * alpha + x_ac_pcm * cl_v
                    if ts <= 0.0:
                        cl, cd_t, cm_st = cl_a_, cd_a_, cm_a_
                    else:
                        ws = ts * ts * (3.0 - 2.0 * ts)
                        omw = 1.0 - ws
                        cl = omw * cl_a_ + ws * (cl_pl_2 * sa * ca * fabs(ca))
                        cd_t = omw * cd_a_ + ws * (cd0_d + 2.0 * sa * sa)
                        cm_st = omw * cm_a_ + ws * (cm_pl_c * sa)
                cd = cd0_d if cd_t < cd0_d else cd_t
                if cd < 0.01:
                    cd = 0.01
                q_s = half_rho_s * spd * spd if mov else 0.0
                vhx, vhy, vhz = vx * inv_s, vy * inv_s, vz * inv_s
                vxy = sqrt(vxy2)
                if vxy > 1e-6:
                    inv_vxy = 1.0 / vxy
                    lx, ly = -vy * inv_vxy, vx * inv_vxy
                    sx, sy, sz = -vhz * ly, vhz * lx, vhx * ly - vhy * lx
                    sn = sqrt(sx * sx + sy * sy + sz * sz)
                    inv_sn = 1.0 / (1e-9 if sn < 1e-9 else sn)
                else:
                    lx, ly, sx, sy, sz, inv_sn = 0.0, 1.0, 0.0, 0.0, 1.0, 1.0
                cy_s = cy_b * beta * inv_sn
                fbx = q_s * (-cd * vhx + cl * lx + cy_s * sx)
                fby = q_s * (-cd * vhy + cl * ly + cy_s * sy)
                fbz = q_s * (-cd * vhz + cy_s * sz)
                ma_s = (1.0 / inv_my - m_i) if self.enable_added_mass else 0.0
                fbx_e = (fbx + ma_s * sr * vy) if self.enable_added_mass else fbx
                fby_e = (fby + ma_s * (sr * vx - sp * vz)) if self.enable_added_mass else fby
                fbz_e = (fbz - ma_s * sp * vy) if self.enable_added_mass else fbz
                p_hat, y_hat, pt_hat = (sp + rg) * half_b * inv_s, sq * half_b * inv_s, sr * half_c * inv_s
                if mov:
                    ad_r = (-vx * (fby_e * inv_my - m_over_my * r11 * g + sp * vz - sr * vx) + vy * (fbx_e * inv_m - r10 * g + sr * vy - sq * vz)) / (0.25 if vxy2 < 0.25 else vxy2)
                    ad_c = (-25.0 if ad_r < -25.0 else (25.0 if ad_r > 25.0 else ad_r)) * half_c * inv_s
                else:
                    ad_c = 0.0
                # Single H = I @ omega evaluation (eliminates duplicate 3x3 matvec)
                hx = im00 * sp + im01 * sq + im02 * sr
                hy = im10 * sp + im11 * sq + im12 * sr
                hz = im20 * sp + im21 * sq + im22 * sr
                rx = q_s * b_ref * (cl_r0 + cl_b_e * beta + cl_p * p_hat - 0.25 * cl * y_hat) - (sq * hz - sr * hy)
                ry = q_s * b_ref * (cn_y0 + cn_b * beta + cn_r * y_hat + 0.125 * cl * p_hat) - (sr * hx - sp * hz)
                rz = q_s * c_ref * (cm_st + cm_q * pt_hat + cm_ad * ad_c) - (sp * hy - sq * hx)
                return (
                    svx, svy, svz,
                    (r00 * fbx_e * inv_m + r01 * fby_e * inv_my + r02 * fbz_e * inv_m + r01 * (1.0 - m_over_my) * g * r11) if self.enable_added_mass else (r00 * fbx + r01 * fby + r02 * fbz) * inv_m,
                    (r10 * fbx_e * inv_m + r11 * fby_e * inv_my + r12 * fbz_e * inv_m - g + r11 * (1.0 - m_over_my) * g * r11) if self.enable_added_mass else (r10 * fbx + r11 * fby + r12 * fbz) * inv_m - g,
                    (r20 * fbx_e * inv_m + r21 * fby_e * inv_my + r22 * fbz_e * inv_m + r21 * (1.0 - m_over_my) * g * r11) if self.enable_added_mass else (r20 * fbx + r21 * fby + r22 * fbz) * inv_m,
                    0.5 * (-nx * sp - ny * sq - nz * sr),
                    0.5 * (nw * sp + ny * sr - nz * sq),
                    0.5 * (nw * sq - nx * sr + nz * sp),
                    0.5 * (nw * sr + nx * sq - ny * sp),
                    ii00 * rx + ii01 * ry + ii02 * rz,
                    ii10 * rx + ii11 * ry + ii12 * rz,
                    ii20 * rx + ii21 * ry + ii22 * rz,
                    cl / (1e-6 if cd < 1e-6 else cd), alpha, vx,
                )

            for step_idx in range(steps):
                rg = 0.0
                if noise_list is not None:
                    ni = noise_list[step_idx][i]
                    dvx_g, dvy_g, dvz_g = vwx - bwx, vwy - bwy, vwz - bwz
                    va_g = sqrt(dvx_g * dvx_g + dvy_g * dvy_g + dvz_g * dvz_g)
                    va_gs = 1.5 if va_g < 1.5 else va_g
                    t_u = 3.0 / va_gs
                    t_vw = 1.5 / va_gs
                    du = exp(-dt / (4.0 * dt if t_u < 4.0 * dt else t_u))
                    dvw = exp(-dt / (4.0 * dt if t_vw < 4.0 * dt else t_vw))
                    s_du = sqrt(0.0 if 1.0 - du * du < 0.0 else 1.0 - du * du) * g_amp
                    s_dvw = sqrt(0.0 if 1.0 - dvw * dvw < 0.0 else 1.0 - dvw * dvw) * g_amp
                    gx = du * gx + s_du * ni[0]
                    gs1_y = dvw * gs1_y + s_dvw * ni[1]
                    gs1_z = dvw * gs1_z + s_dvw * ni[2]
                    rg_s = dvw * rg_s + s_dvw * ni[3]
                    gs2_y = dvw * gs2_y + (1.0 - dvw) * gs1_y
                    gs2_z = dvw * gs2_z + (1.0 - dvw) * gs1_z
                    rg = 0.25 * rg_s / 1.5
                    gy = d_c1 * gs1_y + d_c2 * gs2_y
                    gz = d_c1 * gs1_z + d_c2 * gs2_z
                wx, wy, wz = bwx + gx, bwy + gy, bwz + gz
                dvx_n, dvy_n, dvz_n = vwx - wx, vwy - wy, vwz - wz
                va_n = sqrt(dvx_n * dvx_n + dvy_n * dvy_n + dvz_n * dvz_n)
                l_dt = stiff_k * va_n
                n_sub = 1 if l_dt <= 1.5 else (128 if l_dt >= 192.0 else (2 if isnan(l_dt) else max(2, min(128, ceil(l_dt / 1.5)))))
                sdt, h, c6, ld1, alpha1, vx1, px0, pz0 = dt / float(n_sub), 0.5 * dt / float(n_sub), dt / (6.0 * float(n_sub)), 0.0, 0.0, 0.0, px, pz
                for sub_idx in range(n_sub):
                    k1 = _d(vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg)
                    k2 = _d(vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5], qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9], p + h * k1[10], q + h * k1[11], r + h * k1[12], wx, wy, wz, rg)
                    k3 = _d(vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5], qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9], p + h * k2[10], q + h * k2[11], r + h * k2[12], wx, wy, wz, rg)
                    k4 = _d(vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5], qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9], p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12], wx, wy, wz, rg)
                    if sub_idx == 0:
                        ld1, alpha1, vx1 = k1[13], k1[14], k1[15]
                    px += c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                    py += c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                    pz += c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
                    vwx += c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
                    vwy += c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
                    vwz += c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
                    qw += c6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])
                    qx += c6 * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7])
                    qy += c6 * (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8])
                    qz += c6 * (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9])
                    p += c6 * (k1[10] + 2.0 * k2[10] + 2.0 * k3[10] + k4[10])
                    q += c6 * (k1[11] + 2.0 * k2[11] + 2.0 * k3[11] + k4[11])
                    r += c6 * (k1[12] + 2.0 * k2[12] + 2.0 * k3[12] + k4[12])
                    qn2 = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                    inv_qn2 = 1.0 / (1.0e-12 if qn2 < 1.0e-12 else qn2)
                    qw, qx, qy, qz = qw * inv_qn2, qx * inv_qn2, qy * inv_qn2, qz * inv_qn2
                if not (
                    isfinite(px) and isfinite(py) and isfinite(pz)
                    and isfinite(vwx) and isfinite(vwy) and isfinite(vwz)
                    and isfinite(qw) and isfinite(qx) and isfinite(qy) and isfinite(qz)
                    and isfinite(p) and isfinite(q) and isfinite(r)
                ) or (vn := sqrt(vwx * vwx + vwy * vwy + vwz * vwz)) > 80.0 or sqrt(p * p + q * q + r * r) > 90.0:
                    diverged, px, pz = True, px0, pz0
                    break
                flight_t, tot_s, max_alt, r10s, r11s, r12s = flight_t + dt, tot_s + 1, (py if py > max_alt else max_alt), 2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)
                r_deg, p_deg = fabs(atan2(-r12s, r11s)) * deg_per_rad, fabs(asin(-1.0 if r10s < -1.0 else (1.0 if r10s > 1.0 else r10s))) * deg_per_rad
                max_roll, skim_s, steady_s, steady_ld = (r_deg if r_deg > max_roll else max_roll), skim_s + (1 if py < 0.15 else 0), steady_s + (1 if (is_st := fabs(alpha1) * deg_per_rad < 15.0 and r_deg < 35.0 and p_deg < 35.0 and vx1 > 1.0) else 0), steady_ld + ((0.0 if ld1 < 0.0 else (25.0 if ld1 > 25.0 else ld1)) if is_st else 0.0)
                if py <= 0.0:
                    crashed, landed, py = (vn > 20.0 or p_deg > 45.0 or r_deg > 85.0 or vwy < -4.0), not (vn > 20.0 or p_deg > 45.0 or r_deg > 85.0 or vwy < -4.0), 0.0
                    break
            summaries.append(FlightSummary(flight_time_s=flight_t, distance_m=math.hypot(px, pz), max_altitude_m=max_alt, max_ld_ratio=(steady_ld / steady_s if steady_s > 0 else 0.0), steady_glide_fraction=steady_s / float(tot_s or 1), stability=(max(0.0, min(1.0, _rs)) if isfinite(_rs := 0.5 * float(sm_norm[i]) + 0.3 * (steady_s / float(tot_s or 1)) + 0.2 * max(0.0, 1.0 - max_roll / 90.0)) else 0.0), max_abs_roll_deg=max_roll, ground_skim_fraction=skim_s / float(tot_s or 1), landed=landed, crashed=crashed, diverged=diverged, status=("diverged" if diverged else ("crashed" if crashed else ("landed" if landed else "timeout")))))
        return summaries

    def simulate(
        self,
        polar: VLMPolar,
        mass_kg: float,
        launch_speed_mps: float,
        launch_pitch_deg: float = 0.0,
        launch_roll_deg: float = 0.0,
        launch_yaw_deg: float = 0.0,
        launch_altitude_m: float = 1.5,
        duration_s: float = 6.0,
        dt: float = 0.002,
        wind_mps: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        gust_intensity: float = 0.0,
        seed: int = 42,
        inertia_kg_m2: Optional[Tuple[float, float, float]] = None,
        inertia_products_kg_m2: Optional[Tuple[float, float, float]] = None,
        dynamic_flex_param: Optional[Tuple[float, float, float, float]] = None,
    ) -> FlightSummary:
        """Single-trajectory wrapper delegating to vectorized ``simulate_batch``."""
        return self.simulate_batch(
            polars=[polar],
            masses_kg=[mass_kg],
            launch_speeds_mps=[launch_speed_mps],
            launch_pitches_deg=[launch_pitch_deg],
            launch_rolls_deg=[launch_roll_deg],
            launch_yaws_deg=[launch_yaw_deg],
            launch_altitudes_m=[launch_altitude_m],
            duration_s=duration_s,
            dt=dt,
            winds_mps=[wind_mps],
            gust_intensities=[gust_intensity],
            seeds=[seed],
            inertias_kg_m2=[inertia_kg_m2] if inertia_kg_m2 is not None else None,
            inertia_products_kg_m2=[inertia_products_kg_m2] if inertia_products_kg_m2 is not None else None,
            dynamic_flex_params=[dynamic_flex_param] if dynamic_flex_param is not None else None,
        )[0]


def trace_6dof_trajectory(
    polar: VLMPolar,
    mass_kg: float,
    launch_speed_mps: float,
    launch_pitch_deg: float,
    launch_altitude_m: float,
    inertia_kg_m2: Tuple[float, float, float],
    inertia_products_kg_m2: Optional[Tuple[float, float, float]] = None,
    duration_s: float = 6.0,
    dt: float = 0.002,
    enable_added_mass: bool = False,
    dynamic_flex_param: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact scalar RK4 6DoF trajectory tracer matching LightweightFlight6DoF."""
    sim = LightweightFlight6DoF(device="cpu", enable_added_mass=enable_added_mass)
    sqrt, sin, cos, tan, atan2, asin, fabs, ceil = (
        math.sqrt, math.sin, math.cos, math.tan, math.atan2, math.asin,
        math.fabs, math.ceil,
    )
    rho, g = sim.rho, sim.g
    dt = min(float(dt), 0.002)
    steps = max(1, int(math.ceil(duration_s / dt)))

    s_ref, c_ref, b_ref = float(polar.ref_area_m2), float(polar.ref_chord_m), float(polar.ref_span_m)
    ixx, iyy, izz = (max(float(v), 1e-7) for v in inertia_kg_m2)
    ixy, ixz, iyz = (0.0, 0.0, 0.0) if inertia_products_kg_m2 is None else (float(v) for v in inertia_products_kg_m2)
    Im, Ii = _safe_symmetric_inertia_inv(ixx, iyy, izz, ixy, ixz, iyz)
    m_add = 0.0
    if enable_added_mass:
        m_add, ixx_a, izz_a = compute_low_ar_added_mass_inertia(rho, s_ref, c_ref, b_ref)
        Im = Im.copy()
        Im[0, 0] += ixx_a
        Im[2, 2] += izz_a
        Ii = np.linalg.inv(Im)
    im00, im01, im02 = float(Im[0, 0]), float(Im[0, 1]), float(Im[0, 2])
    im10, im11, im12 = float(Im[1, 0]), float(Im[1, 1]), float(Im[1, 2])
    im20, im21, im22 = float(Im[2, 0]), float(Im[2, 1]), float(Im[2, 2])
    ii00, ii01, ii02 = float(Ii[0, 0]), float(Ii[0, 1]), float(Ii[0, 2])
    ii10, ii11, ii12 = float(Ii[1, 0]), float(Ii[1, 1]), float(Ii[1, 2])
    ii20, ii21, ii22 = float(Ii[2, 0]), float(Ii[2, 1]), float(Ii[2, 2])

    m_eff = max(float(mass_kg), 1e-4)
    inv_m = 1.0 / m_eff
    inv_my = 1.0 / (m_eff + m_add)
    m_over_my = m_eff * inv_my
    cl0, cl_a, cd0, ind_k = float(polar.cl0), float(polar.cl_alpha), float(polar.cd0), float(polar.induced_k)
    cm0, cm_a, cl_mx = float(polar.cm0), float(polar.cm_alpha), float(polar.cl_max)
    a_st = math.radians(float(polar.stall_alpha_deg))
    cl_cap = max(0.0, cl_mx)
    neg_cl_cap = -cl_cap
    cl_pl_2 = min(1.0, max(cl_mx, 0.0) * (0.85 / 0.769800358919501)) * 2.0
    inv_st = 1.0 / max(math.radians(45.0) - a_st, 1e-6)
    pkv = float(getattr(polar, "polhamus_kv", 0.0))
    pcm = float(getattr(polar, "polhamus_cm_coeff", 0.08))
    ref_v = max(float(getattr(polar, "ref_speed_mps", 8.0)), 1.5)
    cd0_e = float(getattr(polar, "cd0_re_exp", 0.35))
    has_cd0_c, cd0_l, cd0_rf, cd0_co = _resolve_cd0_components(polar)
    cl_p = float(getattr(polar, "cl_p", -0.50))
    cm_q = float(getattr(polar, "cm_q", -0.95))
    cm_ad = float(getattr(polar, "cm_alpha_dot", -0.20))
    cn_r = float(getattr(polar, "cn_r", -0.22))
    cl_b = float(polar.cl_beta) if polar.cl_beta is not None else (-0.8 * max(math.radians(float(polar.dihedral_deg)), -0.25))
    cn_b, cy_b, cl_r0, cn_y0 = float(polar.cn_beta), float(polar.cy_beta), float(polar.cl_roll0), float(polar.cn_yaw0)
    if dynamic_flex_param is not None:
        parsed_tr_flex = _parse_dynamic_flex_param(dynamic_flex_param)
        if parsed_tr_flex is None:
            raise ValueError(f"Invalid dynamic_flex_param={dynamic_flex_param!r}")
        f_inv_v2, f_cd0_d, f_clb_d, f_indk_d = parsed_tr_flex
    else:
        f_inv_v2, f_cd0_d, f_clb_d, f_indk_d = (0.0, 0.0, 0.0, 0.0)
    x_ac = cm_a / max(cl_a, 0.2)
    x_ac_pcm = x_ac + pcm
    sm_raw = -x_ac / 0.18
    sm_p = 0.0 if cm_a >= 0.0 else max(0.0, min(1.0, sm_raw))
    cm_pl_c = -0.35 * sm_p
    half_rho_s, half_b, half_c = 0.5 * rho * s_ref, 0.5 * b_ref, 0.5 * c_ref

    lp_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cl_p) * fabs(ii00)
    lq_c = 0.25 * rho * s_ref * c_ref * c_ref * (fabs(cm_q) + fabs(cm_ad)) * fabs(ii22)
    lr_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cn_r) * fabs(ii11)
    wp_c = half_rho_s * c_ref * fabs(cm_a) * fabs(ii22)
    wy_c = half_rho_s * b_ref * fabs(cn_b) * fabs(ii11)
    lv_c = half_rho_s * (max(fabs(cl_a), 2.0) + cd0 + 2.0) * inv_m
    stiff_k = max(lp_c, lq_c, lr_c, lv_c, sqrt(wp_c), sqrt(wy_c)) * dt

    # Initial state (pitch about Z-axis)
    th = math.radians(launch_pitch_deg)
    px, py, pz = 0.0, float(launch_altitude_m), 0.0
    vwx, vwy, vwz = launch_speed_mps * cos(th), launch_speed_mps * sin(th), 0.0
    qw, qx, qy, qz = cos(0.5 * th), 0.0, 0.0, sin(0.5 * th)
    p, q, r = 0.0, 0.0, 0.0

    def _d(svx, svy, svz, sqw, sqx, sqy, sqz, sp, sq, sr):
        qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz)
        inv_qn = 1.0 / (1e-12 if qn < 1e-12 else qn)
        nw, nx, ny, nz = sqw * inv_qn, sqx * inv_qn, sqy * inv_qn, sqz * inv_qn
        r00, r01, r02 = 1.0 - 2.0 * (ny * ny + nz * nz), 2.0 * (nx * ny - nw * nz), 2.0 * (nx * nz + nw * ny)
        r10, r11, r12 = 2.0 * (nx * ny + nw * nz), 1.0 - 2.0 * (nx * nx + nz * nz), 2.0 * (ny * nz - nw * nx)
        r20, r21, r22 = 2.0 * (nx * nz - nw * ny), 2.0 * (ny * nz + nw * nx), 1.0 - 2.0 * (nx * nx + ny * ny)
        vx = r00 * svx + r10 * svy + r20 * svz
        vy = r01 * svx + r11 * svy + r21 * svz
        vz = r02 * svx + r12 * svy + r22 * svz
        vxy2 = vx * vx + vy * vy
        spd = sqrt(vxy2 + vz * vz)
        mov = spd >= 0.15
        s_spd = spd if mov else 1.0
        inv_s = 1.0 / s_spd
        vx_s = vx if (fabs(vx) > 1e-6 or fabs(vy) > 1e-6) else 1e-6
        alpha = atan2(-vy, vx_s)
        b_arg = vz * inv_s
        beta = asin(-0.999 if b_arg < -0.999 else (0.999 if b_arg > 0.999 else b_arg))
        sa, ca = sin(alpha), cos(alpha)
        v_r = ref_v / (1.5 if s_spd < 1.5 else s_spd)
        re_r = v_r ** cd0_e
        s_e = max(0.70, min(1.85, re_r))
        if has_cd0_c:
            s_l = max(0.70, min(1.85, sqrt(v_r)))
            cd0_d = max(0.008, cd0_l * s_l + cd0_rf * s_e + cd0_co)
        else:
            cd0_d = cd0 * s_e
        if f_inv_v2 > 0.0:
            fq_t = (1.5 if (spd * spd * f_inv_v2) > 1.5 else (spd * spd * f_inv_v2)) if mov else 0.0
            cd0_d += fq_t * f_cd0_d
            ind_k_e = ind_k + fq_t * f_indk_d
            cl_b_e = max(-0.60, min(0.20, cl_b + fq_t * f_clb_d))
        else:
            ind_k_e = ind_k
            cl_b_e = cl_b
        ts = (fabs(alpha) - a_st) * inv_st
        if ts >= 1.0:
            cl = cl_pl_2 * sa * ca * fabs(ca)
            cd_t = cd0_d + 2.0 * sa * sa
            cm_st = cm_pl_c * sa
        else:
            cl_lin = cl0 + cl_a * alpha
            cl_lin_eff = max(neg_cl_cap, min(cl_cap, cl_lin))
            cl_sum = cl_lin_eff + pkv * (sa * sa) * fabs(ca) * (1.0 if alpha >= 0.0 else -1.0)
            cl_a_ = max(neg_cl_cap, min(cl_cap, cl_sum))
            cl_v = cl_a_ - cl_lin_eff
            cd_v = 0.0 if cl_v == 0.0 else fabs(cl_v * tan(max(-1.2, min(1.2, alpha))))
            cd_a_ = cd0_d + ind_k_e * (cl_lin_eff * cl_lin_eff) + cd_v
            cm_a_ = cm0 + cm_a * alpha + x_ac_pcm * cl_v
            if ts <= 0.0:
                cl, cd_t, cm_st = cl_a_, cd_a_, cm_a_
            else:
                ws = ts * ts * (3.0 - 2.0 * ts)
                omw = 1.0 - ws
                cl = omw * cl_a_ + ws * (cl_pl_2 * sa * ca * fabs(ca))
                cd_t = omw * cd_a_ + ws * (cd0_d + 2.0 * sa * sa)
                cm_st = omw * cm_a_ + ws * (cm_pl_c * sa)
        cd = max(0.01, max(cd0_d, cd_t))
        q_s = half_rho_s * spd * spd if mov else 0.0
        vhx, vhy, vhz = vx * inv_s, vy * inv_s, vz * inv_s
        vxy = sqrt(vxy2)
        if vxy > 1e-6:
            inv_vxy = 1.0 / vxy
            lx, ly = -vy * inv_vxy, vx * inv_vxy
            sx, sy, sz = -vhz * ly, vhz * lx, vhx * ly - vhy * lx
            sn = sqrt(sx * sx + sy * sy + sz * sz)
            inv_sn = 1.0 / (1e-9 if sn < 1e-9 else sn)
        else:
            lx, ly, sx, sy, sz, inv_sn = 0.0, 1.0, 0.0, 0.0, 1.0, 1.0
        cy_s = cy_b * beta * inv_sn
        fbx = q_s * (-cd * vhx + cl * lx + cy_s * sx)
        fby = q_s * (-cd * vhy + cl * ly + cy_s * sy)
        fbz = q_s * (-cd * vhz + cy_s * sz)
        fbx_e = (fbx + m_add * sr * vy) if enable_added_mass else fbx
        fby_e = (fby + m_add * (sr * vx - sp * vz)) if enable_added_mass else fby
        fbz_e = (fbz - m_add * sp * vy) if enable_added_mass else fbz
        p_hat, y_hat, pt_hat = sp * half_b * inv_s, sq * half_b * inv_s, sr * half_c * inv_s
        if mov:
            ad_r = (-vx * (fby_e * inv_my - m_over_my * r11 * g + sp * vz - sr * vx) + vy * (fbx_e * inv_m - r10 * g + sr * vy - sq * vz)) / max(0.25, vxy2)
            ad_c = max(-25.0, min(25.0, ad_r)) * half_c * inv_s
        else:
            ad_c = 0.0
        hx = im00 * sp + im01 * sq + im02 * sr
        hy = im10 * sp + im11 * sq + im12 * sr
        hz = im20 * sp + im21 * sq + im22 * sr
        rx = q_s * b_ref * (cl_r0 + cl_b_e * beta + cl_p * p_hat - 0.25 * cl * y_hat) - (sq * hz - sr * hy)
        ry = q_s * b_ref * (cn_y0 + cn_b * beta + cn_r * y_hat + 0.125 * cl * p_hat) - (sr * hx - sp * hz)
        rz = q_s * c_ref * (cm_st + cm_q * pt_hat + cm_ad * ad_c) - (sp * hy - sq * hx)
        return (
            svx, svy, svz,
            (r00 * fbx_e * inv_m + r01 * fby_e * inv_my + r02 * fbz_e * inv_m + r01 * (1.0 - m_over_my) * g * r11) if enable_added_mass else (r00 * fbx + r01 * fby + r02 * fbz) * inv_m,
            (r10 * fbx_e * inv_m + r11 * fby_e * inv_my + r12 * fbz_e * inv_m - g + r11 * (1.0 - m_over_my) * g * r11) if enable_added_mass else (r10 * fbx + r11 * fby + r12 * fbz) * inv_m - g,
            (r20 * fbx_e * inv_m + r21 * fby_e * inv_my + r22 * fbz_e * inv_m + r21 * (1.0 - m_over_my) * g * r11) if enable_added_mass else (r20 * fbx + r21 * fby + r22 * fbz) * inv_m,
            0.5 * (-nx * sp - ny * sq - nz * sr),
            0.5 * (nw * sp + ny * sr - nz * sq),
            0.5 * (nw * sq - nx * sr + nz * sp),
            0.5 * (nw * sr + nx * sq - ny * sp),
            ii00 * rx + ii01 * ry + ii02 * rz,
            ii10 * rx + ii11 * ry + ii12 * rz,
            ii20 * rx + ii21 * ry + ii22 * rz,
        )

    xs, ys = [0.0], [py]
    t_now = 0.0
    for _ in range(steps):
        va_n = sqrt(vwx * vwx + vwy * vwy + vwz * vwz)
        l_dt = stiff_k * va_n
        if math.isnan(l_dt):
            break
        n_sub = 1 if l_dt <= 1.5 else (128 if l_dt >= 192.0 else max(2, min(128, ceil(l_dt / 1.5))))
        sdt, h, c6 = dt / float(n_sub), 0.5 * dt / float(n_sub), dt / (6.0 * float(n_sub))
        for _ in range(n_sub):
            k1 = _d(vwx, vwy, vwz, qw, qx, qy, qz, p, q, r)
            k2 = _d(vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5], qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9], p + h * k1[10], q + h * k1[11], r + h * k1[12])
            k3 = _d(vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5], qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9], p + h * k2[10], q + h * k2[11], r + h * k2[12])
            k4 = _d(vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5], qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9], p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12])
            px += c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            py += c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            pz += c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            vwx += c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            vwy += c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
            vwz += c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
            qw += c6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])
            qx += c6 * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7])
            qy += c6 * (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8])
            qz += c6 * (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9])
            p += c6 * (k1[10] + 2.0 * k2[10] + 2.0 * k3[10] + k4[10])
            q += c6 * (k1[11] + 2.0 * k2[11] + 2.0 * k3[11] + k4[11])
            r += c6 * (k1[12] + 2.0 * k2[12] + 2.0 * k3[12] + k4[12])
            qn2 = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            inv_qn2 = 1.0 / (1e-12 if qn2 < 1e-12 else qn2)
            qw, qx, qy, qz = qw * inv_qn2, qx * inv_qn2, qy * inv_qn2, qz * inv_qn2
        if (
            not math.isfinite(px + py + pz + vwx + vwy + vwz + qw + qx + qy + qz + p + q + r)
            or (vwx * vwx + vwy * vwy + vwz * vwz) > 6400.0
            or (p * p + q * q + r * r) > 8100.0
        ):
            break
        t_now += dt
        if py <= 0.0:
            xs.append(math.hypot(px, pz))
            ys.append(0.0)
            break
        xs.append(math.hypot(px, pz))
        ys.append(py)
    return np.asarray(xs), np.asarray(ys), t_now
