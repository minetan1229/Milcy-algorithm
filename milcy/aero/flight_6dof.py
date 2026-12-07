"""Minimal, translationally energy-passive 6-DoF RK4 flight integrator driven by VLM polars.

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

from milcy.aero._rk4_native import get_c99_rk4_kernel
from milcy.aero.aero_model import evaluate_attached_aero
from milcy.aero.backend import ComputeBackend, resolve_backend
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
    vals = (ixx, iyy, izz, ixy, ixz, iyz)
    if any(not math.isfinite(float(v)) for v in vals) or ixx <= 0.0 or iyy <= 0.0 or izz <= 0.0:
        ident = np.eye(3, dtype=np.float64)
        return ident, ident
    mat = np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
        dtype=np.float64,
    )
    try:
        eigvals = np.linalg.eigvalsh(mat)
        min_eig = float(np.min(eigvals))
    except np.linalg.LinAlgError:
        min_eig = -1.0
    if not math.isfinite(min_eig) or min_eig <= 1.0e-12:
        # Attenuate off-diagonals while preserving positive diagonal inertia
        scale = 0.5
        while scale > 1.0e-3:
            trial = np.array(
                [[ixx, ixy * scale, ixz * scale], [ixy * scale, iyy, iyz * scale], [ixz * scale, iyz * scale, izz]],
                dtype=np.float64,
            )
            try:
                if float(np.min(np.linalg.eigvalsh(trial))) > 1.0e-12:
                    mat = trial
                    break
            except np.linalg.LinAlgError:
                pass
            scale *= 0.5
        else:
            mat = np.diag([ixx, iyy, izz]).astype(np.float64)
    try:
        return mat, np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        diag = np.diag([max(ixx, 1.0e-9), max(iyy, 1.0e-9), max(izz, 1.0e-9)]).astype(np.float64)
        return diag, np.linalg.inv(diag)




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


def _compute_n_sub_vectorized(xp: Any, lam_dt: Any) -> Any:
    """Compute RK4 sub-step counts matching CPU scalar path without NaN/inf int64 casts."""
    finite_mid = xp.where(xp.isfinite(lam_dt), xp.clip(lam_dt, 0.0, 192.0), 3.0)
    n_mid = xp.minimum(128, xp.maximum(2, xp.ceil(finite_mid / 1.5).astype(xp.int64)))
    return xp.where(
        lam_dt <= 1.5,
        1,
        xp.where(lam_dt >= 192.0, 128, xp.where(xp.isnan(lam_dt), 2, n_mid)),
    )


class LightweightFlight6DoF:
    """Vectorized, translationally energy-passive 6-DoF RK4 trajectory integrator (CPU NumPy / CUDA CuPy)."""

    _SCALAR_FASTPATH_MAX_BATCH: int = 64

    def __init__(self, rho: float = 1.225, gravity: float = 9.80665, device: str = "auto") -> None:
        self.rho = float(rho)
        self.g = float(gravity)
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
    ) -> List[FlightSummary]:
        """Integrate B 6-DoF flights simultaneously as (B, 13) quaternion tensors on CPU or CUDA GPU."""
        B = len(polars)
        if B == 0:
            return []

        if isinstance(dt, bool) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt!r}")
        if isinstance(duration_s, bool) or not math.isfinite(float(duration_s)) or float(duration_s) < 0.0:
            raise ValueError(f"duration_s must be finite and >= 0, got {duration_s!r}")

        xp = self.backend.xp
        dt = min(float(dt), 0.002)
        steps = int(math.ceil(float(duration_s) / dt))

        init_invalid_np = np.zeros(B, dtype=bool)
        safe_masses_np = np.empty(B, dtype=np.float64)
        for i, m_raw in enumerate(masses_kg):
            if isinstance(m_raw, bool) or not math.isfinite(float(m_raw)) or float(m_raw) <= 0.0:
                init_invalid_np[i] = True
                safe_masses_np[i] = 1.0e-4
            else:
                safe_masses_np[i] = max(float(m_raw), 1.0e-4)
        m = xp.asarray(safe_masses_np, dtype=xp.float64)
        s_ref = xp.asarray([p.ref_area_m2 for p in polars], dtype=xp.float64)
        c_ref = xp.asarray([p.ref_chord_m for p in polars], dtype=xp.float64)
        b_ref = xp.asarray([p.ref_span_m for p in polars], dtype=xp.float64)

        cl0 = xp.asarray([p.cl0 for p in polars], dtype=xp.float64)
        cl_alpha = xp.asarray([p.cl_alpha for p in polars], dtype=xp.float64)
        cm0 = xp.asarray([p.cm0 for p in polars], dtype=xp.float64)
        cm_alpha = xp.asarray([p.cm_alpha for p in polars], dtype=xp.float64)
        cd0 = xp.asarray([p.cd0 for p in polars], dtype=xp.float64)
        induced_k = xp.asarray([p.induced_k for p in polars], dtype=xp.float64)
        cl_max_raw = xp.asarray([p.cl_max for p in polars], dtype=xp.float64)
        cl_max = xp.where(xp.isnan(cl_max_raw), cl_max_raw, xp.maximum(cl_max_raw, 0.0))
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
        has_split_cd0 = xp.asarray(
            [
                getattr(p, "cd0_friction_ref", None) is not None
                and getattr(p, "cd0_form_ref", None) is not None
                for p in polars
            ],
            dtype=bool,
        )
        cd0_fric_arr = xp.asarray(
            [float(getattr(p, "cd0_friction_ref", 0.0) or 0.0) for p in polars], dtype=xp.float64
        )
        cd0_form_arr = xp.asarray(
            [float(getattr(p, "cd0_form_ref", 0.0) or 0.0) for p in polars], dtype=xp.float64
        )
        split_sum_arr = cd0_fric_arr + cd0_form_arr
        has_split_cd0 = has_split_cd0 & (split_sum_arr > 1.0e-9)
        split_scale_arr = xp.where(has_split_cd0, cd0 / xp.maximum(split_sum_arr, 1.0e-9), 1.0)
        cd0_fric_arr = cd0_fric_arr * split_scale_arr
        cd0_form_arr = cd0_form_arr * split_scale_arr
        ar_arr = xp.maximum((b_ref * b_ref) / xp.maximum(s_ref, 1.0e-6), 0.2)
        cn90_arr = xp.minimum(1.98, 1.05 + 0.12 * ar_arr)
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
        inv_i_norm_np = np.zeros(B, dtype=np.float64)
        for i in range(B):
            inert_i = inertias_kg_m2[i] if inertias_kg_m2 is not None else None
            if inert_i is not None:
                raw_diag = (inert_i[0], inert_i[1], inert_i[2])
                if any(isinstance(v, bool) or not math.isfinite(float(v)) or float(v) <= 0.0 for v in raw_diag):
                    init_invalid_np[i] = True
                    ixx_i, iyy_i, izz_i = float(ixx_def[i]), float(iyy_def[i]), float(izz_def[i])
                else:
                    ixx_i = max(float(raw_diag[0]), 1.0e-9)
                    iyy_i = max(float(raw_diag[1]), 1.0e-9)
                    izz_i = max(float(raw_diag[2]), 1.0e-9)
            else:
                ixx_i, iyy_i, izz_i = float(ixx_def[i]), float(iyy_def[i]), float(izz_def[i])

            prod_i = inertia_products_kg_m2[i] if inertia_products_kg_m2 is not None else None
            if prod_i is not None:
                raw_prod = (prod_i[0], prod_i[1], prod_i[2])
                if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in raw_prod):
                    init_invalid_np[i] = True
                    ixy_i = ixz_i = iyz_i = 0.0
                else:
                    ixy_i, ixz_i, iyz_i = float(raw_prod[0]), float(raw_prod[1]), float(raw_prod[2])
            else:
                ixy_i = ixz_i = iyz_i = 0.0

            if not (math.isfinite(ixx_i) and math.isfinite(iyy_i) and math.isfinite(izz_i) and ixx_i > 0.0 and iyy_i > 0.0 and izz_i > 0.0):
                init_invalid_np[i] = True
                ixx_i = iyy_i = izz_i = 1.0e-5
                ixy_i = ixz_i = iyz_i = 0.0
            I_mat_np[i], I_inv_np[i] = _safe_symmetric_inertia_inv(ixx_i, iyy_i, izz_i, ixy_i, ixz_i, iyz_i)
            inv_i_norm_np[i] = float(np.max(np.sum(np.abs(I_inv_np[i]), axis=1)))

        I_mat = xp.asarray(I_mat_np, dtype=xp.float64)
        I_inv = xp.asarray(I_inv_np, dtype=xp.float64)
        inv_i_norm = xp.asarray(inv_i_norm_np, dtype=xp.float64)

        pitches = launch_pitches_deg if launch_pitches_deg is not None else [0.0] * B
        rolls = launch_rolls_deg if launch_rolls_deg is not None else [0.0] * B
        yaws = launch_yaws_deg if launch_yaws_deg is not None else [0.0] * B
        alts = launch_altitudes_m if launch_altitudes_m is not None else [1.5] * B
        winds = winds_mps if winds_mps is not None else [(0.0, 0.0, 0.0)] * B
        gusts = gust_intensities if gust_intensities is not None else [0.0] * B
        seed_list = seeds if seeds is not None else [42 + i for i in range(B)]

        # Initial (B, 13) state: [x, y, z, vx, vy, vz, qw, qx, qy, qz, p, q, r]
        y0_np = np.zeros((B, 13), dtype=np.float64)
        safe_gusts_np = np.zeros(B, dtype=np.float64)
        for i in range(B):
            r_raw, p_raw, y_raw = float(rolls[i]), float(pitches[i]), float(yaws[i])
            alt_raw, spd_raw = float(alts[i]), float(launch_speeds_mps[i])
            g_raw = gusts[i]
            if isinstance(g_raw, bool) or not math.isfinite(float(g_raw)) or float(g_raw) < 0.0:
                init_invalid_np[i] = True
                safe_gusts_np[i] = 0.0
            else:
                safe_gusts_np[i] = float(g_raw)
            if not (math.isfinite(r_raw) and math.isfinite(p_raw) and math.isfinite(y_raw) and math.isfinite(alt_raw) and math.isfinite(spd_raw)):
                init_invalid_np[i] = True
                y0_np[i, 6:10] = [1.0, 0.0, 0.0, 0.0]
            else:
                phi0 = math.radians(r_raw)
                th0 = math.radians(p_raw)
                psi0 = math.radians(y_raw)
                r0 = _rotation_body_to_world(phi0, th0, psi0)
                q0 = _quat_from_euler(phi0, th0, psi0)
                y0_np[i, 0:3] = [0.0, alt_raw, 0.0]
                y0_np[i, 3:6] = r0 @ np.array([spd_raw, 0.0, 0.0])
                y0_np[i, 6:10] = q0

        y = xp.asarray(y0_np, dtype=xp.float64)
        base_wind = xp.asarray(winds, dtype=xp.float64)
        gust_amp = xp.asarray(safe_gusts_np, dtype=xp.float64)
        has_gust = bool(np.any(safe_gusts_np > 0.0))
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
            gs1_h = self.backend.to_numpy(gust_s1)
            gs2_h = self.backend.to_numpy(gust_s2)
            gst_h = self.backend.to_numpy(gust_state)
            rg_h = self.backend.to_numpy(roll_gust_state)
            noise_h = self.backend.to_numpy(noise_all) if noise_all is not None else None
            c99_lib = get_c99_rk4_kernel()
            if c99_lib is not None:
                return self._simulate_batch_c99(
                    c99_lib, B, steps, dt, polars, safe_masses_np, cl_beta_list,
                    I_mat_np, I_inv_np, inv_i_norm_np, init_invalid_np, y0_np,
                    winds, safe_gusts_np, alts, rolls, sm_norm,
                    gs1_h, gs2_h, gst_h, rg_h, noise_h,
                )
            return self._simulate_batch_cpu_scalar(
                B, steps, dt, polars, safe_masses_np, cl_beta_list,
                I_mat_np, I_inv_np, inv_i_norm_np, init_invalid_np, y0_np,
                winds, safe_gusts_np, alts, rolls, sm_norm,
                gs1_h, gs2_h, gst_h, rg_h, noise_h,
            )
        inv_stall_span, x_ac_rel, sm_post = 1.0 / xp.maximum(a_blend - a_stall, 1e-6), cm_alpha / xp.maximum(cl_alpha, 0.2), xp.where(cm_alpha < 0.0, xp.clip(-cm_alpha / xp.maximum(cl_alpha, 0.2) / 0.18, 0.0, 1.0), 0.0)
        def deriv_batch(state, wind_vec, roll_gust_rad_s):
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                return _deriv_batch_impl(state, wind_vec, roll_gust_rad_s)

        def _deriv_batch_impl(state, wind_vec, roll_gust_rad_s):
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
            beta = xp.arcsin(xp.clip(vz / safe_speed, -0.999, 0.999))

            # Polar evaluation with smooth Hoerner post-stall blend
            a_abs = xp.abs(alpha)
            t_s = xp.clip((a_abs - a_stall) * inv_stall_span, 0.0, 1.0)
            w_stall = t_s * t_s * (3.0 - 2.0 * t_s)

            sa, ca = xp.sin(alpha), xp.cos(alpha)
            # Dynamic low-Re cd0 scaling: split laminar friction (~V^-0.50) & form (~V^-cd0_re_exp) down to Re~1e4
            v_ratio_re = xp.clip(ref_speed_arr / xp.maximum(safe_speed, 0.5), 0.40, 8.0)
            cd0_split = xp.maximum(
                cd0_fric_arr * xp.sqrt(v_ratio_re) + cd0_form_arr * (v_ratio_re ** cd0_re_exp_arr),
                0.008,
            )
            cd0_legacy = cd0 * xp.clip((ref_speed_arr / xp.maximum(safe_speed, 0.5)) ** cd0_re_exp_arr, 0.70, 2.25)
            cd0_dyn = xp.where(has_split_cd0, cd0_split, cd0_legacy)
            # SSOT calibrated attached-flow aerodynamics with CG-relative vortex lever arm
            with np.errstate(invalid="ignore", over="ignore"):
                cl_att, cl_vortex, cd_att, cm_att = evaluate_attached_aero(
                    alpha=alpha, cl_lin=cl0 + cl_alpha * alpha, cm_lin=cm0 + cm_alpha * alpha,
                    cd0=cd0_dyn, induced_k=induced_k, polhamus_kv=polhamus_kv,
                    x_ac_rel=x_ac_rel, polhamus_cm_coeff=polhamus_cm_arr, cl_max=cl_max,
                    xp=xp, sin_alpha=sa, cos_alpha=ca,
                )
            cl_plate = xp.clip(cn90_arr * sa * ca * xp.abs(ca), -cl_max, cl_max)
            cl = (1.0 - w_stall) * cl_att + w_stall * cl_plate

            cd_plate = cd0_dyn + cn90_arr * (sa * sa)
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

            # Exact body-frame alpha_dot = (-vx * dv_by + vy * dv_bx) / (vx^2 + vy^2) for unsteady downwash lag
            abx = fbx / m - r10 * self.g
            aby = fby / m - r11 * self.g
            dv_bx = abx + r * vy - q * vz
            dv_by = aby + p * vz - r * vx
            vxy_sq = xp.maximum(vx * vx + vy * vy, 0.25)
            alpha_dot = xp.where(moving, xp.clip((-vx * dv_by + vy * dv_bx) / vxy_sq, -25.0, 25.0), 0.0)
            alpha_dot_hat = alpha_dot * c_ref / (2.0 * safe_speed)

            # Analytical roll-yaw cross-coupling in (+X fwd, +Y up, +Z right) body frame
            cl_r_term = -0.25 * cl * yaw_hat
            cn_p_term = 0.125 * cl * p_hat
            cm = cm_static + cm_q_arr * pitch_hat + cm_adot_arr * alpha_dot_hat
            c_roll = cl_roll0 + cl_beta * beta + cl_p_arr * p_hat + cl_r_term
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

        init_inv_xp = xp.asarray(init_invalid_np, dtype=bool)
        active = ~init_inv_xp
        flight_t = xp.zeros(B, dtype=xp.float64)
        max_alt = xp.where(init_inv_xp, 0.0, xp.asarray(alts, dtype=xp.float64))
        max_roll = xp.where(init_inv_xp, 0.0, xp.abs(xp.asarray(rolls, dtype=xp.float64)))
        steady_steps = xp.zeros(B, dtype=xp.int64)
        steady_ld_sum = xp.zeros(B, dtype=xp.float64)
        skim_steps = xp.zeros(B, dtype=xp.int64)
        total_steps = xp.zeros(B, dtype=xp.int64)
        landed = xp.zeros(B, dtype=bool)
        crashed = xp.zeros(B, dtype=bool)
        diverged = xp.array(init_inv_xp, dtype=bool)

        deg_per_rad = 180.0 / math.pi
        # Dryden spatial turbulence length scales [m] for indoor/low-altitude paper airplanes
        L_u = 3.0
        L_vw = 1.5
        zero_roll_gust = xp.zeros(B, dtype=xp.float64)

        sync_stride = 64 if self.backend.is_gpu else 1
        for step_idx in range(steps):
            if step_idx % sync_stride == 0 and not bool(xp.any(active)):
                break

            if noise_all is not None:
                v_air = xp.maximum(xp.sqrt(xp.sum((y[:, 3:6] - base_wind) ** 2, axis=1)), 1.5)
                tau_u = xp.maximum(L_u / v_air, 4.0 * dt)
                tau_vw = xp.maximum(L_vw / v_air, 4.0 * dt)
                # Longitudinal u: 1st-order Dryden filter
                dec_u = xp.exp(-dt / tau_u)
                sig_u = xp.sqrt(xp.maximum(1.0 - dec_u * dec_u, 0.0))
                gust_state[:, 0] = dec_u * gust_state[:, 0] + sig_u * gust_amp * noise_all[step_idx, :, 0]
                # Vertical & lateral (v, w): exact 2nd-order Dryden shaping filter with numerator zero
                dec_vw = xp.exp(-dt / tau_vw)
                sig_vw = xp.sqrt(xp.maximum(1.0 - dec_vw * dec_vw, 0.0))
                for ax in (1, 2):
                    gust_s1[:, ax] = dec_vw * gust_s1[:, ax] + sig_vw * gust_amp * noise_all[step_idx, :, ax]
                    gust_s2[:, ax] = dec_vw * gust_s2[:, ax] + (1.0 - dec_vw) * gust_s1[:, ax]
                    gust_state[:, ax] = dryden_c1 * gust_s1[:, ax] + dryden_c2 * gust_s2[:, ax]
                # Decorrelated spanwise roll-gust channel (isotropic turbulence: <w_g * dw_g/dz> = 0)
                roll_gust_state = dec_vw * roll_gust_state + sig_vw * gust_amp * noise_all[step_idx, :, 3]
                roll_gust = 0.25 * roll_gust_state / L_vw
            else:
                roll_gust = zero_roll_gust

            wind_now = base_wind + gust_state

            # Adaptive RK4 sub-stepping: rotational damping, translational drag stiffness, and pitch/yaw/roll natural freqs
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                v_air_now = xp.sqrt(xp.sum((y[:, 3:6] - wind_now) ** 2, axis=1))
                q_eff_v = 0.25 * self.rho * v_air_now * s_ref
                lam_v = (self.rho * s_ref * v_air_now * xp.maximum(cd0, 2.0)) / m
                lam_p = q_eff_v * (b_ref * b_ref) * xp.abs(cl_p_arr) * inv_i_norm
                lam_q = q_eff_v * (c_ref * c_ref) * (xp.abs(cm_q_arr) + xp.abs(cm_adot_arr)) * inv_i_norm
                lam_r = q_eff_v * (b_ref * b_ref) * xp.abs(cn_r_arr) * inv_i_norm
                q_dyn_now = 0.5 * self.rho * v_air_now * v_air_now * s_ref
                wn_pitch = xp.sqrt(q_dyn_now * c_ref * xp.abs(cm_alpha) * inv_i_norm)
                wn_yaw = xp.sqrt(q_dyn_now * b_ref * xp.abs(cn_beta) * inv_i_norm)
                wn_roll = xp.sqrt(q_dyn_now * b_ref * xp.abs(cl_beta) * inv_i_norm)
                lam_damp = xp.maximum(xp.maximum(lam_p, lam_q), xp.maximum(lam_r, lam_v))
                lam_osc = xp.maximum(wn_pitch, xp.maximum(wn_yaw, wn_roll))
                lam_max = xp.where(active, xp.maximum(lam_damp, lam_osc), 0.0)
            lam_dt = lam_max * dt
            n_sub_arr = _compute_n_sub_vectorized(xp, lam_dt)
            max_n_sub = int(self.backend.to_numpy(xp.max(n_sub_arr)))
            sub_dt_col = (dt / n_sub_arr.astype(xp.float64))[:, None]

            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                y_cur = y
                k1, ld1, alpha1, vx1 = deriv_batch(y_cur, wind_now, roll_gust)
                for sub_idx in range(max_n_sub):
                    if sub_idx > 0:
                        k1, _, _, _ = deriv_batch(y_cur, wind_now, roll_gust)
                    k2, _, _, _ = deriv_batch(y_cur + 0.5 * sub_dt_col * k1, wind_now, roll_gust)
                    k3, _, _, _ = deriv_batch(y_cur + 0.5 * sub_dt_col * k2, wind_now, roll_gust)
                    k4, _, _, _ = deriv_batch(y_cur + sub_dt_col * k3, wind_now, roll_gust)
                    y_step = y_cur + (sub_dt_col / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                    q_n = xp.maximum(xp.sqrt(xp.sum(y_step[:, 6:10] ** 2, axis=1, keepdims=True)), 1.0e-12)
                    y_step[:, 6:10] = y_step[:, 6:10] / q_n
                    y_cur = y_step if sub_idx == 0 else xp.where((n_sub_arr > sub_idx)[:, None], y_step, y_cur)
            y_next = y_cur

            v_norm = xp.sqrt(xp.sum(y_next[:, 3:6] ** 2, axis=1))
            w_norm = xp.sqrt(xp.sum(y_next[:, 10:13] ** 2, axis=1))
            finite_ok = xp.all(xp.isfinite(y_next), axis=1)
            bad_now = active & ((~finite_ok) | (v_norm > 80.0) | (w_norm > 90.0))
            diverged = diverged | bad_now
            still_ok = active & (~bad_now)

            px_prev = y[:, 0]
            py_prev = y[:, 1]
            pz_prev = y[:, 2]
            y = xp.where(still_ok[:, None], y_next, y)
            total_steps = xp.where(still_ok, total_steps + 1, total_steps)

            alt = y[:, 1]
            max_alt = xp.where(still_ok, xp.maximum(max_alt, alt), max_alt)

            # Extract Euler roll & pitch cleanly from unit quaternion (no gimbal singularity)
            qw_s, qx_s, qy_s, qz_s = y[:, 6], y[:, 7], y[:, 8], y[:, 9]
            r10_s = 2.0 * (qx_s * qy_s + qw_s * qz_s)
            r11_s = 1.0 - 2.0 * (qx_s * qx_s + qz_s * qz_s)
            r12_s = 2.0 * (qy_s * qz_s - qw_s * qx_s)
            roll_rad = xp.arctan2(-r12_s, r11_s)
            pitch_rad = xp.arcsin(xp.clip(r10_s, -1.0, 1.0))

            roll_deg = xp.abs(roll_rad) * deg_per_rad
            max_roll = xp.where(still_ok, xp.maximum(max_roll, roll_deg), max_roll)

            pitch_deg = xp.abs(pitch_rad) * deg_per_rad
            is_steady = still_ok & (xp.abs(alpha1) * deg_per_rad < 15.0) & (roll_deg < 35.0) & (pitch_deg < 35.0) & (vx1 > 1.0)
            steady_steps = xp.where(is_steady, steady_steps + 1, steady_steps)
            steady_ld_sum = xp.where(is_steady, steady_ld_sum + xp.clip(ld1, 0.0, 25.0), steady_ld_sum)
            skim_steps = xp.where(still_ok & (alt < 0.15), skim_steps + 1, skim_steps)

            hit_ground = still_ok & (alt <= 0.0)
            denom_y = py_prev - alt
            frac_raw = xp.where((py_prev > 0.0) & (denom_y > 1.0e-12), py_prev / xp.maximum(denom_y, 1.0e-12), 0.0)
            frac_land = xp.clip(frac_raw, 0.0, 1.0)
            flight_t = xp.where(hit_ground, flight_t + frac_land * dt, xp.where(still_ok, flight_t + dt, flight_t))
            is_crash = hit_ground & ((v_norm > 20.0) | (pitch_deg > 45.0) | (roll_deg > 85.0) | (y[:, 4] < -4.0))
            is_land = hit_ground & (~is_crash)
            crashed = crashed | is_crash
            landed = landed | is_land
            y[:, 0] = xp.where(hit_ground, px_prev + frac_land * (y[:, 0] - px_prev), y[:, 0])
            y[:, 2] = xp.where(hit_ground, pz_prev + frac_land * (y[:, 2] - pz_prev), y[:, 2])
            y[:, 1] = xp.where(hit_ground, 0.0, y[:, 1])

            active = still_ok & (~hit_ground)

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
            sm_i = float(sm_norm[i])
            sm_safe = 0.0 if (not math.isfinite(sm_i) or div_h[i]) else max(0.0, min(1.0, sm_i))
            stab = 0.0 if div_h[i] else max(0.0, min(1.0, 0.5 * sm_safe + 0.3 * s_frac + 0.2 * roll_pen))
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

    def _simulate_batch_c99(
        self,
        c99_lib: Any,
        B: int,
        steps: int,
        dt: float,
        polars: Sequence[VLMPolar],
        masses_kg: np.ndarray,
        cl_beta_list: Sequence[float],
        I_mat_np: np.ndarray,
        I_inv_np: np.ndarray,
        inv_i_norm_np: np.ndarray,
        init_invalid_np: np.ndarray,
        y0_np: np.ndarray,
        winds: Sequence[Tuple[float, float, float]],
        gusts: np.ndarray,
        alts: Sequence[float],
        rolls: Sequence[float],
        sm_norm: np.ndarray,
        gs1_np: np.ndarray,
        gs2_np: np.ndarray,
        gst_np: np.ndarray,
        rg_np: np.ndarray,
        noise_np: Optional[np.ndarray],
    ) -> List[FlightSummary]:
        params = np.empty((B, 48), dtype=np.float64)
        rho = self.rho
        rad45 = math.radians(45.0)
        for i in range(B):
            pol = polars[i]
            cl_mx_raw = float(pol.cl_max)
            cl_mx_eff = cl_mx_raw if math.isnan(cl_mx_raw) else (0.0 if cl_mx_raw < 0.0 else cl_mx_raw)
            inv_m = 1.0 / max(float(masses_kg[i]), 1.0e-4)
            s_ref = float(pol.ref_area_m2)
            c_ref = float(pol.ref_chord_m)
            b_ref = float(pol.ref_span_m)
            cl0 = float(pol.cl0)
            cl_a = float(pol.cl_alpha)
            cd0 = float(pol.cd0)
            ind_k = float(pol.induced_k)
            cm0 = float(pol.cm0)
            cm_a = float(pol.cm_alpha)
            a_st = math.radians(float(pol.stall_alpha_deg))
            inv_st = 1.0 / max(rad45 - a_st, 1.0e-6)
            pkv = float(getattr(pol, "polhamus_kv", 0.0))
            pcm = float(getattr(pol, "polhamus_cm_coeff", 0.08))
            ref_v = max(float(getattr(pol, "ref_speed_mps", 8.0)), 1.5)
            cd0_e = float(getattr(pol, "cd0_re_exp", 0.35))
            cl_p = float(getattr(pol, "cl_p", -0.50))
            cm_q = float(getattr(pol, "cm_q", -0.95))
            cm_ad = float(getattr(pol, "cm_alpha_dot", -0.20))
            cn_r = float(getattr(pol, "cn_r", -0.22))
            cl_b = float(cl_beta_list[i])
            cn_b = float(pol.cn_beta)
            cy_b = float(pol.cy_beta)
            cl_r0 = float(pol.cl_roll0)
            cn_y0 = float(pol.cn_yaw0)
            x_ac = cm_a / max(cl_a, 0.2)
            sm_raw = -x_ac / 0.18
            sm_p = 0.0 if cm_a >= 0.0 else (0.0 if sm_raw < 0.0 else (1.0 if sm_raw > 1.0 else sm_raw))
            half_rho_s = 0.5 * rho * s_ref
            ar_i = max((b_ref * b_ref) / max(s_ref, 1.0e-6), 0.2)
            cn90 = min(1.98, 1.05 + 0.12 * ar_i)
            cf_ref = getattr(pol, "cd0_friction_ref", None)
            cform_ref = getattr(pol, "cd0_form_ref", None)
            has_split_i = (cf_ref is not None) and (cform_ref is not None)
            cd0_fric_i, cd0_form_i = (float(cf_ref), float(cform_ref)) if (cf_ref is not None and cform_ref is not None) else (0.0, 0.0)
            split_sum_i = cd0_fric_i + cd0_form_i
            if has_split_i and split_sum_i > 1.0e-9:
                split_sc_i = cd0 / split_sum_i
                cd0_fric_i *= split_sc_i
                cd0_form_i *= split_sc_i
            else:
                has_split_i = False
            g_amp = float(gusts[i])
            has_noise_i = 1.0 if (noise_np is not None and g_amp > 0.0) else 0.0
            params[i, :] = (
                inv_m, s_ref, c_ref, b_ref,
                cl0, cl_a, cd0, ind_k, cm0, cm_a, cl_mx_eff, a_st, inv_st,
                pkv, pcm, ref_v, cd0_e,
                cl_p, cm_q, cm_ad, cn_r, cl_b, cn_b, cy_b, cl_r0, cn_y0,
                x_ac + pcm, sm_p, half_rho_s, cn90,
                1.0 if has_split_i else 0.0, cd0_fric_i, cd0_form_i,
                float(inv_i_norm_np[i]), g_amp, float(alts[i]), abs(float(rolls[i])),
                float(sm_norm[i]), 1.0 if init_invalid_np[i] else 0.0,
                float(gs1_np[i, 1]), float(gs1_np[i, 2]),
                float(gs2_np[i, 1]), float(gs2_np[i, 2]),
                float(gst_np[i, 0]), float(gst_np[i, 1]), float(gst_np[i, 2]),
                float(rg_np[i]), has_noise_i,
            )

        y0_c = np.ascontiguousarray(y0_np, dtype=np.float64)
        im_c = np.ascontiguousarray(I_mat_np.reshape(B, 9), dtype=np.float64)
        ii_c = np.ascontiguousarray(I_inv_np.reshape(B, 9), dtype=np.float64)
        winds_c = np.ascontiguousarray(winds, dtype=np.float64)
        noise_c = np.ascontiguousarray(noise_np, dtype=np.float64) if noise_np is not None else np.zeros(1, dtype=np.float64)
        out = np.empty((B, 11), dtype=np.float64)

        c99_lib.simulate_batch_c99(
            int(B), int(steps), float(dt), float(self.rho), float(self.g),
            params, y0_c, im_c, ii_c, winds_c, noise_c, out,
        )

        summaries: List[FlightSummary] = []
        for i in range(B):
            oo = out[i]
            landed = bool(oo[8] != 0.0)
            crashed = bool(oo[9] != 0.0)
            diverged = bool(oo[10] != 0.0)
            st = "diverged" if diverged else ("crashed" if crashed else ("landed" if landed else "timeout"))
            summaries.append(
                FlightSummary(
                    flight_time_s=float(oo[0]),
                    distance_m=float(oo[1]),
                    max_altitude_m=float(oo[2]),
                    max_ld_ratio=float(oo[3]),
                    steady_glide_fraction=float(oo[4]),
                    stability=float(oo[5]),
                    max_abs_roll_deg=float(oo[6]),
                    ground_skim_fraction=float(oo[7]),
                    landed=landed,
                    crashed=crashed,
                    diverged=diverged,
                    status=st,
                )
            )
        return summaries

    def _simulate_batch_cpu_scalar(self, B: int, steps: int, dt: float, polars: Sequence[VLMPolar], masses_kg: np.ndarray, cl_beta_list: Sequence[float], I_mat_np: np.ndarray, I_inv_np: np.ndarray, inv_i_norm_np: np.ndarray, init_invalid_np: np.ndarray, y0_np: np.ndarray, winds: Sequence[Tuple[float, float, float]], gusts: np.ndarray, alts: Sequence[float], rolls: Sequence[float], sm_norm: np.ndarray, gs1_np: np.ndarray, gs2_np: np.ndarray, gst_np: np.ndarray, rg_np: np.ndarray, noise_np: Optional[np.ndarray]) -> List[FlightSummary]:
        sqrt, sin, cos, tan, atan2, asin, exp, ceil, isfinite, isnan, fabs, rho, g, deg_per_rad, d_c1, d_c2, summaries = math.sqrt, math.sin, math.cos, math.tan, math.atan2, math.asin, math.exp, math.ceil, math.isfinite, math.isnan, math.fabs, self.rho, self.g, 180.0 / math.pi, math.sqrt(1.5), (1.0 - math.sqrt(3.0)) / math.sqrt(2.0), []
        for i in range(B):
            pol, Im, Ii, ii_norm = polars[i], I_mat_np[i], I_inv_np[i], float(inv_i_norm_np[i])
            cl_mx_raw = float(pol.cl_max)
            cl_mx_eff = cl_mx_raw if isnan(cl_mx_raw) else (0.0 if cl_mx_raw < 0.0 else cl_mx_raw)
            inv_m, s_ref, c_ref, b_ref, cl0, cl_a, cd0, ind_k, cm0, cm_a, cl_mx, a_st = 1.0 / max(float(masses_kg[i]), 1e-4), float(pol.ref_area_m2), float(pol.ref_chord_m), float(pol.ref_span_m), float(pol.cl0), float(pol.cl_alpha), float(pol.cd0), float(pol.induced_k), float(pol.cm0), float(pol.cm_alpha), cl_mx_eff, math.radians(float(pol.stall_alpha_deg))
            inv_st, pkv, pcm, ref_v, cd0_e, cl_p, cm_q, cm_ad, cn_r, cl_b, cn_b, cy_b, cl_r0, cn_y0, x_ac, sm_raw, half_rho_s = 1.0 / max(math.radians(45.0) - a_st, 1e-6), float(getattr(pol, "polhamus_kv", 0.0)), float(getattr(pol, "polhamus_cm_coeff", 0.08)), max(float(getattr(pol, "ref_speed_mps", 8.0)), 1.5), float(getattr(pol, "cd0_re_exp", 0.35)), float(getattr(pol, "cl_p", -0.50)), float(getattr(pol, "cm_q", -0.95)), float(getattr(pol, "cm_alpha_dot", -0.20)), float(getattr(pol, "cn_r", -0.22)), float(cl_beta_list[i]), float(pol.cn_beta), float(pol.cy_beta), float(pol.cl_roll0), float(pol.cn_yaw0), cm_a / max(cl_a, 0.2), -cm_a / max(cl_a, 0.2) / 0.18, 0.5 * rho * s_ref
            cl_mx_nan, x_ac_pcm, half_b, half_c = isnan(cl_mx), x_ac + pcm, 0.5 * b_ref, 0.5 * c_ref
            ar_i = max((b_ref * b_ref) / max(s_ref, 1.0e-6), 0.2)
            cn90 = min(1.98, 1.05 + 0.12 * ar_i)
            _cf_ref = getattr(pol, "cd0_friction_ref", None)
            _cform_ref = getattr(pol, "cd0_form_ref", None)
            has_split_i = (_cf_ref is not None) and (_cform_ref is not None)
            cd0_fric_i, cd0_form_i = (float(_cf_ref), float(_cform_ref)) if (_cf_ref is not None and _cform_ref is not None) else (0.0, 0.0)
            _split_sum_i = cd0_fric_i + cd0_form_i
            if has_split_i and _split_sum_i > 1.0e-9:
                _split_sc_i = cd0 / _split_sum_i
                cd0_fric_i *= _split_sc_i
                cd0_form_i *= _split_sc_i
            else:
                has_split_i = False
            sm_p, im00, im01, im02, im10, im11, im12, im20, im21, im22, ii00, ii01, ii02, ii10, ii11, ii12, ii20, ii21, ii22 = (0.0 if cm_a >= 0.0 else (0.0 if sm_raw < 0.0 else (1.0 if sm_raw > 1.0 else sm_raw))), float(Im[0, 0]), float(Im[0, 1]), float(Im[0, 2]), float(Im[1, 0]), float(Im[1, 1]), float(Im[1, 2]), float(Im[2, 0]), float(Im[2, 1]), float(Im[2, 2]), float(Ii[0, 0]), float(Ii[0, 1]), float(Ii[0, 2]), float(Ii[1, 0]), float(Ii[1, 1]), float(Ii[1, 2]), float(Ii[2, 0]), float(Ii[2, 1]), float(Ii[2, 2])
            lp_c, lq_c, lr_c, lv_c, wp_c, wy_c, wr_c, (px, py, pz, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r) = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cl_p) * ii_norm, 0.25 * rho * s_ref * c_ref * c_ref * (fabs(cm_q) + fabs(cm_ad)) * ii_norm, 0.25 * rho * s_ref * b_ref * b_ref * fabs(cn_r) * ii_norm, rho * s_ref * (2.0 if (not isnan(cd0) and cd0 < 2.0) else cd0) * inv_m, half_rho_s * c_ref * fabs(cm_a) * ii_norm, half_rho_s * b_ref * fabs(cn_b) * ii_norm, half_rho_s * b_ref * fabs(cl_b) * ii_norm, (float(v) for v in y0_np[i])
            lam_dt_coeff = (float("nan") if (isnan(lp_c) or isnan(lq_c) or isnan(lr_c) or isnan(lv_c) or isnan(wp_c) or isnan(wy_c) or isnan(wr_c)) else float("inf")) if not isfinite(lp_c * 0.0 + lq_c * 0.0 + lr_c * 0.0 + lv_c * 0.0 + wp_c * 0.0 + wy_c * 0.0 + wr_c * 0.0) else max(lp_c, lq_c, lr_c, lv_c, sqrt(wp_c), sqrt(wy_c), sqrt(wr_c)) * dt
            init_bad = bool(init_invalid_np[i])
            bwx, bwy, bwz, g_amp, gs1_y, gs1_z, gs2_y, gs2_z, gx, gy, gz, rg_s, flight_t, max_alt, max_roll, steady_s, steady_ld, skim_s, tot_s, landed, crashed, diverged = float(winds[i][0]), float(winds[i][1]), float(winds[i][2]), float(gusts[i]), float(gs1_np[i, 1]), float(gs1_np[i, 2]), float(gs2_np[i, 1]), float(gs2_np[i, 2]), float(gst_np[i, 0]), float(gst_np[i, 1]), float(gst_np[i, 2]), float(rg_np[i]), 0.0, (0.0 if init_bad else float(alts[i])), (0.0 if init_bad else fabs(float(rolls[i]))), 0, 0.0, 0, 0, False, False, init_bad
            noise_i = noise_np[:, i, :].tolist() if (noise_np is not None and g_amp > 0.0) else None
            def _d(svx: float, svy: float, svz: float, sqw: float, sqx: float, sqy: float, sqz: float, sp: float, sq: float, sr: float, wx: float, wy: float, wz: float, rg: float) -> Tuple[float, ...]:
                nw, nx, ny, nz = (sqw / qn, sqx / qn, sqy / qn, sqz / qn) if not ((qn := sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz)) < 1.0e-12) else (sqw / 1.0e-12, sqx / 1.0e-12, sqy / 1.0e-12, sqz / 1.0e-12)
                r00, r01, r02, r10, r11, r12, r20, r21, r22, vax, vay, vaz = 1.0 - 2.0 * (ny * ny + nz * nz), 2.0 * (nx * ny - nw * nz), 2.0 * (nx * nz + nw * ny), 2.0 * (nx * ny + nw * nz), 1.0 - 2.0 * (nx * nx + nz * nz), 2.0 * (ny * nz - nw * nx), 2.0 * (nx * nz - nw * ny), 2.0 * (ny * nz + nw * nx), 1.0 - 2.0 * (nx * nx + ny * ny), svx - wx, svy - wy, svz - wz
                vx, vy, vz = r00 * vax + r10 * vay + r20 * vaz, r01 * vax + r11 * vay + r21 * vaz, r02 * vax + r12 * vay + r22 * vaz
                vxy2 = vx * vx + vy * vy
                spd, vx_s = sqrt(vxy2 + vz * vz), (vx if (fabs(vx) > 1e-6 or fabs(vy) > 1e-6) else 1e-6)
                mov, s_spd, alpha = spd >= 0.15, (spd if spd >= 0.15 else 1.0), atan2(-vy, vx_s)
                inv_s = 1.0 / s_spd
                s_re = 0.5 if s_spd < 0.5 else s_spd
                vr_raw = ref_v / s_re
                if has_split_i:
                    vr_c = 0.40 if vr_raw < 0.40 else (8.0 if vr_raw > 8.0 else vr_raw)
                    cd0_d_r = cd0_fric_i * sqrt(vr_c) + cd0_form_i * (vr_c ** cd0_e)
                    cd0_d = 0.008 if cd0_d_r < 0.008 else cd0_d_r
                else:
                    re_r = vr_raw ** cd0_e
                    cd0_d = cd0 * (0.70 if re_r < 0.70 else (2.25 if re_r > 2.25 else re_r))
                b_arg, ts, sa, ca = vz * inv_s, (fabs(alpha) - a_st) * inv_st, sin(alpha), cos(alpha)
                beta, ts = asin(-0.999 if b_arg < -0.999 else (0.999 if b_arg > 0.999 else b_arg)), (0.0 if ts < 0.0 else (1.0 if ts > 1.0 else ts))
                cl_lin = cl0 + cl_a * alpha
                cl_lin_eff = float("nan") if cl_mx_nan else (-cl_mx if cl_lin < -cl_mx else (cl_mx if cl_lin > cl_mx else cl_lin))
                cl_sum = cl_lin_eff + pkv * (sa * sa) * fabs(ca) * (1.0 if alpha >= 0.0 else -1.0)
                cl_a_ = -cl_mx if cl_sum < -cl_mx else (cl_mx if cl_sum > cl_mx else cl_sum)
                cl_v = cl_a_ - cl_lin_eff
                cd_i_tot = ind_k * (cl_a_ * cl_a_)
                cd_i_spl = ind_k * (cl_lin_eff * cl_lin_eff) + fabs(cl_v * tan(-1.2 if alpha < -1.2 else (1.2 if alpha > 1.2 else alpha)))
                cd_i_val = float("nan") if (isnan(cd_i_tot) or isnan(cd_i_spl)) else (cd_i_tot if cd_i_tot >= cd_i_spl else cd_i_spl)
                ws, cd_a_, cm_a_ = ts * ts * (3.0 - 2.0 * ts), cd0_d + cd_i_val, cm0 + cm_a * alpha + x_ac_pcm * cl_v
                cl_pl_r = cn90 * sa * ca * fabs(ca)
                cl_pl = float("nan") if cl_mx_nan else (-cl_mx if cl_pl_r < -cl_mx else (cl_mx if cl_pl_r > cl_mx else cl_pl_r))
                cl, cd_t, cm_st, q_s, vhx, vhy, vhz = (1.0 - ws) * cl_a_ + ws * cl_pl, (1.0 - ws) * cd_a_ + ws * (cd0_d + cn90 * sa * sa), (1.0 - ws) * cm_a_ + ws * (-0.35 * sm_p * sa), (half_rho_s * spd * spd if mov else 0.0), vx * inv_s, vy * inv_s, vz * inv_s
                # ||v_hat x e_L|| == 1 identically when mov is True; when mov is False, q_s == 0.0 zeroes aero forces
                if vxy2 > 1.0e-12:
                    vxy = sqrt(vxy2)
                    inv_vxy = 1.0 / vxy
                    lx, ly = -vy * inv_vxy, vx * inv_vxy
                    sx, sy, sz = -vhz * ly, vhz * lx, vxy * inv_s
                else:
                    lx, ly, sx, sy, sz = 0.0, 1.0, 0.0, 0.0, 1.0
                cd, p_hat, y_hat, pt_hat, cy_b_beta = (0.01 if (cd0_d if cd_t < cd0_d else cd_t) < 0.01 else (cd0_d if cd_t < cd0_d else cd_t)), (sp + rg) * half_b * inv_s, sq * half_b * inv_s, sr * half_c * inv_s, cy_b * beta
                fbx, fby, fbz = q_s * (-cd * vhx + cl * lx + cy_b_beta * sx), q_s * (-cd * vhy + cl * ly + cy_b_beta * sy), q_s * (-cd * vhz + cy_b_beta * sz)
                ad_r = (-vx * (fby * inv_m - r11 * g + sp * vz - sr * vx) + vy * (fbx * inv_m - r10 * g + sr * vy - sq * vz)) / (0.25 if vxy2 < 0.25 else vxy2) if mov else 0.0
                rx, ry, rz = q_s * b_ref * (cl_r0 + cl_b * beta + cl_p * p_hat - 0.25 * cl * y_hat) - (sq * (im20 * sp + im21 * sq + im22 * sr) - sr * (im10 * sp + im11 * sq + im12 * sr)), q_s * b_ref * (cn_y0 + cn_b * beta + cn_r * y_hat + 0.125 * cl * p_hat) - (sr * (im00 * sp + im01 * sq + im02 * sr) - sp * (im20 * sp + im21 * sq + im22 * sr)), q_s * c_ref * (cm_st + cm_q * pt_hat + cm_ad * ((-25.0 if ad_r < -25.0 else (25.0 if ad_r > 25.0 else ad_r)) * half_c * inv_s if mov else 0.0)) - (sp * (im10 * sp + im11 * sq + im12 * sr) - sq * (im00 * sp + im01 * sq + im02 * sr))
                return svx, svy, svz, (r00 * fbx + r01 * fby + r02 * fbz) * inv_m, (r10 * fbx + r11 * fby + r12 * fbz) * inv_m - g, (r20 * fbx + r21 * fby + r22 * fbz) * inv_m, 0.5 * (-nx * sp - ny * sq - nz * sr), 0.5 * (nw * sp + ny * sr - nz * sq), 0.5 * (nw * sq - nx * sr + nz * sp), 0.5 * (nw * sr + nx * sq - ny * sp), ii00 * rx + ii01 * ry + ii02 * rz, ii10 * rx + ii11 * ry + ii12 * rz, ii20 * rx + ii21 * ry + ii22 * rz, cl / (1e-6 if cd < 1e-6 else cd), alpha, vx
            for step_idx in range(0 if diverged else steps):
                rg = 0.0
                if noise_i is not None:
                    ni, va_g = noise_i[step_idx], sqrt((vwx - bwx) ** 2 + (vwy - bwy) ** 2 + (vwz - bwz) ** 2)
                    du, dvw = exp(-dt / (4.0 * dt if 3.0 / (1.5 if va_g < 1.5 else va_g) < 4.0 * dt else 3.0 / (1.5 if va_g < 1.5 else va_g))), exp(-dt / (4.0 * dt if 1.5 / (1.5 if va_g < 1.5 else va_g) < 4.0 * dt else 1.5 / (1.5 if va_g < 1.5 else va_g)))
                    gx, gs1_y, gs1_z, rg_s = du * gx + sqrt(0.0 if 1.0 - du * du < 0.0 else 1.0 - du * du) * g_amp * ni[0], dvw * gs1_y + sqrt(0.0 if 1.0 - dvw * dvw < 0.0 else 1.0 - dvw * dvw) * g_amp * ni[1], dvw * gs1_z + sqrt(0.0 if 1.0 - dvw * dvw < 0.0 else 1.0 - dvw * dvw) * g_amp * ni[2], dvw * rg_s + sqrt(0.0 if 1.0 - dvw * dvw < 0.0 else 1.0 - dvw * dvw) * g_amp * ni[3]
                    gs2_y, gs2_z, rg, gy, gz = dvw * gs2_y + (1.0 - dvw) * gs1_y, dvw * gs2_z + (1.0 - dvw) * gs1_z, 0.25 * rg_s / 1.5, d_c1 * gs1_y + d_c2 * (dvw * gs2_y + (1.0 - dvw) * gs1_y), d_c1 * gs1_z + d_c2 * (dvw * gs2_z + (1.0 - dvw) * gs1_z)
                wx, wy, wz, va_n = bwx + gx, bwy + gy, bwz + gz, sqrt((vwx - (bwx + gx)) ** 2 + (vwy - (bwy + gy)) ** 2 + (vwz - (bwz + gz)) ** 2)
                n_sub = 1 if (l_dt := lam_dt_coeff * va_n) <= 1.5 else (128 if l_dt >= 192.0 else (2 if isnan(l_dt) else max(2, min(128, ceil(l_dt / 1.5)))))
                sdt, h, c6, ld1, alpha1, vx1, px0, py0, pz0 = dt / float(n_sub), 0.5 * dt / float(n_sub), dt / (6.0 * float(n_sub)), 0.0, 0.0, 0.0, px, py, pz
                for sub_idx in range(n_sub):
                    k1 = _d(vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg)
                    k2 = _d(vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5], qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9], p + h * k1[10], q + h * k1[11], r + h * k1[12], wx, wy, wz, rg)
                    k3 = _d(vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5], qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9], p + h * k2[10], q + h * k2[11], r + h * k2[12], wx, wy, wz, rg)
                    k4 = _d(vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5], qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9], p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12], wx, wy, wz, rg)
                    ld1, alpha1, vx1, px, py, pz, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r = (k1[13] if sub_idx == 0 else ld1), (k1[14] if sub_idx == 0 else alpha1), (k1[15] if sub_idx == 0 else vx1), px + c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]), py + c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]), pz + c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]), vwx + c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]), vwy + c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]), vwz + c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5]), qw + c6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6]), qx + c6 * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7]), qy + c6 * (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8]), qz + c6 * (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9]), p + c6 * (k1[10] + 2.0 * k2[10] + 2.0 * k3[10] + k4[10]), q + c6 * (k1[11] + 2.0 * k2[11] + 2.0 * k3[11] + k4[11]), r + c6 * (k1[12] + 2.0 * k2[12] + 2.0 * k3[12] + k4[12])
                    qw, qx, qy, qz = (qw / qn2, qx / qn2, qy / qn2, qz / qn2) if not ((qn2 := sqrt(qw * qw + qx * qx + qy * qy + qz * qz)) < 1.0e-12) else (qw / 1.0e-12, qx / 1.0e-12, qy / 1.0e-12, qz / 1.0e-12)
                if not isfinite(px * 0.0 + py * 0.0 + pz * 0.0 + vwx * 0.0 + vwy * 0.0 + vwz * 0.0 + qw * 0.0 + qx * 0.0 + qy * 0.0 + qz * 0.0 + p * 0.0 + q * 0.0 + r * 0.0) or (vn2 := vwx * vwx + vwy * vwy + vwz * vwz) > 6400.0 or (p * p + q * q + r * r) > 8100.0:
                    diverged, px, pz = True, px0, pz0
                    break
                tot_s, max_alt, r10s, r11s, r12s = tot_s + 1, (py if py > max_alt else max_alt), 2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)
                r_deg, p_deg = fabs(atan2(-r12s, r11s)) * deg_per_rad, fabs(asin(-1.0 if r10s < -1.0 else (1.0 if r10s > 1.0 else r10s))) * deg_per_rad
                max_roll, skim_s, steady_s, steady_ld = (r_deg if r_deg > max_roll else max_roll), skim_s + (1 if py < 0.15 else 0), steady_s + (1 if (is_st := fabs(alpha1) * deg_per_rad < 15.0 and r_deg < 35.0 and p_deg < 35.0 and vx1 > 1.0) else 0), steady_ld + ((0.0 if ld1 < 0.0 else (25.0 if ld1 > 25.0 else ld1)) if is_st else 0.0)
                if py <= 0.0:
                    denom_y = py0 - py
                    frac_raw = (py0 / denom_y) if (py0 > 0.0 and denom_y > 1.0e-12) else 0.0
                    frac_l = 0.0 if frac_raw < 0.0 else (1.0 if frac_raw > 1.0 else frac_raw)
                    flight_t += frac_l * dt
                    px = px0 + frac_l * (px - px0)
                    pz = pz0 + frac_l * (pz - pz0)
                    crashed, landed, py = (vn2 > 400.0 or p_deg > 45.0 or r_deg > 85.0 or vwy < -4.0), not (vn2 > 400.0 or p_deg > 45.0 or r_deg > 85.0 or vwy < -4.0), 0.0
                    break
                flight_t += dt
            sm_i_sc = float(sm_norm[i])
            sm_safe_sc = 0.0 if (diverged or not isfinite(sm_i_sc)) else (0.0 if sm_i_sc < 0.0 else (1.0 if sm_i_sc > 1.0 else sm_i_sc))
            stab_sc = 0.0 if diverged else max(0.0, min(1.0, 0.5 * sm_safe_sc + 0.3 * (steady_s / float(tot_s or 1)) + 0.2 * max(0.0, 1.0 - max_roll / 90.0)))
            summaries.append(FlightSummary(flight_time_s=flight_t, distance_m=math.hypot(px, pz), max_altitude_m=max_alt, max_ld_ratio=(steady_ld / steady_s if steady_s > 0 else 0.0), steady_glide_fraction=steady_s / float(tot_s or 1), stability=stab_sc, max_abs_roll_deg=max_roll, ground_skim_fraction=skim_s / float(tot_s or 1), landed=landed, crashed=crashed, diverged=diverged, status=("diverged" if diverged else ("crashed" if crashed else ("landed" if landed else "timeout")))))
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
        )[0]
