"""Minimal, energy-passive 6-DoF RK4 flight integrator driven by VLM polars.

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

import ctypes
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from milcy.aero._native_6dof import (
    TrajectoryParams,
    TrajectoryResult,
    load_native_6dof_lib,
)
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
    landing_vy_mps: float = 0.0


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


class LightweightFlight6DoF:
    _SCALAR_FASTPATH_MAX_BATCH: int = 64
    _MIN_DT_S: float = 1.0e-6
    _MAX_STEPS: int = 1_000_000
    """Vectorized, energy-passive 6-DoF RK4 trajectory integrator (CPU NumPy / CUDA CuPy)."""

    def __init__(
        self,
        rho: float = 1.225,
        gravity: float = 9.80665,
        device: str = "auto",
        enable_ground_effect: bool = True,
        use_native: bool = True,
    ) -> None:
        self.rho = float(rho)
        self.g = float(gravity)
        self.backend: ComputeBackend = resolve_backend(device)
        self.enable_ground_effect: bool = bool(enable_ground_effect)
        self.use_native: bool = bool(use_native)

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
        enable_ground_effect: Optional[bool] = None,
        use_native: Optional[bool] = None,
    ) -> List[FlightSummary]:
        """Integrate B 6-DoF flights simultaneously as (B, 13) quaternion tensors on CPU or CUDA GPU."""
        if isinstance(dt, (bool, np.bool_)):
            raise ValueError(f"dt must be a finite positive float, got bool {dt!r}")
        if isinstance(duration_s, (bool, np.bool_)):
            raise ValueError(f"duration_s must be a finite positive float, got bool {duration_s!r}")
        dt_f = float(dt)
        duration_f = float(duration_s)
        if not math.isfinite(dt_f) or dt_f <= 0.0:
            raise ValueError(f"dt must be a finite positive float, got {dt!r}")
        if dt_f < self._MIN_DT_S:
            raise ValueError(f"dt must be >= {self._MIN_DT_S}, got {dt!r}")
        if not math.isfinite(duration_f) or duration_f <= 0.0:
            raise ValueError(f"duration_s must be a finite positive float, got {duration_s!r}")

        dt_eff = min(dt_f, 0.002)
        raw_steps = duration_f / dt_eff
        if not math.isfinite(raw_steps) or raw_steps > self._MAX_STEPS:
            raise ValueError(
                f"Integration step count duration_s/dt={raw_steps!r} exceeds MAX_STEPS={self._MAX_STEPS} "
                f"(duration_s={duration_s!r}, dt={dt!r})"
            )

        B = len(polars)
        if B == 0:
            return []

        dt = dt_eff
        steps = int(math.ceil(raw_steps))

        use_ge = self.enable_ground_effect if enable_ground_effect is None else bool(enable_ground_effect)
        use_nat = self.use_native if use_native is None else bool(use_native)

        if not self.backend.is_gpu and self._SCALAR_FASTPATH_MAX_BATCH > 0:
            if use_nat:
                native_lib = load_native_6dof_lib()
                if native_lib is not None:
                    return self._simulate_batch_cpu_c99(
                        native_lib=native_lib,
                        B=B,
                        steps=steps,
                        dt=dt,
                        polars=polars,
                        masses_kg=masses_kg,
                        launch_speeds_mps=launch_speeds_mps,
                        launch_pitches_deg=launch_pitches_deg,
                        launch_rolls_deg=launch_rolls_deg,
                        launch_yaws_deg=launch_yaws_deg,
                        launch_altitudes_m=launch_altitudes_m,
                        winds_mps=winds_mps,
                        gust_intensities=gust_intensities,
                        seeds=seeds,
                        inertias_kg_m2=inertias_kg_m2,
                        inertia_products_kg_m2=inertia_products_kg_m2,
                        enable_ground_effect=use_ge,
                    )
            if B <= self._SCALAR_FASTPATH_MAX_BATCH:
                return self._simulate_batch_cpu_scalar(
                    B=B,
                    steps=steps,
                    dt=dt,
                    polars=polars,
                    masses_kg=masses_kg,
                    launch_speeds_mps=launch_speeds_mps,
                    launch_pitches_deg=launch_pitches_deg,
                    launch_rolls_deg=launch_rolls_deg,
                    launch_yaws_deg=launch_yaws_deg,
                    launch_altitudes_m=launch_altitudes_m,
                    winds_mps=winds_mps,
                    gust_intensities=gust_intensities,
                    seeds=seeds,
                    inertias_kg_m2=inertias_kg_m2,
                    inertia_products_kg_m2=inertia_products_kg_m2,
                    enable_ground_effect=use_ge,
                )

        xp = self.backend.xp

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

        I_mat = xp.asarray(I_mat_np, dtype=xp.float64)
        I_inv = xp.asarray(I_inv_np, dtype=xp.float64)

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
            beta = xp.arcsin(xp.clip(vz / safe_speed, -0.999, 0.999))

            # Polar evaluation with smooth Hoerner post-stall blend
            a_abs = xp.abs(alpha)
            t_s = xp.clip((a_abs - a_stall) * inv_stall_span, 0.0, 1.0)
            w_stall = t_s * t_s * (3.0 - 2.0 * t_s)

            sa, ca = xp.sin(alpha), xp.cos(alpha)
            # Dynamic low-Re cd0 scaling from each polar's reference speed
            cd0_dyn = cd0 * xp.clip((ref_speed_arr / xp.maximum(safe_speed, 1.5)) ** cd0_re_exp_arr, 0.70, 1.85)
            # Wieselsberger ground-effect induced-drag reduction k_GE = max(0.35, (16*h/b)^2 / (1 + (16*h/b)^2))
            if use_ge:
                h_ge = xp.maximum(state[:, 1], 0.01)
                r_ge = 16.0 * h_ge / xp.maximum(b_ref, 0.02)
                r_ge2 = r_ge * r_ge
                k_ge = xp.maximum(0.35, r_ge2 / (1.0 + r_ge2))
                induced_k_eff = induced_k * k_ge
            else:
                induced_k_eff = induced_k
            # SSOT calibrated attached-flow aerodynamics with CG-relative vortex lever arm
            cl_att, cl_vortex, cd_att, cm_att = evaluate_attached_aero(
                alpha=alpha,
                cl_lin=cl0 + cl_alpha * alpha,
                cm_lin=cm0 + cm_alpha * alpha,
                cd0=cd0_dyn,
                induced_k=induced_k_eff,
                polhamus_kv=polhamus_kv,
                x_ac_rel=x_ac_rel,
                polhamus_cm_coeff=polhamus_cm_arr,
                cl_max=cl_max,
                xp=xp, sin_alpha=sa, cos_alpha=ca,
            )
            cl_plate_amp = xp.minimum(2.0, 2.0 * (cl_max / 0.77) * 0.90)
            cl_plate = cl_plate_amp * sa * ca * xp.abs(ca)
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

            # Exact body-frame alpha_dot = (-vx * dv_by + vy * dv_bx) / (vx^2 + vy^2) for unsteady downwash lag
            abx = fbx / m - r10 * self.g
            aby = fby / m - r11 * self.g
            dv_bx = abx + r * vy - q * vz
            dv_by = aby + p * vz - r * vx
            vxy_sq = xp.maximum(vx * vx + vy * vy, 0.25)
            alpha_dot = xp.where(moving, xp.clip((-vx * dv_by + vy * dv_bx) / vxy_sq, -25.0, 25.0), 0.0)
            alpha_dot_hat = alpha_dot * c_ref / (2.0 * safe_speed)

            # Analytical roll-yaw cross-coupling with strict rotational passivity (D_s <= 0):
            #   C_lp * C_nr >= (0.0625 * C_L * scale)^2 -> tau_damp . omega <= 0 everywhere
            passivity_s = xp.minimum(
                1.0,
                (0.9 * xp.sqrt(xp.maximum(cl_p_arr * cn_r_arr, 0.0))) / (0.0625 * xp.abs(cl) + 1.0e-12),
            )
            cl_r_term = (-0.25 * cl * passivity_s) * yaw_hat
            cn_p_term = (0.125 * cl * passivity_s) * p_hat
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
        landing_vy = xp.zeros(B, dtype=xp.float64)

        deg_per_rad = 180.0 / math.pi
        # Dryden spatial turbulence length scales [m] for indoor/low-altitude paper airplanes
        L_u = 3.0
        L_vw = 1.5
        zero_roll_gust = xp.zeros(B, dtype=xp.float64)

        lam_p_c = 0.25 * self.rho * s_ref * (b_ref * b_ref) * xp.abs(cl_p_arr) * xp.abs(I_inv[:, 0, 0])
        lam_q_c = 0.25 * self.rho * s_ref * (c_ref * c_ref) * (xp.abs(cm_q_arr) + xp.abs(cm_adot_arr)) * xp.abs(I_inv[:, 2, 2])
        lam_r_c = 0.25 * self.rho * s_ref * (b_ref * b_ref) * xp.abs(cn_r_arr) * xp.abs(I_inv[:, 1, 1])
        wn_p_c = xp.sqrt(0.5 * self.rho * s_ref * c_ref * xp.abs(cm_alpha) * xp.abs(I_inv[:, 2, 2]))
        wn_y_c = xp.sqrt(0.5 * self.rho * s_ref * b_ref * xp.abs(cn_beta) * xp.abs(I_inv[:, 1, 1]))
        lam_rate_vec = xp.maximum(xp.maximum(xp.maximum(lam_p_c, lam_q_c), lam_r_c), xp.maximum(wn_p_c, wn_y_c))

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

            # Adaptive RK4 sub-stepping when slender-dart rotational damping exceeds explicit RK4 stability
            v_air_now = xp.sqrt(xp.sum((y[:, 3:6] - wind_now) ** 2, axis=1))
            lam_max = xp.where(active, lam_rate_vec * v_air_now, 0.0)
            lam_dt = lam_max * dt
            n_sub_arr = xp.where(
                lam_dt <= 1.5,
                1,
                xp.minimum(128, xp.maximum(2, xp.ceil(lam_dt / 1.5).astype(xp.int64))),
            )
            max_n_sub = int(self.backend.to_numpy(xp.max(n_sub_arr)))
            sub_dt_col = (dt / n_sub_arr.astype(xp.float64))[:, None]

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
            pitch_rad = xp.arcsin(xp.clip(r10_s, -1.0, 1.0))

            roll_deg = xp.abs(roll_rad) * deg_per_rad
            max_roll = xp.where(still_ok, xp.maximum(max_roll, roll_deg), max_roll)

            pitch_deg = xp.abs(pitch_rad) * deg_per_rad
            is_steady = still_ok & (xp.abs(alpha1) * deg_per_rad < 15.0) & (roll_deg < 35.0) & (pitch_deg < 35.0) & (vx1 > 1.0)
            steady_steps = xp.where(is_steady, steady_steps + 1, steady_steps)
            steady_ld_sum = xp.where(is_steady, steady_ld_sum + xp.clip(ld1, 0.0, 25.0), steady_ld_sum)
            skim_steps = xp.where(still_ok & (alt < 0.15), skim_steps + 1, skim_steps)

            hit_ground = still_ok & (alt <= 0.0)
            is_crash = hit_ground & ((v_norm > 20.0) | (pitch_deg > 45.0) | (roll_deg > 85.0) | (y[:, 4] < -4.0))
            is_land = hit_ground & (~is_crash)
            landing_vy = xp.where(hit_ground, y[:, 4], landing_vy)
            crashed = crashed | is_crash
            landed = landed | is_land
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
        land_vy_h = self.backend.to_numpy(landing_vy)

        summaries: List[FlightSummary] = []
        for i in range(B):
            dist = math.hypot(float(y_h[i, 0]), float(y_h[i, 2]))
            s_frac = float(steady_h[i]) / float(tot_h[i])
            skim_frac = float(skim_h[i]) / float(tot_h[i])
            roll_pen = max(0.0, 1.0 - float(max_roll_h[i]) / 90.0)
            stab = max(0.0, min(1.0, 0.5 * float(sm_norm[i]) + 0.3 * s_frac + 0.2 * roll_pen))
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
                    landing_vy_mps=float(land_vy_h[i]),
                )
            )
        return summaries

    def _simulate_batch_cpu_c99(
        self,
        native_lib: ctypes.CDLL,
        B: int,
        steps: int,
        dt: float,
        polars: Sequence[VLMPolar],
        masses_kg: Sequence[float],
        launch_speeds_mps: Sequence[float],
        launch_pitches_deg: Optional[Sequence[float]],
        launch_rolls_deg: Optional[Sequence[float]],
        launch_yaws_deg: Optional[Sequence[float]],
        launch_altitudes_m: Optional[Sequence[float]],
        winds_mps: Optional[Sequence[Tuple[float, float, float]]],
        gust_intensities: Optional[Sequence[float]],
        seeds: Optional[Sequence[int]],
        inertias_kg_m2: Optional[Sequence[Optional[Tuple[float, float, float]]]],
        inertia_products_kg_m2: Optional[Sequence[Optional[Tuple[float, float, float]]]],
        enable_ground_effect: bool = True,
    ) -> List[FlightSummary]:
        sqrt = math.sqrt
        isnan = math.isnan
        fabs = math.fabs
        radians = math.radians
        rho = self.rho
        g = self.g
        d_c1 = sqrt(1.5)
        d_c2 = (1.0 - sqrt(3.0)) / sqrt(2.0)
        a_blend = radians(45.0)
        ge_flag = 1 if enable_ground_effect else 0
        null_dbl_ptr = ctypes.POINTER(ctypes.c_double)()

        params_arr = (TrajectoryParams * B)()
        results_arr = (TrajectoryResult * B)()
        noise_buffers: List[np.ndarray] = []

        for i in range(B):
            pol = polars[i]
            m_val = float(masses_kg[i])
            if m_val < 1.0e-4:
                m_val = 1.0e-4
            inv_m = 1.0 / m_val
            s_ref = float(pol.ref_area_m2)
            c_ref = float(pol.ref_chord_m)
            b_ref = float(pol.ref_span_m)
            cl0 = float(pol.cl0)
            cl_a = float(pol.cl_alpha)
            cd0 = float(pol.cd0)
            ind_k = float(pol.induced_k)
            cm0 = float(pol.cm0)
            cm_a = float(pol.cm_alpha)
            cl_mx = float(pol.cl_max)
            cl_mx_nan = 1 if isnan(cl_mx) else 0
            a_st = radians(float(pol.stall_alpha_deg))
            inv_st = 1.0 / (a_blend - a_st if (a_blend - a_st) > 1.0e-6 else 1.0e-6)
            pkv = float(getattr(pol, "polhamus_kv", 0.0))
            pcm = float(getattr(pol, "polhamus_cm_coeff", 0.08))
            ref_v = float(getattr(pol, "ref_speed_mps", 8.0))
            if ref_v < 1.5:
                ref_v = 1.5
            cd0_e = float(getattr(pol, "cd0_re_exp", 0.35))
            cl_p = float(getattr(pol, "cl_p", -0.50))
            cm_q = float(getattr(pol, "cm_q", -0.95))
            cm_ad = float(getattr(pol, "cm_alpha_dot", -0.20))
            cn_r = float(getattr(pol, "cn_r", -0.22))
            if pol.cl_beta is not None:
                cl_b = float(pol.cl_beta)
            else:
                dih_r = radians(float(pol.dihedral_deg))
                cl_b = -0.8 * (dih_r if dih_r > -0.25 else -0.25)
            cn_b = float(pol.cn_beta)
            cy_b = float(pol.cy_beta)
            cl_r0 = float(pol.cl_roll0)
            cn_y0 = float(pol.cn_yaw0)
            x_ac_v = cm_a / (cl_a if cl_a > 0.2 else 0.2) + pcm
            sm_raw = -cm_a / (cl_a if cl_a > 0.2 else 0.2) / 0.18
            sm_p = 0.0 if cm_a >= 0.0 else (0.0 if sm_raw < 0.0 else (1.0 if sm_raw > 1.0 else sm_raw))
            sm_norm_i = float(pol.static_margin_norm)
            half_rho_s = 0.5 * rho * s_ref
            half_b = 0.5 * b_ref
            half_c = 0.5 * c_ref
            cl_p_amp = 2.0 * (cl_mx / 0.77) * 0.90
            if cl_p_amp > 2.0:
                cl_p_amp = 2.0
            p_num = 0.9 * sqrt(cl_p * cn_r if cl_p * cn_r > 0.0 else 0.0)

            inert_i = inertias_kg_m2[i] if inertias_kg_m2 is not None else None
            if inert_i is not None:
                ixx_i = float(inert_i[0]) if float(inert_i[0]) > 1.0e-7 else 1.0e-7
                iyy_i = float(inert_i[1]) if float(inert_i[1]) > 1.0e-7 else 1.0e-7
                izz_i = float(inert_i[2]) if float(inert_i[2]) > 1.0e-7 else 1.0e-7
            else:
                m_raw = float(masses_kg[i])
                ixx_d = m_raw * (b_ref * b_ref) / 12.0
                iyy_d = m_raw * (b_ref * b_ref + c_ref * c_ref) / 12.0
                izz_d = m_raw * (c_ref * c_ref) / 12.0
                ixx_i = ixx_d if ixx_d > 1.0e-7 else 1.0e-7
                iyy_i = iyy_d if iyy_d > 1.0e-7 else 1.0e-7
                izz_i = izz_d if izz_d > 1.0e-7 else 1.0e-7
            prod_i = inertia_products_kg_m2[i] if inertia_products_kg_m2 is not None else None
            if prod_i is not None:
                ixy_i, ixz_i, iyz_i = float(prod_i[0]), float(prod_i[1]), float(prod_i[2])
            else:
                ixy_i = ixz_i = iyz_i = 0.0
            Im, Ii = _safe_symmetric_inertia_inv(ixx_i, iyy_i, izz_i, ixy_i, ixz_i, iyz_i)
            ii00, ii11, ii22 = float(Ii[0, 0]), float(Ii[1, 1]), float(Ii[2, 2])

            lp_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cl_p) * fabs(ii00)
            lq_c = 0.25 * rho * s_ref * c_ref * c_ref * (fabs(cm_q) + fabs(cm_ad)) * fabs(ii22)
            lr_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cn_r) * fabs(ii11)
            wp_c = sqrt(half_rho_s * c_ref * fabs(cm_a) * fabs(ii22))
            wy_c = sqrt(half_rho_s * b_ref * fabs(cn_b) * fabs(ii11))
            lam_rate_dt = max(lp_c, lq_c, lr_c, wp_c, wy_c) * dt

            pitch_i = float(launch_pitches_deg[i]) if launch_pitches_deg is not None else 0.0
            roll_i = float(launch_rolls_deg[i]) if launch_rolls_deg is not None else 0.0
            yaw_i = float(launch_yaws_deg[i]) if launch_yaws_deg is not None else 0.0
            alt_i = float(launch_altitudes_m[i]) if launch_altitudes_m is not None else 1.5
            phi0, th0, psi0 = radians(roll_i), radians(pitch_i), radians(yaw_i)
            r0 = _rotation_body_to_world(phi0, th0, psi0)
            q0 = _quat_from_euler(phi0, th0, psi0)
            v_launch = float(launch_speeds_mps[i])

            if winds_mps is not None:
                bwx, bwy, bwz = float(winds_mps[i][0]), float(winds_mps[i][1]), float(winds_mps[i][2])
            else:
                bwx = bwy = bwz = 0.0
            g_amp = float(gust_intensities[i]) if gust_intensities is not None else 0.0
            gs1_y = gs1_z = gs2_y = gs2_z = gx = gy = gz = rg_s = 0.0
            has_noise = 0
            noise_ptr = null_dbl_ptr
            if g_amp > 0.0:
                seed_i = int(seeds[i]) if seeds is not None else (42 + i)
                rng_i = np.random.default_rng(seed_i)
                iz = rng_i.standard_normal(6)
                gx = g_amp * float(iz[0])
                gs1_y = g_amp * float(iz[1])
                gs2_y = 0.5 * g_amp * (float(iz[1]) + float(iz[2]))
                gy = d_c1 * gs1_y + d_c2 * gs2_y
                gs1_z = g_amp * float(iz[3])
                gs2_z = 0.5 * g_amp * (float(iz[3]) + float(iz[4]))
                gz = d_c1 * gs1_z + d_c2 * gs2_z
                rg_s = g_amp * float(iz[5])
                n_arr = np.ascontiguousarray(rng_i.standard_normal((steps, 4)), dtype=np.float64)
                noise_buffers.append(n_arr)
                noise_ptr = n_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                has_noise = 1

            tp = params_arr[i]
            tp.rho = rho
            tp.g = g
            tp.dt = dt
            tp.steps = steps
            tp.enable_ground_effect = ge_flag
            tp.has_noise = has_noise
            tp.inv_m = inv_m
            tp.s_ref = s_ref
            tp.c_ref = c_ref
            tp.b_ref = b_ref
            tp.half_rho_s = half_rho_s
            tp.half_b = half_b
            tp.half_c = half_c
            tp.b_ge_safe = b_ref if b_ref > 0.02 else 0.02
            tp.cl0 = cl0
            tp.cl_a = cl_a
            tp.cd0 = cd0
            tp.ind_k = ind_k
            tp.cm0 = cm0
            tp.cm_a = cm_a
            tp.cl_mx = cl_mx
            tp.cl_mx_nan = cl_mx_nan
            tp.a_st = a_st
            tp.inv_st = inv_st
            tp.pkv = pkv
            tp.ref_v = ref_v
            tp.cd0_e = cd0_e
            tp.cl_p = cl_p
            tp.cm_q = cm_q
            tp.cm_ad = cm_ad
            tp.cn_r = cn_r
            tp.cl_b = cl_b
            tp.cn_b = cn_b
            tp.cy_b = cy_b
            tp.cl_r0 = cl_r0
            tp.cn_y0 = cn_y0
            tp.x_ac_v = x_ac_v
            tp.sm_p = sm_p
            tp.sm_norm_i = sm_norm_i
            tp.cl_p_amp = cl_p_amp
            tp.p_num = p_num
            tp.lam_rate_dt = lam_rate_dt
            tp.im00, tp.im01, tp.im02 = float(Im[0, 0]), float(Im[0, 1]), float(Im[0, 2])
            tp.im10, tp.im11, tp.im12 = float(Im[1, 0]), float(Im[1, 1]), float(Im[1, 2])
            tp.im20, tp.im21, tp.im22 = float(Im[2, 0]), float(Im[2, 1]), float(Im[2, 2])
            tp.ii00, tp.ii01, tp.ii02 = ii00, float(Ii[0, 1]), float(Ii[0, 2])
            tp.ii10, tp.ii11, tp.ii12 = float(Ii[1, 0]), ii11, float(Ii[1, 2])
            tp.ii20, tp.ii21, tp.ii22 = float(Ii[2, 0]), float(Ii[2, 1]), ii22
            tp.px, tp.py, tp.pz = 0.0, alt_i, 0.0
            tp.vwx = float(r0[0, 0]) * v_launch
            tp.vwy = float(r0[1, 0]) * v_launch
            tp.vwz = float(r0[2, 0]) * v_launch
            tp.qw, tp.qx, tp.qy, tp.qz = float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])
            tp.max_roll_init = fabs(roll_i)
            tp.bwx, tp.bwy, tp.bwz = bwx, bwy, bwz
            tp.g_amp = g_amp
            tp.gx, tp.gy, tp.gz = gx, gy, gz
            tp.gs1_y, tp.gs1_z = gs1_y, gs1_z
            tp.gs2_y, tp.gs2_z = gs2_y, gs2_z
            tp.rg_s = rg_s
            tp.noise_ptr = noise_ptr

        native_lib.simulate_trajectories_c99(B, params_arr, results_arr)

        summaries: List[FlightSummary] = []
        for i in range(B):
            res = results_arr[i]
            div_b = bool(res.diverged)
            crash_b = bool(res.crashed)
            land_b = bool(res.landed)
            st = "diverged" if div_b else ("crashed" if crash_b else ("landed" if land_b else "timeout"))
            summaries.append(
                FlightSummary(
                    flight_time_s=float(res.flight_time_s),
                    distance_m=float(res.distance_m),
                    max_altitude_m=float(res.max_altitude_m),
                    max_ld_ratio=float(res.max_ld_ratio),
                    steady_glide_fraction=float(res.steady_glide_fraction),
                    stability=float(res.stability),
                    max_abs_roll_deg=float(res.max_abs_roll_deg),
                    ground_skim_fraction=float(res.ground_skim_fraction),
                    landed=land_b,
                    crashed=crash_b,
                    diverged=div_b,
                    status=st,
                    landing_vy_mps=float(res.landing_vy_mps),
                )
            )
        return summaries

    def _simulate_batch_cpu_scalar(
        self,
        B: int,
        steps: int,
        dt: float,
        polars: Sequence[VLMPolar],
        masses_kg: Sequence[float],
        launch_speeds_mps: Sequence[float],
        launch_pitches_deg: Optional[Sequence[float]],
        launch_rolls_deg: Optional[Sequence[float]],
        launch_yaws_deg: Optional[Sequence[float]],
        launch_altitudes_m: Optional[Sequence[float]],
        winds_mps: Optional[Sequence[Tuple[float, float, float]]],
        gust_intensities: Optional[Sequence[float]],
        seeds: Optional[Sequence[int]],
        inertias_kg_m2: Optional[Sequence[Optional[Tuple[float, float, float]]]],
        inertia_products_kg_m2: Optional[Sequence[Optional[Tuple[float, float, float]]]],
        enable_ground_effect: bool = True,
    ) -> List[FlightSummary]:
        sqrt = math.sqrt
        sin = math.sin
        cos = math.cos
        tan = math.tan
        atan2 = math.atan2
        asin = math.asin
        exp = math.exp
        ceil = math.ceil
        isfinite = math.isfinite
        isnan = math.isnan
        fabs = math.fabs
        radians = math.radians
        hypot = math.hypot
        rho = self.rho
        g = self.g
        deg_per_rad = 180.0 / math.pi
        d_c1 = sqrt(1.5)
        d_c2 = (1.0 - sqrt(3.0)) / sqrt(2.0)
        a_blend = radians(45.0)
        four_dt = 4.0 * dt
        summaries: List[FlightSummary] = []

        for i in range(B):
            pol = polars[i]
            m_val = float(masses_kg[i])
            if m_val < 1.0e-4:
                m_val = 1.0e-4
            inv_m = 1.0 / m_val
            s_ref = float(pol.ref_area_m2)
            c_ref = float(pol.ref_chord_m)
            b_ref = float(pol.ref_span_m)
            cl0 = float(pol.cl0)
            cl_a = float(pol.cl_alpha)
            cd0 = float(pol.cd0)
            ind_k = float(pol.induced_k)
            cm0 = float(pol.cm0)
            cm_a = float(pol.cm_alpha)
            cl_mx = float(pol.cl_max)
            cl_mx_nan = isnan(cl_mx)
            a_st = radians(float(pol.stall_alpha_deg))
            inv_st = 1.0 / (a_blend - a_st if (a_blend - a_st) > 1.0e-6 else 1.0e-6)
            pkv = float(getattr(pol, "polhamus_kv", 0.0))
            pcm = float(getattr(pol, "polhamus_cm_coeff", 0.08))
            ref_v = float(getattr(pol, "ref_speed_mps", 8.0))
            if ref_v < 1.5:
                ref_v = 1.5
            cd0_e = float(getattr(pol, "cd0_re_exp", 0.35))
            cl_p = float(getattr(pol, "cl_p", -0.50))
            cm_q = float(getattr(pol, "cm_q", -0.95))
            cm_ad = float(getattr(pol, "cm_alpha_dot", -0.20))
            cn_r = float(getattr(pol, "cn_r", -0.22))
            if pol.cl_beta is not None:
                cl_b = float(pol.cl_beta)
            else:
                dih_r = radians(float(pol.dihedral_deg))
                cl_b = -0.8 * (dih_r if dih_r > -0.25 else -0.25)
            cn_b = float(pol.cn_beta)
            cy_b = float(pol.cy_beta)
            cl_r0 = float(pol.cl_roll0)
            cn_y0 = float(pol.cn_yaw0)
            x_ac_v = cm_a / (cl_a if cl_a > 0.2 else 0.2) + pcm
            sm_raw = -cm_a / (cl_a if cl_a > 0.2 else 0.2) / 0.18
            sm_p = 0.0 if cm_a >= 0.0 else (0.0 if sm_raw < 0.0 else (1.0 if sm_raw > 1.0 else sm_raw))
            sm_norm_i = float(pol.static_margin_norm)
            half_rho_s = 0.5 * rho * s_ref
            half_b = 0.5 * b_ref
            half_c = 0.5 * c_ref
            cl_p_amp = 2.0 * (cl_mx / 0.77) * 0.90
            if cl_p_amp > 2.0:
                cl_p_amp = 2.0
            p_num = 0.9 * sqrt(cl_p * cn_r if cl_p * cn_r > 0.0 else 0.0)

            inert_i = inertias_kg_m2[i] if inertias_kg_m2 is not None else None
            if inert_i is not None:
                ixx_i = float(inert_i[0]) if float(inert_i[0]) > 1.0e-7 else 1.0e-7
                iyy_i = float(inert_i[1]) if float(inert_i[1]) > 1.0e-7 else 1.0e-7
                izz_i = float(inert_i[2]) if float(inert_i[2]) > 1.0e-7 else 1.0e-7
            else:
                m_raw = float(masses_kg[i])
                ixx_d = m_raw * (b_ref * b_ref) / 12.0
                iyy_d = m_raw * (b_ref * b_ref + c_ref * c_ref) / 12.0
                izz_d = m_raw * (c_ref * c_ref) / 12.0
                ixx_i = ixx_d if ixx_d > 1.0e-7 else 1.0e-7
                iyy_i = iyy_d if iyy_d > 1.0e-7 else 1.0e-7
                izz_i = izz_d if izz_d > 1.0e-7 else 1.0e-7
            prod_i = inertia_products_kg_m2[i] if inertia_products_kg_m2 is not None else None
            if prod_i is not None:
                ixy_i, ixz_i, iyz_i = float(prod_i[0]), float(prod_i[1]), float(prod_i[2])
            else:
                ixy_i = ixz_i = iyz_i = 0.0
            Im, Ii = _safe_symmetric_inertia_inv(ixx_i, iyy_i, izz_i, ixy_i, ixz_i, iyz_i)
            im00, im01, im02 = float(Im[0, 0]), float(Im[0, 1]), float(Im[0, 2])
            im10, im11, im12 = float(Im[1, 0]), float(Im[1, 1]), float(Im[1, 2])
            im20, im21, im22 = float(Im[2, 0]), float(Im[2, 1]), float(Im[2, 2])
            ii00, ii01, ii02 = float(Ii[0, 0]), float(Ii[0, 1]), float(Ii[0, 2])
            ii10, ii11, ii12 = float(Ii[1, 0]), float(Ii[1, 1]), float(Ii[1, 2])
            ii20, ii21, ii22 = float(Ii[2, 0]), float(Ii[2, 1]), float(Ii[2, 2])

            # Hoisted loop-invariant stiffness rate multiplier (exact linear scaling with va_n)
            lp_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cl_p) * fabs(ii00)
            lq_c = 0.25 * rho * s_ref * c_ref * c_ref * (fabs(cm_q) + fabs(cm_ad)) * fabs(ii22)
            lr_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cn_r) * fabs(ii11)
            wp_c = sqrt(half_rho_s * c_ref * fabs(cm_a) * fabs(ii22))
            wy_c = sqrt(half_rho_s * b_ref * fabs(cn_b) * fabs(ii11))
            lam_rate_dt = max(lp_c, lq_c, lr_c, wp_c, wy_c) * dt

            pitch_i = float(launch_pitches_deg[i]) if launch_pitches_deg is not None else 0.0
            roll_i = float(launch_rolls_deg[i]) if launch_rolls_deg is not None else 0.0
            yaw_i = float(launch_yaws_deg[i]) if launch_yaws_deg is not None else 0.0
            alt_i = float(launch_altitudes_m[i]) if launch_altitudes_m is not None else 1.5
            phi0, th0, psi0 = radians(roll_i), radians(pitch_i), radians(yaw_i)
            r0 = _rotation_body_to_world(phi0, th0, psi0)
            q0 = _quat_from_euler(phi0, th0, psi0)
            v_launch = float(launch_speeds_mps[i])
            px, py, pz = 0.0, alt_i, 0.0
            vwx, vwy, vwz = float(r0[0, 0]) * v_launch, float(r0[1, 0]) * v_launch, float(r0[2, 0]) * v_launch
            qw, qx, qy, qz = float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])
            p = q = r = 0.0

            if winds_mps is not None:
                bwx, bwy, bwz = float(winds_mps[i][0]), float(winds_mps[i][1]), float(winds_mps[i][2])
            else:
                bwx = bwy = bwz = 0.0
            g_amp = float(gust_intensities[i]) if gust_intensities is not None else 0.0
            gs1_y = gs1_z = gs2_y = gs2_z = gx = gy = gz = rg_s = 0.0
            noise_i: Optional[List[List[float]]] = None
            if g_amp > 0.0:
                seed_i = int(seeds[i]) if seeds is not None else (42 + i)
                rng_i = np.random.default_rng(seed_i)
                iz = rng_i.standard_normal(6)
                gx = g_amp * float(iz[0])
                gs1_y = g_amp * float(iz[1])
                gs2_y = 0.5 * g_amp * (float(iz[1]) + float(iz[2]))
                gy = d_c1 * gs1_y + d_c2 * gs2_y
                gs1_z = g_amp * float(iz[3])
                gs2_z = 0.5 * g_amp * (float(iz[3]) + float(iz[4]))
                gz = d_c1 * gs1_z + d_c2 * gs2_z
                rg_s = g_amp * float(iz[5])
                noise_i = rng_i.standard_normal((steps, 4)).tolist()

            flight_t = 0.0
            max_alt = alt_i
            max_roll = fabs(roll_i)
            steady_s = 0
            steady_ld = 0.0
            skim_s = 0
            tot_s = 0
            landed = False
            crashed = False
            diverged = False
            landing_vy_s = 0.0
            b_ge_safe = b_ref if b_ref > 0.02 else 0.02

            def _d(
                spy: float,
                svx: float, svy: float, svz: float,
                sqw: float, sqx: float, sqy: float, sqz: float,
                sp: float, sq: float, sr: float,
                wx: float, wy: float, wz: float, rg: float,
            ) -> Tuple[float, ...]:
                qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz)
                inv_qn = 1.0 / (qn if qn >= 1.0e-12 else 1.0e-12)
                nw, nx, ny, nz = sqw * inv_qn, sqx * inv_qn, sqy * inv_qn, sqz * inv_qn
                nx2, ny2, nz2 = nx * nx, ny * ny, nz * nz
                r00 = 1.0 - 2.0 * (ny2 + nz2)
                r01 = 2.0 * (nx * ny - nw * nz)
                r02 = 2.0 * (nx * nz + nw * ny)
                r10 = 2.0 * (nx * ny + nw * nz)
                r11 = 1.0 - 2.0 * (nx2 + nz2)
                r12 = 2.0 * (ny * nz - nw * nx)
                r20 = 2.0 * (nx * nz - nw * ny)
                r21 = 2.0 * (ny * nz + nw * nx)
                r22 = 1.0 - 2.0 * (nx2 + ny2)
                vax, vay, vaz = svx - wx, svy - wy, svz - wz
                vx = r00 * vax + r10 * vay + r20 * vaz
                vy = r01 * vax + r11 * vay + r21 * vaz
                vz = r02 * vax + r12 * vay + r22 * vaz
                vxy2 = vx * vx + vy * vy
                spd = sqrt(vxy2 + vz * vz)
                mov = spd >= 0.15
                s_spd = spd if mov else 1.0
                inv_s_spd = 1.0 / s_spd
                vx_s = vx if (fabs(vx) > 1.0e-6 or fabs(vy) > 1.0e-6) else 1.0e-6
                alpha = atan2(-vy, vx_s)
                b_arg = vz * inv_s_spd
                beta = asin(-0.999 if b_arg < -0.999 else (0.999 if b_arg > 0.999 else b_arg))
                ts = (fabs(alpha) - a_st) * inv_st
                ts = 0.0 if ts < 0.0 else (1.0 if ts > 1.0 else ts)
                ws = ts * ts * (3.0 - 2.0 * ts)
                sa, ca = sin(alpha), cos(alpha)
                re_r = (ref_v / (1.5 if s_spd < 1.5 else s_spd)) ** cd0_e
                cd0_d = cd0 * (0.70 if re_r < 0.70 else (1.85 if re_r > 1.85 else re_r))

                # Inlined evaluate_attached_aero_scalar (bit-identical SSOT)
                cl_lin = cl0 + cl_a * alpha
                cm_lin = cm0 + cm_a * alpha
                cl_v_raw = pkv * (sa * sa) * fabs(ca) * (1.0 if alpha >= 0.0 else -1.0)
                if cl_mx_nan:
                    cl_a_ = cd_a_ = cm_a_ = float("nan")
                else:
                    cl_raw = cl_lin + cl_v_raw
                    cl_a_ = -cl_mx if cl_raw < -cl_mx else (cl_mx if cl_raw > cl_mx else cl_raw)
                    abs_raw = fabs(cl_raw)
                    sat_sc = (fabs(cl_a_) / (abs_raw if abs_raw > 1.0e-12 else 1.0e-12)) if abs_raw > cl_mx else 1.0
                    cl_lin_eff = cl_lin * sat_sc
                    cl_v = cl_v_raw * sat_sc
                    a_cl = -1.2 if alpha < -1.2 else (1.2 if alpha > 1.2 else alpha)
                    if enable_ground_effect:
                        h_ge_s = spy if spy > 0.01 else 0.01
                        r_ge_s = 16.0 * h_ge_s / b_ge_safe
                        r_ge2_s = r_ge_s * r_ge_s
                        k_ge_s = r_ge2_s / (1.0 + r_ge2_s)
                        if k_ge_s < 0.35:
                            k_ge_s = 0.35
                        ind_k_eff = ind_k * k_ge_s
                    else:
                        ind_k_eff = ind_k
                    cd_a_ = cd0_d + ind_k_eff * (cl_lin_eff * cl_lin_eff) + fabs(cl_v_raw * tan(a_cl))
                    cm_a_ = cm_lin * sat_sc + x_ac_v * cl_v

                one_m_ws = 1.0 - ws
                cl = one_m_ws * cl_a_ + ws * (cl_p_amp * sa * ca * fabs(ca))
                cd_t = one_m_ws * cd_a_ + ws * (cd0_d + 2.0 * sa * sa)
                cd = cd0_d if cd_t < cd0_d else cd_t
                if cd < 0.01:
                    cd = 0.01
                cm_st = one_m_ws * cm_a_ + ws * (-0.35 * sm_p * sa)
                q_s = half_rho_s * spd * spd if mov else 0.0
                vhx, vhy, vhz = vx * inv_s_spd, vy * inv_s_spd, vz * inv_s_spd
                vxy = sqrt(vxy2)
                if vxy > 1.0e-6:
                    inv_vxy = 1.0 / vxy
                    lx = -vy * inv_vxy
                    ly = vx * inv_vxy
                    sx = -vhz * ly
                    sy = vhz * lx
                    sz = vhx * ly - vhy * lx
                    sn = sqrt(sx * sx + sy * sy + sz * sz)
                    inv_sn = 1.0 / (sn if sn >= 1.0e-9 else 1.0e-9)
                    cy_f = cy_b * beta * inv_sn
                    fbx = q_s * (-cd * vhx + cl * lx + cy_f * sx)
                    fby = q_s * (-cd * vhy + cl * ly + cy_f * sy)
                    fbz = q_s * (-cd * vhz + cy_f * sz)
                else:
                    fbx = q_s * (-cd * vhx)
                    fby = q_s * (-cd * vhy + cl)
                    fbz = q_s * (-cd * vhz + cy_b * beta)

                p_hat = (sp + rg) * half_b * inv_s_spd
                y_hat = sq * half_b * inv_s_spd
                pt_hat = sr * half_c * inv_s_spd
                if mov:
                    ad_r = (-vx * (fby * inv_m - r11 * g + sp * vz - sr * vx) + vy * (fbx * inv_m - r10 * g + sr * vy - sq * vz)) / (0.25 if vxy2 < 0.25 else vxy2)
                    ad_c = -25.0 if ad_r < -25.0 else (25.0 if ad_r > 25.0 else ad_r)
                    ad_hat = ad_c * half_c * inv_s_spd
                else:
                    ad_hat = 0.0

                p_sc = p_num / (0.0625 * fabs(cl) + 1.0e-12)
                if p_sc > 1.0:
                    p_sc = 1.0
                hx = im00 * sp + im01 * sq + im02 * sr
                hy = im10 * sp + im11 * sq + im12 * sr
                hz = im20 * sp + im21 * sq + im22 * sr
                q_sb = q_s * b_ref
                rx = q_sb * (cl_r0 + cl_b * beta + cl_p * p_hat - 0.25 * cl * p_sc * y_hat) - (sq * hz - sr * hy)
                ry = q_sb * (cn_y0 + cn_b * beta + cn_r * y_hat + 0.125 * cl * p_sc * p_hat) - (sr * hx - sp * hz)
                rz = q_s * c_ref * (cm_st + cm_q * pt_hat + cm_ad * ad_hat) - (sp * hy - sq * hx)
                return (
                    svx, svy, svz,
                    (r00 * fbx + r01 * fby + r02 * fbz) * inv_m,
                    (r10 * fbx + r11 * fby + r12 * fbz) * inv_m - g,
                    (r20 * fbx + r21 * fby + r22 * fbz) * inv_m,
                    0.5 * (-nx * sp - ny * sq - nz * sr),
                    0.5 * (nw * sp + ny * sr - nz * sq),
                    0.5 * (nw * sq - nx * sr + nz * sp),
                    0.5 * (nw * sr + nx * sq - ny * sp),
                    ii00 * rx + ii01 * ry + ii02 * rz,
                    ii10 * rx + ii11 * ry + ii12 * rz,
                    ii20 * rx + ii21 * ry + ii22 * rz,
                    cl / (1.0e-6 if cd < 1.0e-6 else cd),
                    alpha,
                    vx,
                )

            for step_idx in range(steps):
                rg = 0.0
                if noise_i is not None:
                    ni = noise_i[step_idx]
                    d_vx, d_vy, d_vz = vwx - bwx, vwy - bwy, vwz - bwz
                    va_g = sqrt(d_vx * d_vx + d_vy * d_vy + d_vz * d_vz)
                    va_gs = 1.5 if va_g < 1.5 else va_g
                    tau_u = 3.0 / va_gs
                    tau_vw = 1.5 / va_gs
                    du = exp(-dt / (four_dt if tau_u < four_dt else tau_u))
                    dvw = exp(-dt / (four_dt if tau_vw < four_dt else tau_vw))
                    su_g = sqrt(0.0 if 1.0 - du * du < 0.0 else 1.0 - du * du) * g_amp
                    svw_g = sqrt(0.0 if 1.0 - dvw * dvw < 0.0 else 1.0 - dvw * dvw) * g_amp
                    one_m_dvw = 1.0 - dvw
                    gx = du * gx + su_g * ni[0]
                    gs1_y = dvw * gs1_y + svw_g * ni[1]
                    gs1_z = dvw * gs1_z + svw_g * ni[2]
                    rg_s = dvw * rg_s + svw_g * ni[3]
                    gs2_y = dvw * gs2_y + one_m_dvw * gs1_y
                    gs2_z = dvw * gs2_z + one_m_dvw * gs1_z
                    rg = 0.25 * rg_s / 1.5
                    gy = d_c1 * gs1_y + d_c2 * gs2_y
                    gz = d_c1 * gs1_z + d_c2 * gs2_z
                wx, wy, wz = bwx + gx, bwy + gy, bwz + gz
                dvx_n, dvy_n, dvz_n = vwx - wx, vwy - wy, vwz - wz
                va_n = sqrt(dvx_n * dvx_n + dvy_n * dvy_n + dvz_n * dvz_n)
                l_dt = lam_rate_dt * va_n
                n_sub = 1 if l_dt <= 1.5 else (128 if l_dt >= 192.0 else (2 if isnan(l_dt) else max(2, min(128, ceil(l_dt / 1.5)))))
                inv_ns = 1.0 / float(n_sub)
                sdt = dt * inv_ns
                h = 0.5 * sdt
                c6 = sdt / 6.0
                ld1 = alpha1 = vx1 = 0.0
                px0, pz0 = px, pz
                for sub_idx in range(n_sub):
                    k1 = _d(py, vwx, vwy, vwz, qw, qx, qy, qz, p, q, r, wx, wy, wz, rg)
                    k2 = _d(py + h * k1[1], vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5], qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9], p + h * k1[10], q + h * k1[11], r + h * k1[12], wx, wy, wz, rg)
                    k3 = _d(py + h * k2[1], vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5], qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9], p + h * k2[10], q + h * k2[11], r + h * k2[12], wx, wy, wz, rg)
                    k4 = _d(py + sdt * k3[1], vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5], qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9], p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12], wx, wy, wz, rg)
                    if sub_idx == 0:
                        ld1, alpha1, vx1 = k1[13], k1[14], k1[15]
                    px += c6 * (k1[0] + 2.0 * (k2[0] + k3[0]) + k4[0])
                    py += c6 * (k1[1] + 2.0 * (k2[1] + k3[1]) + k4[1])
                    pz += c6 * (k1[2] + 2.0 * (k2[2] + k3[2]) + k4[2])
                    vwx += c6 * (k1[3] + 2.0 * (k2[3] + k3[3]) + k4[3])
                    vwy += c6 * (k1[4] + 2.0 * (k2[4] + k3[4]) + k4[4])
                    vwz += c6 * (k1[5] + 2.0 * (k2[5] + k3[5]) + k4[5])
                    qw += c6 * (k1[6] + 2.0 * (k2[6] + k3[6]) + k4[6])
                    qx += c6 * (k1[7] + 2.0 * (k2[7] + k3[7]) + k4[7])
                    qy += c6 * (k1[8] + 2.0 * (k2[8] + k3[8]) + k4[8])
                    qz += c6 * (k1[9] + 2.0 * (k2[9] + k3[9]) + k4[9])
                    p += c6 * (k1[10] + 2.0 * (k2[10] + k3[10]) + k4[10])
                    q += c6 * (k1[11] + 2.0 * (k2[11] + k3[11]) + k4[11])
                    r += c6 * (k1[12] + 2.0 * (k2[12] + k3[12]) + k4[12])
                    qn2 = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                    inv_qn2 = 1.0 / (qn2 if qn2 >= 1.0e-12 else 1.0e-12)
                    qw *= inv_qn2
                    qx *= inv_qn2
                    qy *= inv_qn2
                    qz *= inv_qn2
                vn = sqrt(vwx * vwx + vwy * vwy + vwz * vwz)
                if not isfinite(px + py + pz + vwx + vwy + vwz + qw + qx + qy + qz + p + q + r) or vn > 80.0 or sqrt(p * p + q * q + r * r) > 90.0:
                    diverged = True
                    px, pz = px0, pz0
                    break
                flight_t += dt
                tot_s += 1
                if py > max_alt:
                    max_alt = py
                r10s = 2.0 * (qx * qy + qw * qz)
                r11s = 1.0 - 2.0 * (qx * qx + qz * qz)
                r12s = 2.0 * (qy * qz - qw * qx)
                r_deg = fabs(atan2(-r12s, r11s)) * deg_per_rad
                p_deg = fabs(asin(-1.0 if r10s < -1.0 else (1.0 if r10s > 1.0 else r10s))) * deg_per_rad
                if r_deg > max_roll:
                    max_roll = r_deg
                if py < 0.15:
                    skim_s += 1
                if fabs(alpha1) * deg_per_rad < 15.0 and r_deg < 35.0 and p_deg < 35.0 and vx1 > 1.0:
                    steady_s += 1
                    steady_ld += 0.0 if ld1 < 0.0 else (25.0 if ld1 > 25.0 else ld1)
                if py <= 0.0:
                    is_crash = vn > 20.0 or p_deg > 45.0 or r_deg > 85.0 or vwy < -4.0
                    landing_vy_s = vwy
                    crashed = is_crash
                    landed = not is_crash
                    py = 0.0
                    break
            s_frac = steady_s / float(tot_s or 1)
            summaries.append(
                FlightSummary(
                    flight_time_s=flight_t,
                    distance_m=hypot(px, pz),
                    max_altitude_m=max_alt,
                    max_ld_ratio=(steady_ld / steady_s if steady_s > 0 else 0.0),
                    steady_glide_fraction=s_frac,
                    stability=max(0.0, min(1.0, 0.5 * sm_norm_i + 0.3 * s_frac + 0.2 * max(0.0, 1.0 - max_roll / 90.0))),
                    max_abs_roll_deg=max_roll,
                    ground_skim_fraction=skim_s / float(tot_s or 1),
                    landed=landed,
                    crashed=crashed,
                    diverged=diverged,
                    status=("diverged" if diverged else ("crashed" if crashed else ("landed" if landed else "timeout"))),
                    landing_vy_mps=landing_vy_s,
                )
            )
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
        enable_ground_effect: Optional[bool] = None,
        use_native: Optional[bool] = None,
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
            enable_ground_effect=enable_ground_effect,
            use_native=use_native,
        )[0]
