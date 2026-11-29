"""Minimal, energy-passive 6-DoF RK4 flight integrator driven by VLM polars.

Uses singularity-free unit quaternions ``q = (qw, qx, qy, qz)`` for rigid-body
attitude kinematics (eliminating gimbal lock and Euler ``cos(theta)`` clamping).
Supports both single-trajectory ``simulate(...)`` and vectorized / GPU-accelerated
``simulate_batch(...)`` on NumPy (CPU) or CuPy (CUDA GPU) via ``milcy.aero.backend``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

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


def quaternion_from_euler(phi: float, theta: float, psi: float) -> Tuple[float, float, float, float]:
    """Convert Euler angles (phi, theta, psi) to unit quaternion (qw, qx, qy, qz) for R = R_y(psi) @ R_z(theta) @ R_x(phi)."""
    cp, sp = math.cos(0.5 * phi), math.sin(0.5 * phi)
    ct, st = math.cos(0.5 * theta), math.sin(0.5 * theta)
    cy, sy = math.cos(0.5 * psi), math.sin(0.5 * psi)

    # q = q_y(psi) * q_z(theta) * q_x(phi)
    # First q_yz = (cy, 0, sy, 0) * (ct, 0, 0, st) = (cy*ct, sy*st, sy*ct, cy*st)
    w_yz = cy * ct
    x_yz = sy * st
    y_yz = sy * ct
    z_yz = cy * st

    # Then q = q_yz * (cp, sp, 0, 0)
    qw = w_yz * cp - x_yz * sp
    qx = w_yz * sp + x_yz * cp
    qy = y_yz * cp + z_yz * sp
    qz = z_yz * cp - y_yz * sp
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 1.0e-15:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / norm
    return (qw * inv, qx * inv, qy * inv, qz * inv)


def rotation_matrix_from_quaternion(q: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion (qw, qx, qy, qz) to 3x3 body-to-world rotation matrix."""
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 1.0e-15:
        return np.eye(3, dtype=float)
    inv = 1.0 / norm
    w, x, y, z = qw * inv, qx * inv, qy * inv, qz * inv
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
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


class LightweightFlight6DoF:
    """Vectorized, energy-passive quaternion 6-DoF RK4 trajectory integrator (CPU NumPy / CUDA CuPy)."""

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
    ) -> List[FlightSummary]:
        """Integrate B 6-DoF flights simultaneously as (B, 13) quaternion state tensors on CPU or CUDA GPU."""
        B = len(polars)
        if B == 0:
            return []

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
        cm_q_arr = xp.asarray([float(getattr(p, "cm_q", -0.95)) for p in polars], dtype=xp.float64)
        cl_p_arr = xp.asarray([float(getattr(p, "cl_p", -0.50)) for p in polars], dtype=xp.float64)
        cn_r_arr = xp.asarray([float(getattr(p, "cn_r", -0.22)) for p in polars], dtype=xp.float64)
        ref_speed_arr = xp.asarray([max(float(getattr(p, "ref_speed_mps", 8.0)), 1.5) for p in polars], dtype=xp.float64)
        cd0_re_exp_arr = xp.asarray([float(getattr(p, "cd0_re_exp", 0.35)) for p in polars], dtype=xp.float64)
        sm_norm = np.asarray([p.static_margin_norm for p in polars], dtype=np.float64)

        dihedral_rad_np = np.radians(np.asarray([p.dihedral_deg for p in polars], dtype=np.float64))
        cl_beta_list = [
            float(p.cl_beta) if p.cl_beta is not None else float(-0.15 - 0.8 * max(float(dihedral_rad_np[i]), -0.1))
            for i, p in enumerate(polars)
        ]
        cl_beta = xp.asarray(cl_beta_list, dtype=xp.float64)
        cn_beta = xp.asarray([float(p.cn_beta) for p in polars], dtype=xp.float64)
        cy_beta = xp.asarray([float(p.cy_beta) for p in polars], dtype=xp.float64)

        ixx_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_span_m for p in polars]) ** 2) / 12.0, 1.0e-7)
        iyy_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_span_m for p in polars]) ** 2 + np.asarray([p.ref_chord_m for p in polars]) ** 2) / 12.0, 1.0e-7)
        izz_def = np.maximum(np.asarray(masses_kg, dtype=np.float64) * (np.asarray([p.ref_chord_m for p in polars]) ** 2) / 12.0, 1.0e-7)
        if inertias_kg_m2 is not None:
            ixx_arr: List[float] = []
            iyy_arr: List[float] = []
            izz_arr: List[float] = []
            for i in range(B):
                inert_i = inertias_kg_m2[i]
                if inert_i is not None:
                    ixx_arr.append(max(float(inert_i[0]), 1.0e-7))
                    iyy_arr.append(max(float(inert_i[1]), 1.0e-7))
                    izz_arr.append(max(float(inert_i[2]), 1.0e-7))
                else:
                    ixx_arr.append(float(ixx_def[i]))
                    iyy_arr.append(float(iyy_def[i]))
                    izz_arr.append(float(izz_def[i]))
            ixx = xp.asarray(ixx_arr, dtype=xp.float64)
            iyy = xp.asarray(iyy_arr, dtype=xp.float64)
            izz = xp.asarray(izz_arr, dtype=xp.float64)
        else:
            ixx = xp.asarray(ixx_def, dtype=xp.float64)
            iyy = xp.asarray(iyy_def, dtype=xp.float64)
            izz = xp.asarray(izz_def, dtype=xp.float64)

        pitches = launch_pitches_deg if launch_pitches_deg is not None else [0.0] * B
        rolls = launch_rolls_deg if launch_rolls_deg is not None else [0.0] * B
        yaws = launch_yaws_deg if launch_yaws_deg is not None else [0.0] * B
        alts = launch_altitudes_m if launch_altitudes_m is not None else [1.5] * B
        winds = winds_mps if winds_mps is not None else [(0.0, 0.0, 0.0)] * B
        gusts = gust_intensities if gust_intensities is not None else [0.0] * B
        seed_list = seeds if seeds is not None else [42 + i for i in range(B)]

        # Initial state (B, 13): [x, y, z, vx_w, vy_w, vz_w, qw, qx, qy, qz, p, q, r]
        y0_np = np.zeros((B, 13), dtype=np.float64)
        for i in range(B):
            phi0 = math.radians(float(rolls[i]))
            th0 = math.radians(float(pitches[i]))
            psi0 = math.radians(float(yaws[i]))
            q0 = quaternion_from_euler(phi0, th0, psi0)
            r0 = rotation_matrix_from_quaternion(q0)
            y0_np[i, 0:3] = [0.0, float(alts[i]), 0.0]
            y0_np[i, 3:6] = r0 @ np.array([float(launch_speeds_mps[i]), 0.0, 0.0])
            y0_np[i, 6:10] = q0

        y = xp.asarray(y0_np, dtype=xp.float64)
        base_wind = xp.asarray(winds, dtype=xp.float64)
        gust_amp = xp.asarray(gusts, dtype=xp.float64)
        has_gust = bool(np.any(np.asarray(gusts, dtype=np.float64) > 0.0))
        gust_state = xp.zeros((B, 3), dtype=xp.float64)
        if has_gust:
            rngs = [np.random.default_rng(int(s)) for s in seed_list]
            # Pre-draw gust noise once to avoid per-step host-to-device transfers on CUDA
            noise_all = xp.asarray(
                np.stack([rng.standard_normal((steps, 3)) for rng in rngs], axis=1),
                dtype=xp.float64,
            )
        else:
            noise_all = None

        def deriv_batch(state, wind_vec):
            vel = state[:, 3:6]
            qw_raw = state[:, 6]
            qx_raw = state[:, 7]
            qy_raw = state[:, 8]
            qz_raw = state[:, 9]
            p = state[:, 10]
            q = state[:, 11]
            r = state[:, 12]

            # Normalize quaternion at each RK4 stage to keep R(q) strictly on SO(3)
            q_inv_norm = 1.0 / xp.maximum(
                xp.sqrt(qw_raw * qw_raw + qx_raw * qx_raw + qy_raw * qy_raw + qz_raw * qz_raw),
                1.0e-12,
            )
            qw = qw_raw * q_inv_norm
            qx = qx_raw * q_inv_norm
            qy = qy_raw * q_inv_norm
            qz = qz_raw * q_inv_norm

            # Singularity-free quaternion kinematics: dq/dt = 0.5 * q (*) (0, p, q, r)
            dqw = 0.5 * (-qx * p - qy * q - qz * r)
            dqx = 0.5 * (qw * p + qy * r - qz * q)
            dqy = 0.5 * (qw * q - qx * r + qz * p)
            dqz = 0.5 * (qw * r + qx * q - qy * p)

            # Body-to-world rotation matrix R(q)
            xx, yy, zz = qx * qx, qy * qy, qz * qz
            xy, xz, yz = qx * qy, qx * qz, qy * qz
            wx, wy, wz = qw * qx, qw * qy, qw * qz

            r00 = 1.0 - 2.0 * (yy + zz)
            r01 = 2.0 * (xy - wz)
            r02 = 2.0 * (xz + wy)
            r10 = 2.0 * (xy + wz)
            r11 = 1.0 - 2.0 * (xx + zz)
            r12 = 2.0 * (yz - wx)
            r20 = 2.0 * (xz - wy)
            r21 = 2.0 * (yz + wx)
            r22 = 1.0 - 2.0 * (xx + yy)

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
            t_s = xp.clip((a_abs - a_stall) / xp.maximum(a_blend - a_stall, 1e-6), 0.0, 1.0)
            w_stall = t_s * t_s * (3.0 - 2.0 * t_s)

            sa, ca = xp.sin(alpha), xp.cos(alpha)
            cl_vortex = polhamus_kv * (sa * sa) * xp.abs(ca) * xp.where(alpha >= 0.0, 1.0, -1.0)
            cl_lin = xp.clip(cl0 + cl_alpha * alpha, -cl_max, cl_max)
            cl_att = xp.clip(cl_lin + cl_vortex, -cl_max, cl_max)
            cl_plate = 2.0 * sa * ca * xp.abs(ca)
            cl = (1.0 - w_stall) * cl_att + w_stall * cl_plate

            # Dynamic low-Re cd0 scaling from each polar's reference speed (eliminates double-scaling)
            cd0_dyn = cd0 * xp.clip((ref_speed_arr / xp.maximum(safe_speed, 1.5)) ** cd0_re_exp_arr, 0.70, 1.85)
            cd_vortex = xp.abs(cl_vortex * xp.tan(xp.clip(alpha, -1.2, 1.2)))
            cd_att = cd0_dyn + induced_k * (cl_lin * cl_lin) + cd_vortex
            cd_plate = cd0_dyn + 2.0 * (sa * sa)
            cd = xp.maximum(xp.maximum((1.0 - w_stall) * cd_att + w_stall * cd_plate, cd0_dyn), 0.01)

            cm_att = cm0 + cm_alpha * alpha
            cm_plate = -0.35 * sa
            cm_static = (1.0 - w_stall) * cm_att + w_stall * cm_plate

            q_dyn = 0.5 * self.rho * speed * speed
            p_hat = p * b_ref / (2.0 * safe_speed)
            yaw_hat = q * b_ref / (2.0 * safe_speed)
            pitch_hat = r * c_ref / (2.0 * safe_speed)

            # Analytical roll-yaw cross-coupling in (+X fwd, +Y up, +Z right) body frame:
            # +q (left yaw) advances right wing -> left roll (c_roll < 0);
            # +p (right roll) increases right-wing AoA -> adverse left yaw (c_yaw > 0).
            cl_r_term = -0.25 * cl * yaw_hat
            cn_p_term = 0.125 * cl * p_hat
            cm = cm_static + cm_q_arr * pitch_hat
            c_roll = cl_roll0 + cl_beta * beta + cl_p_arr * p_hat + cl_r_term
            c_yaw = cn_yaw0 + cn_beta * beta + cn_r_arr * yaw_hat + cn_p_term
            cy = cy_beta * beta

            # Strictly passive body forces
            lift_n = xp.where(moving, q_dyn * s_ref * cl, 0.0)
            drag_n = xp.where(moving, q_dyn * s_ref * cd, 0.0)
            side_n = xp.where(moving, q_dyn * s_ref * cy, 0.0)

            v_xy = xp.sqrt(vx * vx + vy * vy)
            has_xy = v_xy > 1e-6
            safe_vxy = xp.where(has_xy, v_xy, 1.0)
            lx = xp.where(has_xy, -vy / safe_vxy, 0.0)
            ly = xp.where(has_xy, vx / safe_vxy, 1.0)

            fbx = -drag_n * (vx / safe_speed) + lift_n * lx
            fby = -drag_n * (vy / safe_speed) + lift_n * ly
            fbz = -drag_n * (vz / safe_speed) + side_n

            # f_world = R @ f_body
            fwx = r00 * fbx + r01 * fby + r02 * fbz
            fwy = r10 * fbx + r11 * fby + r12 * fbz
            fwz = r20 * fbx + r21 * fby + r22 * fbz

            tx = xp.where(moving, q_dyn * s_ref * b_ref * c_roll, 0.0)
            ty = xp.where(moving, q_dyn * s_ref * b_ref * c_yaw, 0.0)
            tz = xp.where(moving, q_dyn * s_ref * c_ref * cm, 0.0)

            dp = (tx - (izz - iyy) * q * r) / ixx
            dq = (ty - (ixx - izz) * r * p) / iyy
            dr = (tz - (iyy - ixx) * p * q) / izz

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

        deg_per_rad = 180.0 / math.pi
        tau = 0.5
        ou_decay = 1.0 - dt / tau
        ou_sigma = math.sqrt(2.0 * dt / tau)

        sync_stride = 64 if self.backend.is_gpu else 1
        for step_idx in range(steps):
            if step_idx % sync_stride == 0 and not bool(xp.any(active)):
                break

            if noise_all is not None:
                gust_state = ou_decay * gust_state + ou_sigma * gust_amp[:, None] * noise_all[step_idx]
            wind_now = base_wind + gust_state

            k1, ld1, alpha1, vx1 = deriv_batch(y, wind_now)
            k2, _, _, _ = deriv_batch(y + 0.5 * dt * k1, wind_now)
            k3, _, _, _ = deriv_batch(y + 0.5 * dt * k2, wind_now)
            k4, _, _, _ = deriv_batch(y + dt * k3, wind_now)
            y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            # Renormalize unit quaternion after RK4 update
            q_next = y_next[:, 6:10]
            q_norm = xp.sqrt(xp.sum(q_next * q_next, axis=1, keepdims=True))
            y_next[:, 6:10] = q_next / xp.maximum(q_norm, 1.0e-12)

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

            # Extract attitude angles directly from R(q) row 1: r10=sin(theta), r11=cos(theta)cos(phi), r12=-cos(theta)sin(phi)
            qw_s, qx_s, qy_s, qz_s = y[:, 6], y[:, 7], y[:, 8], y[:, 9]
            r10_s = 2.0 * (qx_s * qy_s + qw_s * qz_s)
            r11_s = 1.0 - 2.0 * (qx_s * qx_s + qz_s * qz_s)
            r12_s = 2.0 * (qy_s * qz_s - qw_s * qx_s)
            roll_rad = xp.arctan2(-r12_s, r11_s)
            roll_deg = xp.abs(roll_rad) * deg_per_rad
            max_roll = xp.where(still_ok, xp.maximum(max_roll, roll_deg), max_roll)

            is_steady = still_ok & (xp.abs(alpha1) * deg_per_rad < 15.0) & (roll_deg < 35.0) & (vx1 > 1.0)
            steady_steps = xp.where(is_steady, steady_steps + 1, steady_steps)
            steady_ld_sum = xp.where(is_steady, steady_ld_sum + xp.clip(ld1, 0.0, 25.0), steady_ld_sum)
            skim_steps = xp.where(still_ok & (alt < 0.15), skim_steps + 1, skim_steps)

            hit_ground = still_ok & (alt <= 0.0)
            pitch_deg = xp.abs(xp.arcsin(xp.clip(r10_s, -1.0, 1.0))) * deg_per_rad
            is_crash = hit_ground & ((v_norm > 20.0) | (pitch_deg > 45.0) | (y[:, 4] < -4.0))
            is_land = hit_ground & (~is_crash)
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
        )[0]
