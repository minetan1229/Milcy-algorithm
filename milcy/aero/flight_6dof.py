"""Minimal, energy-passive 6-DoF RK4 flight integrator driven by VLM polars.

Coordinate convention (+X forward, +Y up, +Z right):
  - R_body_to_world = R_y(psi) @ R_z(theta) @ R_x(phi)
  - Exact rigid-body Euler kinematics satisfying dR/dt = R [omega]_x
  - Weathercock directional stability: cn_beta < 0 (+Y up => +yaw is nose-left)
  - Strictly passive aerodynamics: drag always opposes relative airflow v_body
    even during backward tail-slides (F_aero . v_body <= 0 in still air).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from milcy.aero.vlm import VLMPolar


@dataclass(frozen=True)
class FlightState:
    """Compact 6-DoF rigid-body state (world frame: +X forward, +Y up, +Z right)."""

    pos: np.ndarray        # (3,) [m]
    vel: np.ndarray        # (3,) [m/s]
    euler: np.ndarray      # (3,) roll (phi), pitch (theta), yaw (psi) [rad]
    omega: np.ndarray      # (3,) body rates p (+X roll), q (+Y yaw), r (+Z pitch) [rad/s]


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
    """Body-to-world rotation R = R_y(psi) @ R_z(theta) @ R_x(phi) (+X fwd, +Y up, +Z right)."""
    cphi, sphi = math.cos(phi), math.sin(phi)
    cth, sth = math.cos(theta), math.sin(theta)
    cpsi, spsi = math.cos(psi), math.sin(psi)

    r_yaw = np.array([[cpsi, 0.0, spsi], [0.0, 1.0, 0.0], [-spsi, 0.0, cpsi]], dtype=float)
    r_pitch = np.array([[cth, -sth, 0.0], [sth, cth, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    r_roll = np.array([[1.0, 0.0, 0.0], [0.0, cphi, -sphi], [0.0, sphi, cphi]], dtype=float)
    return r_yaw @ r_pitch @ r_roll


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


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def _eval_polar_at_alpha(polar: VLMPolar, alpha_rad: float) -> Tuple[float, float, float]:
    """Evaluate (CL, CD, Cm) from VLMPolar across full [-pi, pi] alpha with Hoerner post-stall."""
    a_abs = abs(alpha_rad)
    a_stall = math.radians(polar.stall_alpha_deg)
    a_blend = math.radians(45.0)

    # Attached branch (only active for forward flow |alpha| < pi/2)
    cl_lin = polar.cl0 + polar.cl_alpha * alpha_rad
    cl_att = max(-polar.cl_max, min(polar.cl_max, cl_lin))

    # Full-360 Hoerner flat-plate separated branch (vanishes cleanly at +/-90 and 180 deg)
    cl_plate = 2.0 * math.sin(alpha_rad) * math.cos(alpha_rad) * abs(math.cos(alpha_rad))
    w_stall = _smoothstep(a_stall, a_blend, a_abs)
    cl = (1.0 - w_stall) * cl_att + w_stall * cl_plate

    cd_att = polar.cd0 + polar.induced_k * (cl_att * cl_att)
    cd_plate = polar.cd0 + 2.0 * (math.sin(alpha_rad) ** 2)
    cd = max((1.0 - w_stall) * cd_att + w_stall * cd_plate, polar.cd0, 0.01)

    cm_att = polar.cm0 + polar.cm_alpha * alpha_rad
    cm_plate = -0.35 * math.sin(alpha_rad)
    cm = (1.0 - w_stall) * cm_att + w_stall * cm_plate
    return float(cl), float(cd), float(cm)


class LightweightFlight6DoF:
    """Clean, passive 6-DoF RK4 trajectory integrator powered by VLMPolar."""

    def __init__(self, rho: float = 1.225, gravity: float = 9.80665) -> None:
        self.rho = float(rho)
        self.g = float(gravity)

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
    ) -> FlightSummary:
        """Integrate 6-DoF flight until landing, crash, divergence, or timeout."""
        m = max(float(mass_kg), 1.0e-4)
        s_ref = polar.ref_area_m2
        c_ref = polar.ref_chord_m
        b_ref = polar.ref_span_m

        ixx = max(m * (b_ref * b_ref) / 12.0, 1.0e-7)
        iyy = max(m * (b_ref * b_ref + c_ref * c_ref) / 12.0, 1.0e-7)
        izz = max(m * (c_ref * c_ref) / 12.0, 1.0e-7)

        phi0 = math.radians(launch_roll_deg)
        th0 = math.radians(launch_pitch_deg)
        psi0 = math.radians(launch_yaw_deg)
        r0 = _rotation_body_to_world(phi0, th0, psi0)

        y = np.zeros(12, dtype=float)
        y[0:3] = [0.0, float(launch_altitude_m), 0.0]
        y[3:6] = r0 @ np.array([float(launch_speed_mps), 0.0, 0.0])
        y[6:9] = [phi0, th0, psi0]
        y[9:12] = [0.0, 0.0, 0.0]

        rng = np.random.default_rng(seed)
        base_wind = np.asarray(wind_mps, dtype=float)
        gust_state = np.zeros(3, dtype=float)

        # Lateral-directional stability derivatives (+X fwd, +Y up, +Z right):
        # beta > 0 (air from right) requires weathercock nose-right torque (ty < 0 => cn_beta < 0)
        dihedral_rad = math.radians(polar.dihedral_deg)
        cl_beta = -0.15 - 0.8 * max(dihedral_rad, -0.1)
        cn_beta = -0.08
        cy_beta = -0.25

        def deriv(state: np.ndarray, wind_vec: np.ndarray) -> Tuple[np.ndarray, float, float]:
            vel = state[3:6]
            phi, theta, psi = float(state[6]), float(state[7]), float(state[8])
            p, q, r = float(state[9]), float(state[10]), float(state[11])

            dphi, dtheta, dpsi = euler_rates_from_body_omega(phi, theta, p, q, r)

            rbw = _rotation_body_to_world(phi, theta, psi)
            v_air_world = vel - wind_vec
            v_body = rbw.T @ v_air_world
            speed = float(np.linalg.norm(v_body))

            if speed < 0.15:
                dp = -((izz - iyy) * q * r) / ixx
                dq = -((ixx - izz) * r * p) / iyy
                dr = -((iyy - ixx) * p * q) / izz
                d = np.zeros(12, dtype=float)
                d[0:3] = vel
                d[3:6] = [0.0, -self.g, 0.0]
                d[6:9] = [dphi, dtheta, dpsi]
                d[9:12] = [dp, dq, dr]
                return d, 0.0, 0.0

            # Signed angle of attack across full [-pi, pi] (preserves backward airflow!)
            vx, vy, vz = float(v_body[0]), float(v_body[1]), float(v_body[2])
            alpha = math.atan2(-vy, vx if (abs(vx) > 1e-6 or abs(vy) > 1e-6) else 1e-6)
            beta = math.asin(max(-0.999, min(0.999, vz / speed)))

            cl, cd, cm_static = _eval_polar_at_alpha(polar, alpha)
            q_dyn = 0.5 * self.rho * speed * speed

            # Aerodynamic damping (+X roll=p, +Y yaw=q, +Z pitch=r)
            p_hat = p * b_ref / (2.0 * speed)
            yaw_hat = q * b_ref / (2.0 * speed)
            pitch_hat = r * c_ref / (2.0 * speed)

            cm = cm_static - 1.5 * pitch_hat
            c_roll = polar.cl_roll0 + cl_beta * beta - 0.55 * p_hat
            c_yaw = polar.cn_yaw0 + cn_beta * beta - 0.25 * yaw_hat
            cy = cy_beta * beta

            # Strictly passive body forces:
            # Drag always opposes v_body (-v_body / speed); lift is strictly orthogonal to v_body
            # in the longitudinal X-Y plane, guaranteeing F_drag . v_body = -D*V <= 0 everywhere.
            lift_n = q_dyn * s_ref * cl
            drag_n = q_dyn * s_ref * cd
            side_n = q_dyn * s_ref * cy

            v_xy = math.hypot(vx, vy)
            if v_xy > 1e-6:
                lift_dir_body = np.array([-vy / v_xy, vx / v_xy, 0.0], dtype=float)
            else:
                lift_dir_body = np.array([0.0, 1.0, 0.0], dtype=float)

            f_body = -drag_n * (v_body / speed) + lift_n * lift_dir_body + np.array([0.0, 0.0, side_n], dtype=float)
            f_world = rbw @ f_body
            acc = f_world / m + np.array([0.0, -self.g, 0.0], dtype=float)

            # Body torques (roll about +X, yaw about +Y, pitch about +Z)
            tx = q_dyn * s_ref * b_ref * c_roll
            ty = q_dyn * s_ref * b_ref * c_yaw
            tz = q_dyn * s_ref * c_ref * cm

            dp = (tx - (izz - iyy) * q * r) / ixx
            dq = (ty - (ixx - izz) * r * p) / iyy
            dr = (tz - (iyy - ixx) * p * q) / izz

            d = np.zeros(12, dtype=float)
            d[0:3] = vel
            d[3:6] = acc
            d[6:9] = [dphi, dtheta, dpsi]
            d[9:12] = [dp, dq, dr]
            return d, cl / max(cd, 1e-6), alpha

        t = 0.0
        dt = min(float(dt), 0.002)
        steps = int(math.ceil(duration_s / dt))
        max_alt = float(launch_altitude_m)
        steady_lds = []
        max_roll_deg = abs(launch_roll_deg)
        steady_steps = 0
        skim_steps = 0
        total_steps = 0
        landed = False
        crashed = False
        diverged = False

        for _ in range(steps):
            if gust_intensity > 0.0:
                tau = 0.5
                gust_state = (1.0 - dt / tau) * gust_state + math.sqrt(2.0 * dt / tau) * gust_intensity * rng.standard_normal(3)
            wind_now = base_wind + gust_state

            k1, ld1, alpha1 = deriv(y, wind_now)
            k2, _, _ = deriv(y + 0.5 * dt * k1, wind_now)
            k3, _, _ = deriv(y + 0.5 * dt * k2, wind_now)
            k4, _, _ = deriv(y + dt * k3, wind_now)
            y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            if not np.all(np.isfinite(y_next)) or float(np.linalg.norm(y_next[3:6])) > 80.0 or float(np.linalg.norm(y_next[9:12])) > 90.0:
                diverged = True
                break

            t += dt
            total_steps += 1
            y = y_next

            alt = float(y[1])
            max_alt = max(max_alt, alt)
            roll_deg = abs(math.degrees(float(y[6])))
            max_roll_deg = max(max_roll_deg, roll_deg)

            if abs(math.degrees(alpha1)) < 15.0 and roll_deg < 35.0 and float(y[3]) > 1.0:
                steady_steps += 1
                steady_lds.append(max(0.0, min(ld1, 25.0)))
            if alt < 0.15:
                skim_steps += 1

            if alt <= 0.0:
                impact_speed = float(np.linalg.norm(y[3:6]))
                if impact_speed > 25.0 or abs(math.degrees(float(y[7]))) > 70.0:
                    crashed = True
                else:
                    landed = True
                y[1] = 0.0
                break

        dist = math.hypot(float(y[0]), float(y[2]))
        steady_frac = steady_steps / max(total_steps, 1)
        skim_frac = skim_steps / max(total_steps, 1)
        roll_pen = max(0.0, 1.0 - max_roll_deg / 90.0)
        stability = max(0.0, min(1.0, 0.5 * polar.static_margin_norm + 0.3 * steady_frac + 0.2 * roll_pen))
        eff_ld = float(np.median(steady_lds)) if steady_lds else 0.0

        status = "diverged" if diverged else ("crashed" if crashed else ("landed" if landed else "timeout"))
        return FlightSummary(
            flight_time_s=float(t),
            distance_m=float(dist),
            max_altitude_m=float(max_alt),
            max_ld_ratio=eff_ld,
            steady_glide_fraction=float(steady_frac),
            stability=float(stability),
            max_abs_roll_deg=float(max_roll_deg),
            ground_skim_fraction=float(skim_frac),
            landed=landed,
            crashed=crashed,
            diverged=diverged,
            status=status,
        )
