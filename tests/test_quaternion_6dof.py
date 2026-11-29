"""Unit and physics tests for singularity-free quaternion 6-DoF rigid-body kinematics."""

from __future__ import annotations

import math

import numpy as np

from milcy.aero.flight_6dof import (
    LightweightFlight6DoF,
    _rotation_body_to_world,
    quaternion_from_euler,
    quaternion_rates_from_body_omega,
    rotation_matrix_from_quaternion,
)
from milcy.aero.vlm import VLMPolar


def test_quaternion_matches_euler_rotation_matrix_across_attitudes() -> None:
    """R(q(phi, theta, psi)) must match R_y(psi) @ R_z(theta) @ R_x(phi) including theta = +/-90 deg."""
    test_cases = [
        (0.0, 0.0, 0.0),
        (0.35, -0.22, 1.15),
        (-1.2, 0.78, -2.4),
        (0.4, math.pi * 0.5, -0.7),   # +90 deg gimbal lock
        (-0.9, -math.pi * 0.5, 1.3),  # -90 deg gimbal lock
    ]
    for phi, theta, psi in test_cases:
        q = quaternion_from_euler(phi, theta, psi)
        assert abs(math.sqrt(sum(c * c for c in q)) - 1.0) < 1e-12
        r_q = rotation_matrix_from_quaternion(q)
        r_e = _rotation_body_to_world(phi, theta, psi)
        assert np.allclose(r_q, r_e, atol=1e-12)
        assert np.allclose(r_q.T @ r_q, np.eye(3), atol=1e-12)
        assert abs(float(np.linalg.det(r_q)) - 1.0) < 1e-12


def test_quaternion_kinematics_exact_at_90deg_gimbal_lock() -> None:
    """At theta = +90 deg (where Euler rates are singular), dq/dt must still satisfy dR/dt = R @ [omega]_x."""
    phi, theta, psi = 0.25, math.pi * 0.5, -0.6
    p, q_yaw, r_pitch = 1.7, -0.9, 2.3
    q0 = np.array(quaternion_from_euler(phi, theta, psi), dtype=float)
    dq = np.array(quaternion_rates_from_body_omega(q0, p, q_yaw, r_pitch), dtype=float)

    eps = 1.0e-7
    r_plus = rotation_matrix_from_quaternion(q0 + eps * dq)
    r_minus = rotation_matrix_from_quaternion(q0 - eps * dq)
    dr_dt_num = (r_plus - r_minus) / (2.0 * eps)

    r0 = rotation_matrix_from_quaternion(q0)
    omega_hat = np.array(
        [[0.0, -r_pitch, q_yaw], [r_pitch, 0.0, -p], [-q_yaw, p, 0.0]],
        dtype=float,
    )
    dr_dt_exact = r0 @ omega_hat
    assert np.allclose(dr_dt_num, dr_dt_exact, atol=1e-6)


def test_quaternion_6dof_handles_vertical_90deg_launch_without_divergence() -> None:
    """A 90-degree vertical pitch launch (passing through Euler gimbal lock) integrates cleanly."""
    sim = LightweightFlight6DoF(device="cpu")
    polar = VLMPolar(
        cl0=0.12,
        cl_alpha=2.2,
        cm0=0.04,
        cm_alpha=-0.28,
        cd0=0.032,
        induced_k=0.35,
        cl_max=1.1,
        stall_alpha_deg=16.0,
        panel_count=24,
        ref_area_m2=0.028,
        ref_chord_m=0.20,
        ref_span_m=0.18,
        static_margin_norm=0.45,
        cn_beta=-0.08,
        cy_beta=-0.25,
        cl_beta=-0.06,
    )
    res_90 = sim.simulate(
        polar,
        mass_kg=0.006,
        launch_speed_mps=9.0,
        launch_pitch_deg=90.0,
        launch_roll_deg=12.0,
        launch_yaw_deg=35.0,
        duration_s=3.0,
    )
    assert not res_90.diverged
    assert math.isfinite(res_90.flight_time_s) and res_90.flight_time_s > 0.5
    assert math.isfinite(res_90.distance_m)
    assert res_90.max_altitude_m > 2.5


def test_quaternion_6dof_yaw_invariance_at_steep_pitch() -> None:
    """Steep-pitch trajectory metrics must be invariant under arbitrary initial heading (yaw)."""
    sim = LightweightFlight6DoF(device="cpu")
    polar = VLMPolar(
        cl0=0.10,
        cl_alpha=2.1,
        cm0=0.03,
        cm_alpha=-0.25,
        cd0=0.03,
        induced_k=0.35,
        cl_max=1.05,
        stall_alpha_deg=16.0,
        panel_count=20,
        ref_area_m2=0.026,
        ref_chord_m=0.19,
        ref_span_m=0.17,
        static_margin_norm=0.40,
    )
    r0 = sim.simulate(polar, mass_kg=0.006, launch_speed_mps=8.0, launch_pitch_deg=60.0, launch_yaw_deg=0.0, duration_s=3.0)
    r1 = sim.simulate(polar, mass_kg=0.006, launch_speed_mps=8.0, launch_pitch_deg=60.0, launch_yaw_deg=127.0, duration_s=3.0)
    assert abs(r0.flight_time_s - r1.flight_time_s) < 1e-9
    assert abs(r0.distance_m - r1.distance_m) < 1e-6
    assert abs(r0.max_altitude_m - r1.max_altitude_m) < 1e-6
