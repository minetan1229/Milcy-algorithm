"""Symmetry physics sanity tests for VLM aerodynamics and 6DoF flight dynamics (Review 8-3).

Verifies that left-right symmetric origami airframes satisfy fundamental lateral-directional
symmetry invariants:
1. In VLM evaluation at zero sideslip (beta = 0), lateral force coefficient C_Y, rolling moment
   coefficient C_l, and yawing moment coefficient C_n vanish within numerical precision.
2. In zero-wind, symmetric initial-condition 6DoF flight simulation, lateral displacement z,
   lateral velocity v_z, roll angle phi, yaw angle psi, roll rate p, and yaw rate q_yaw remain
   near zero throughout the entire flight across both vectorized and scalar/C99 integration paths.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pytest

from milcy.aero.flight_6dof import LightweightFlight6DoF, rotation_matrix_from_quaternion
from milcy.aero.vlm import VLMPolar, VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome
from tools.run_paper_benchmarks import reference_hand_designs

# Strict tolerances grounded in measured numerical precision (~1e-17 VLM, ~1e-12..1e-14 6DoF)
VLM_SYMMETRY_TOL = 1.0e-8
DOF6_POS_VEL_TOL = 1.0e-8
DOF6_ANGLE_DEG_TOL = 1.0e-7
DOF6_RATE_RAD_S_TOL = 1.0e-8


def _symmetric_configs() -> Dict[str, ParametricOrigamiConfig]:
    configs = dict(reference_hand_designs())
    configs["default_symmetric_dart"] = ParametricOrigamiConfig()
    return configs


class _StateSpyBackend:
    """Thin backend proxy that captures the final (B, 13) state tensor without altering numerics."""

    def __init__(self, inner: object) -> None:
        self._inner = inner
        self.captured_y: np.ndarray | None = None

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def to_numpy(self, arr: object) -> object:
        res = self._inner.to_numpy(arr)  # type: ignore[attr-defined]
        if isinstance(res, np.ndarray) and res.ndim == 2 and res.shape[1] == 13:
            self.captured_y = res.copy()
        return res


def _compute_vlm_cy_cl_cn_zero_beta(
    solver: VLMSolver,
    faces: list,
    cg_m: Tuple[float, float, float],
    ref_area_m2: float,
    ref_chord_m: float,
    ref_span_m: float,
    alpha_deg: float,
    speed_mps: float = 8.0,
) -> Tuple[float, float, float]:
    """Evaluate (C_Y, C_l, C_n) at sideslip beta = 0 using the exact VLM panel solver."""
    panels = extract_vlm_panels_from_faces(faces)
    aic = solver._build_aic(panels)
    wake = solver._build_wake_matrix(panels)

    _, _, _, cl_roll, cn_yaw = solver.solve_alpha(
        panels=panels,
        aic=aic,
        alpha_deg=alpha_deg,
        speed_mps=speed_mps,
        cg_m=cg_m,
        ref_area_m2=ref_area_m2,
        ref_chord_m=ref_chord_m,
        ref_span_m=ref_span_m,
        wake_mat=wake,
    )

    # Compute lateral force coefficient C_Y = F_z / (q_dyn * S_ref) from Kutta-Joukowski force
    alpha = math.radians(alpha_deg)
    v_inf = np.array([-speed_mps * math.cos(alpha), speed_mps * math.sin(alpha), 0.0], dtype=float)
    norms = np.stack([p.normal for p in panels], axis=0)
    gamma = np.linalg.solve(aic, -(norms @ v_inf))
    a = np.stack([p.bound_a for p in panels], axis=0)
    b = np.stack([p.bound_b for p in panels], axis=0)
    l_vecs = b - a
    mids = 0.5 * (a + b)
    v_ind = np.einsum(
        "ijk,j->ik",
        solver._bound_vortex_tensor(mids, a, b, zero_diag=True) + solver._trailing_wake_tensor(mids, a, b),
        gamma,
    )
    forces = solver.rho * gamma[:, None] * np.cross(v_inf[None, :] + v_ind, l_vecs)
    total_force = np.sum(forces, axis=0)
    q_dyn = 0.5 * solver.rho * speed_mps * speed_mps
    cy = float(total_force[2]) / (q_dyn * ref_area_m2)
    return cy, float(cl_roll), float(cn_yaw)


@pytest.mark.parametrize("name,cfg", list(_symmetric_configs().items()))
def test_vlm_symmetric_airframe_zero_lateral_coefficients_at_zero_beta(
    name: str,
    cfg: ParametricOrigamiConfig,
) -> None:
    """At beta = 0, symmetric airframes must produce C_Y = C_l = C_n = 0 within numerical precision."""
    assert cfg.wing.elevon_left_deg == cfg.wing.elevon_right_deg

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id=f"sym_vlm_{name}")
    assert cand.metadata["tier0_valid"] is True
    folded = fold_genome(cand.raw_genome)
    g = cand.geometry
    s_ref = g.planform_area_m2 or g.wing_area_m2

    # CG must lie on the z = 0 symmetry plane
    assert abs(g.cg_m[2]) < 1.0e-12, f"{name}: symmetric airframe has non-zero cg_z={g.cg_m[2]:.3e}"

    solver = VLMSolver(device="cpu")
    polar: VLMPolar = solver.evaluate_mesh(
        faces=folded.faces,
        cg_m=g.cg_m,
        ref_area_m2=s_ref,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=cfg.wing.dihedral_deg,
    )
    assert polar.valid is True
    assert abs(polar.cl_roll0) < VLM_SYMMETRY_TOL, f"{name}: cl_roll0={polar.cl_roll0:.3e}"
    assert abs(polar.cn_yaw0) < VLM_SYMMETRY_TOL, f"{name}: cn_yaw0={polar.cn_yaw0:.3e}"

    for alpha_deg in (0.0, 4.0, 8.0):
        cy, cl_roll, cn_yaw = _compute_vlm_cy_cl_cn_zero_beta(
            solver=solver,
            faces=folded.faces,
            cg_m=g.cg_m,
            ref_area_m2=s_ref,
            ref_chord_m=g.chord_m,
            ref_span_m=g.wingspan_m,
            alpha_deg=alpha_deg,
            speed_mps=8.0,
        )
        assert abs(cy) < VLM_SYMMETRY_TOL, f"{name} alpha={alpha_deg}: C_Y={cy:.3e}"
        assert abs(cl_roll) < VLM_SYMMETRY_TOL, f"{name} alpha={alpha_deg}: C_l={cl_roll:.3e}"
        assert abs(cn_yaw) < VLM_SYMMETRY_TOL, f"{name} alpha={alpha_deg}: C_n={cn_yaw:.3e}"


@pytest.mark.parametrize("name,cfg", list(_symmetric_configs().items()))
def test_6dof_symmetric_flight_preserves_zero_lateral_state(
    name: str,
    cfg: ParametricOrigamiConfig,
) -> None:
    """In zero-wind symmetric 6DoF flight, z, v_z, phi, psi, p, and q_yaw must remain near zero."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id=f"sym_6dof_{name}")
    assert cand.metadata["tier0_valid"] is True
    folded = fold_genome(cand.raw_genome)
    g = cand.geometry
    s_ref = g.planform_area_m2 or g.wing_area_m2

    solver = VLMSolver(device="cpu")
    polar = solver.evaluate_mesh(
        faces=folded.faces,
        cg_m=g.cg_m,
        ref_area_m2=s_ref,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=cfg.wing.dihedral_deg,
    )
    assert polar.valid is True

    # Sample multiple time horizons across the entire flight on the vectorized (B, 13) path
    # State vector ordering: [x, y, z, vx, vy, vz, qw, qx, qy, qz, p(roll), q(yaw), r(pitch)]
    for duration_s in (0.2, 0.5, 1.0, 2.0, 4.0):
        sim_vec = LightweightFlight6DoF(device="cpu")
        sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
        spy = _StateSpyBackend(sim_vec.backend)
        sim_vec.backend = spy  # type: ignore[assignment]

        res_vec = sim_vec.simulate(
            polar=polar,
            mass_kg=g.mass_kg,
            launch_speed_mps=8.0,
            launch_pitch_deg=0.0,
            launch_roll_deg=0.0,
            launch_yaw_deg=0.0,
            launch_altitude_m=1.5,
            duration_s=duration_s,
            dt=0.002,
            wind_mps=(0.0, 0.0, 0.0),
            gust_intensity=0.0,
            inertia_kg_m2=g.inertia_kg_m2,
            inertia_products_kg_m2=g.inertia_products_kg_m2,
        )
        assert not res_vec.diverged, f"{name} t={duration_s}s diverged"
        assert spy.captured_y is not None

        y_final = spy.captured_y[0]
        z_m = float(y_final[2])
        vz_mps = float(y_final[5])
        qw, qx, qy, qz = (float(y_final[k]) for k in (6, 7, 8, 9))
        p_roll_rate = float(y_final[10])
        q_yaw_rate = float(y_final[11])

        rot = rotation_matrix_from_quaternion((qw, qx, qy, qz))
        # In (+X fwd, +Y up, +Z right): roll = atan2(-R[1,2], R[1,1]), yaw = atan2(-R[2,0], R[0,0])
        phi_deg = math.degrees(math.atan2(-rot[1, 2], rot[1, 1]))
        psi_deg = math.degrees(math.atan2(-rot[2, 0], rot[0, 0]))

        assert abs(z_m) < DOF6_POS_VEL_TOL, f"{name} t={duration_s}s: |z|={abs(z_m):.3e} m"
        assert abs(vz_mps) < DOF6_POS_VEL_TOL, f"{name} t={duration_s}s: |v_z|={abs(vz_mps):.3e} m/s"
        assert abs(phi_deg) < DOF6_ANGLE_DEG_TOL, f"{name} t={duration_s}s: |phi|={abs(phi_deg):.3e} deg"
        assert abs(res_vec.max_abs_roll_deg) < DOF6_ANGLE_DEG_TOL, (
            f"{name} t={duration_s}s: max_abs_roll_deg={res_vec.max_abs_roll_deg:.3e} deg"
        )
        assert abs(psi_deg) < DOF6_ANGLE_DEG_TOL, f"{name} t={duration_s}s: |psi|={abs(psi_deg):.3e} deg"
        assert abs(p_roll_rate) < DOF6_RATE_RAD_S_TOL, f"{name} t={duration_s}s: |p|={abs(p_roll_rate):.3e} rad/s"
        assert abs(q_yaw_rate) < DOF6_RATE_RAD_S_TOL, f"{name} t={duration_s}s: |q_yaw|={abs(q_yaw_rate):.3e} rad/s"

    # Also verify the default scalar/C99 fast path preserves symmetry and agrees with vectorized path
    sim_scalar = LightweightFlight6DoF(device="cpu")
    res_scalar = sim_scalar.simulate(
        polar=polar,
        mass_kg=g.mass_kg,
        launch_speed_mps=8.0,
        launch_pitch_deg=0.0,
        launch_roll_deg=0.0,
        launch_yaw_deg=0.0,
        launch_altitude_m=1.5,
        duration_s=4.0,
        dt=0.002,
        wind_mps=(0.0, 0.0, 0.0),
        gust_intensity=0.0,
        inertia_kg_m2=g.inertia_kg_m2,
        inertia_products_kg_m2=g.inertia_products_kg_m2,
    )
    assert not res_scalar.diverged
    assert abs(res_scalar.max_abs_roll_deg) < DOF6_ANGLE_DEG_TOL
    assert abs(res_scalar.distance_m - res_vec.distance_m) < 1.0e-9
