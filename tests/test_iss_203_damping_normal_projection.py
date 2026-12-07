"""Regression tests for ISS-203: 3D normal-projected VLM damping moment arms."""

from __future__ import annotations

import math

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMPanel, _compute_damping_moment_arms_sq
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def _make_panel(
    collocation: tuple[float, float, float],
    normal: tuple[float, float, float],
    area: float = 0.01,
) -> VLMPanel:
    col = np.array(collocation, dtype=float)
    nrm = np.array(normal, dtype=float)
    return VLMPanel(
        bound_a=col.copy(),
        bound_b=col.copy(),
        collocation=col,
        normal=nrm,
        area=area,
        chord=0.1,
    )


def test_single_vertical_panel_at_cg_height_has_zero_roll_and_pitch_damping_arms() -> None:
    """A pure vertical panel (n=(0,0,1)) at r_y=0 produces zero normal-projected roll and pitch damping."""
    cg = (0.0, 0.0, 0.0)
    vert_panel = _make_panel(collocation=(0.08, 0.0, 0.12), normal=(0.0, 0.0, 1.0), area=0.02)
    x_arm_sq, z_arm_sq = _compute_damping_moment_arms_sq([vert_panel], cg)
    assert math.isclose(x_arm_sq, 0.0, abs_tol=1.0e-15)
    assert math.isclose(z_arm_sq, 0.0, abs_tol=1.0e-15)

    # Horizontal panel (n=(0,1,0)) reduces identically to r_x^2 and r_z^2
    horiz_panel = _make_panel(collocation=(0.08, 0.03, 0.12), normal=(0.0, 1.0, 0.0), area=0.02)
    hx_sq, hz_sq = _compute_damping_moment_arms_sq([horiz_panel], cg)
    assert math.isclose(hx_sq, 0.02 * (0.08 ** 2), rel_tol=1.0e-12)
    assert math.isclose(hz_sq, 0.02 * (0.12 ** 2), rel_tol=1.0e-12)


def test_dimensional_roll_damping_stiffness_decreases_for_90deg_winglet() -> None:
    """Folding wingtips up to 90 deg must reduce dimensional roll damping |Cl_p| * S_ref * b_ref^2."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")

    def _dim_roll_damping(wl_ang: float) -> tuple[float, float]:
        cand = adapter.compile_candidate(
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(
                    fold_count=3,
                    taper_ratio=0.62,
                    nose_length_ratio=0.28,
                    nose_ballast_g=1.0,
                ),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.76,
                    dihedral_deg=5.0,
                    elevon_left_deg=2.0,
                    elevon_right_deg=2.0,
                    has_winglet=True,
                    winglet_angle_deg=wl_ang,
                ),
            ),
            candidate_id=f"iss203-wl-{wl_ang}",
        )
        polar = bench.build_polar(cand, speed_mps=8.0, n_span=10, n_chord=5)
        dim_clp = abs(polar.cl_p) * polar.ref_area_m2 * (polar.ref_span_m ** 2)
        return abs(polar.cl_p), dim_clp

    clp_0, dim_0 = _dim_roll_damping(0.0)
    clp_45, dim_45 = _dim_roll_damping(45.0)
    clp_90, dim_90 = _dim_roll_damping(90.0)

    # Unprojected bug inflated |Cl_p(90 deg)| to ~0.286 (+46.7%); projected value stays well below 0.24
    assert clp_90 < 0.24
    assert clp_0 > 0.10

    # Direct normal-projected roll damping test on explicit 0 / 45 / 90 deg winglets
    def _winglet_z_arm(deg: float) -> float:
        rad = math.radians(deg)
        wing = [_make_panel((0.0, 0.0, sgn * 0.05), (0.0, 1.0, 0.0), area=0.01) for sgn in (-1.0, 1.0)]
        wls = [
            _make_panel(
                (0.0, 0.015 * math.sin(rad), sgn * (0.07 + 0.015 * math.cos(rad))),
                (0.0, math.cos(rad), -sgn * math.sin(rad)),
                area=0.005,
            )
            for sgn in (-1.0, 1.0)
        ]
        _, z_sq = _compute_damping_moment_arms_sq(wing + wls, (0.0, 0.0, 0.0))
        return z_sq

    z0, z45, z90 = _winglet_z_arm(0.0), _winglet_z_arm(45.0), _winglet_z_arm(90.0)
    assert z90 < z45 < z0
    assert z90 < 0.70 * z0
