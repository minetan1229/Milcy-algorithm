"""Regression tests for rigid-body inertia guards, VLM/6DoF cm_alpha_dot contract, and trajectory tracer added-mass parity."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from milcy.aero.flight_6dof import LightweightFlight6DoF, trace_6dof_trajectory
from milcy.aero.vlm import VLMPolar, VLMSolver


def _make_polar(**overrides: float) -> VLMPolar:
    base = dict(
        cl0=0.08,
        cl_alpha=2.8,
        cd0=0.045,
        induced_k=0.22,
        cm0=0.03,
        cm_alpha=-0.35,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        ref_area_m2=0.025,
        ref_chord_m=0.20,
        ref_span_m=0.14,
        static_margin_norm=0.12,
        dihedral_deg=6.0,
        cl_beta=-0.06,
        cn_beta=0.05,
        cy_beta=-0.25,
        cl_roll0=0.0,
        cn_yaw0=0.0,
        polhamus_kv=1.0,
        cm_q=-0.8,
        cl_p=-0.4,
        cn_r=-0.2,
        cm_alpha_dot=-0.25,
        panel_count=32,
        valid=True,
    )
    base.update(overrides)
    return VLMPolar(**base)


def test_vlm_cm_alpha_dot_passive_contract_with_6dof() -> None:
    face = SimpleNamespace(
        poly3d=[
            (0.0, 0.0, -0.07),
            (0.20, 0.0, -0.07),
            (0.20, 0.0, 0.07),
            (0.0, 0.0, 0.07),
        ]
    )
    vlm = VLMSolver()
    polar = vlm.evaluate_mesh(
        faces=[face],
        cg_m=(0.02, 0.0, 0.0),
        ref_area_m2=0.028,
        ref_chord_m=0.20,
        ref_span_m=0.14,
        speed_mps=8.0,
    )
    assert polar.valid
    assert polar.cm_alpha_dot <= 0.0

    sim = LightweightFlight6DoF(device="cpu")
    res = sim.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        inertias_kg_m2=[(1.2e-5, 2.5e-5, 2.0e-5)],
        duration_s=0.5,
        dt=0.002,
    )[0]
    assert res.status != "invalid_input"


def test_simulate_batch_rejects_inertia_triangle_inequality_without_crashing() -> None:
    sim = LightweightFlight6DoF(device="cpu")
    polar = _make_polar()

    res_diag = sim.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        inertias_kg_m2=[(1.0e-5, 1.0e-5, 5.0e-5)],
        duration_s=0.5,
        dt=0.002,
    )[0]
    assert res_diag.status == "invalid_input"

    res_micro = sim.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        inertias_kg_m2=[(1.0e-13, 1.0e-13, 5.0e-13)],
        duration_s=0.5,
        dt=0.002,
    )[0]
    assert res_micro.status == "invalid_input"

    res_eig = sim.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        inertias_kg_m2=[(1.0e-5, 1.0e-5, 1.0e-5)],
        inertia_products_kg_m2=[(0.9e-5, 0.0, 0.0)],
        duration_s=0.5,
        dt=0.002,
    )[0]
    assert res_eig.status == "invalid_input"

    res_default_diag_bad_prod = sim.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        inertias_kg_m2=None,
        inertia_products_kg_m2=[(1.0, 0.0, 0.0)],
        duration_s=0.5,
        dt=0.002,
    )[0]
    assert res_default_diag_bad_prod.status == "invalid_input"

    bad_short_inertia: Any = [(1.0e-5, 1.0e-5)]
    res_short_inertia = sim.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        inertias_kg_m2=bad_short_inertia,
        duration_s=0.5,
        dt=0.002,
    )[0]
    assert res_short_inertia.status == "invalid_input"

    bad_short_prod: Any = [(0.0, 0.0)]
    res_short_prod = sim.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        inertias_kg_m2=[(1.2e-5, 2.5e-5, 2.0e-5)],
        inertia_products_kg_m2=bad_short_prod,
        duration_s=0.5,
        dt=0.002,
    )[0]
    assert res_short_prod.status == "invalid_input"

    res_mixed = sim.simulate_batch(
        [polar, polar],
        [0.005, 0.005],
        [8.0, 8.0],
        inertias_kg_m2=[(1.2e-5, 2.5e-5, 2.0e-5), (1.0e-5, 1.0e-5, 5.0e-5)],
        duration_s=0.5,
        dt=0.002,
    )
    assert res_mixed[0].status != "invalid_input"
    assert res_mixed[1].status == "invalid_input"


def test_trace_6dof_trajectory_added_mass_parity() -> None:
    polar = _make_polar()
    inertia = (1.2e-5, 2.5e-5, 2.0e-5)

    xs_def, ys_def, t_def = trace_6dof_trajectory(
        polar=polar,
        mass_kg=0.005,
        launch_speed_mps=8.0,
        launch_pitch_deg=5.0,
        launch_altitude_m=1.5,
        inertia_kg_m2=inertia,
        duration_s=2.0,
        dt=0.002,
    )
    xs_off, ys_off, t_off = trace_6dof_trajectory(
        polar=polar,
        mass_kg=0.005,
        launch_speed_mps=8.0,
        launch_pitch_deg=5.0,
        launch_altitude_m=1.5,
        inertia_kg_m2=inertia,
        duration_s=2.0,
        dt=0.002,
        enable_added_mass=False,
    )
    assert np.array_equal(xs_def, xs_off)
    assert np.array_equal(ys_def, ys_off)
    assert t_def == t_off

    xs_on, ys_on, t_on = trace_6dof_trajectory(
        polar=polar,
        mass_kg=0.005,
        launch_speed_mps=8.0,
        launch_pitch_deg=5.0,
        launch_altitude_m=1.5,
        inertia_kg_m2=inertia,
        duration_s=2.0,
        dt=0.002,
        enable_added_mass=True,
    )
    sim_on = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_res = sim_on.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        launch_pitches_deg=[5.0],
        launch_altitudes_m=[1.5],
        inertias_kg_m2=[inertia],
        duration_s=2.0,
        dt=0.002,
    )[0]
    assert sim_res.status != "invalid_input"
    assert not np.allclose(xs_on, xs_off)
    assert math.isclose(float(xs_on[-1]), sim_res.distance_m, rel_tol=1.0e-5, abs_tol=1.0e-4)
    assert math.isclose(t_on, sim_res.flight_time_s, rel_tol=1.0e-5, abs_tol=3.0e-3)


def test_trace_6dof_trajectory_added_mass_3d_asymmetric_parity() -> None:
    polar = _make_polar(cl_roll0=0.04, cn_yaw0=-0.02)
    inertia = (1.2e-5, 2.5e-5, 2.0e-5)
    products = (1.5e-6, -1.0e-6, 1.2e-6)

    xs_on, _, t_on = trace_6dof_trajectory(
        polar=polar,
        mass_kg=0.005,
        launch_speed_mps=8.0,
        launch_pitch_deg=5.0,
        launch_altitude_m=1.5,
        inertia_kg_m2=inertia,
        inertia_products_kg_m2=products,
        duration_s=2.0,
        dt=0.002,
        enable_added_mass=True,
    )
    sim_on = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_res = sim_on.simulate_batch(
        [polar],
        [0.005],
        [8.0],
        launch_pitches_deg=[5.0],
        launch_altitudes_m=[1.5],
        inertias_kg_m2=[inertia],
        inertia_products_kg_m2=[products],
        duration_s=2.0,
        dt=0.002,
    )[0]
    assert sim_res.status != "invalid_input"
    assert math.isclose(float(xs_on[-1]), sim_res.distance_m, rel_tol=1.0e-9, abs_tol=1.0e-9)
    assert math.isclose(t_on, sim_res.flight_time_s, rel_tol=1.0e-9, abs_tol=1.0e-9)
