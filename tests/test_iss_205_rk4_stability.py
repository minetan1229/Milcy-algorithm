"""Regression tests for ISS-205: RK4 stiffness/alpha_dot eigenvalues and n_sub cap."""

from __future__ import annotations

import warnings

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar


def test_iss205_low_inertia_roll_damping_converges_without_overflow() -> None:
    """I_xx=1e-7 kg*m^2 with V=15 m/s must converge at dt=2ms and match dt=0.5ms."""
    sim = LightweightFlight6DoF(device="cpu")
    polar = VLMPolar(
        cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5,
        cm_q=-1.2, cl_p=-0.6, cn_r=-0.3, cm_alpha_dot=-0.4,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        r_2ms = sim.simulate(
            polar, 0.001, 15.0, launch_pitch_deg=5.0, launch_roll_deg=10.0,
            duration_s=0.15, dt=0.002, inertia_kg_m2=(1.0e-7, 3.0e-7, 2.0e-7),
        )
        r_05ms = sim.simulate(
            polar, 0.001, 15.0, launch_pitch_deg=5.0, launch_roll_deg=10.0,
            duration_s=0.15, dt=0.0005, inertia_kg_m2=(1.0e-7, 3.0e-7, 2.0e-7),
        )
    assert not caught, f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"
    assert r_2ms.diverged is False
    assert r_05ms.diverged is False
    assert r_2ms.distance_m > 0.5
    assert abs(r_2ms.distance_m - r_05ms.distance_m) < 1.0e-4


def test_iss205_cm_alpha_dot_and_restoring_omega_n_stiffness_converge() -> None:
    """Strong cm_alpha_dot damping and strong cm_alpha/cn_beta restoring stiffness must not diverge."""
    sim = LightweightFlight6DoF(device="cpu")
    p_adot = VLMPolar(
        cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5,
        cm_q=-0.1, cl_p=-0.1, cn_r=-0.1, cm_alpha_dot=-6.0,
    )
    p_omega = VLMPolar(
        cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-12.0, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5,
        cm_q=-0.02, cl_p=-0.05, cn_r=-0.02, cn_beta=-10.0, cm_alpha_dot=-0.02,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        ra_2ms = sim.simulate(
            p_adot, 0.004, 15.0, launch_pitch_deg=8.0, launch_roll_deg=0.0,
            duration_s=0.15, dt=0.002, inertia_kg_m2=(1.0e-6, 1.0e-6, 2.0e-7),
        )
        ra_05ms = sim.simulate(
            p_adot, 0.004, 15.0, launch_pitch_deg=8.0, launch_roll_deg=0.0,
            duration_s=0.15, dt=0.0005, inertia_kg_m2=(1.0e-6, 1.0e-6, 2.0e-7),
        )
        ro_2ms = sim.simulate(
            p_omega, 0.005, 15.0, launch_pitch_deg=8.0, launch_roll_deg=5.0,
            duration_s=0.15, dt=0.002, inertia_kg_m2=(1.0e-6, 6.0e-7, 6.0e-7),
        )
        ro_05ms = sim.simulate(
            p_omega, 0.005, 15.0, launch_pitch_deg=8.0, launch_roll_deg=5.0,
            duration_s=0.15, dt=0.0005, inertia_kg_m2=(1.0e-6, 6.0e-7, 6.0e-7),
        )
    assert not caught, f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"
    assert ra_2ms.diverged is False and ra_05ms.diverged is False
    assert abs(ra_2ms.distance_m - ra_05ms.distance_m) < 1.0e-4
    assert ro_2ms.diverged is False and ro_05ms.diverged is False
    assert abs(ro_2ms.distance_m - ro_05ms.distance_m) < 1.0e-4
