"""Regression tests for Issue #173: added-mass Coriolis coupling without double-counting steady VLM Cm_alpha."""

from __future__ import annotations

import math

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar


def _steady_polar() -> VLMPolar:
    return VLMPolar(
        cl0=0.04, cl_alpha=2.0, cm0=0.01, cm_alpha=-0.22,
        cd0=0.02, induced_k=0.35, cl_max=0.9, stall_alpha_deg=20.0,
        panel_count=32, ref_area_m2=0.03, ref_chord_m=0.25, ref_span_m=0.16,
        static_margin_norm=0.11, dihedral_deg=4.0, elevon_deg=2.0,
        cl_roll0=0.0, cn_yaw0=0.0, cn_beta=-0.05, cy_beta=-0.2, cl_beta=-0.06,
        polhamus_kv=1.0, cm_q=-0.8, cl_p=-0.4, cn_r=-0.2, cm_alpha_dot=-0.25, valid=True,
    )


def test_iss173_added_mass_coriolis_preserves_stability_and_parity() -> None:
    """Added-mass Coriolis coupling must keep C99/Python/Vectorized parity and not destabilize steady flight."""
    pol = _steady_polar()
    kwargs = dict(
        polars=[pol],
        masses_kg=[0.005],
        inertias_kg_m2=[(1.5e-5, 4.0e-5, 3.0e-5)],
        launch_speeds_mps=[7.5],
        launch_pitches_deg=[4.0],
        launch_altitudes_m=[1.5],
        duration_s=3.0,
        dt=0.002,
    )
    sim_c99 = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_py = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_py._USE_C99_KERNEL = False
    sim_vec = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    r_c99 = sim_c99.simulate_batch(**kwargs)[0]  # type: ignore[arg-type]
    r_py = sim_py.simulate_batch(**kwargs)[0]  # type: ignore[arg-type]
    r_vec = sim_vec.simulate_batch(**kwargs)[0]  # type: ignore[arg-type]

    assert r_c99.distance_m > 3.0 and not r_c99.crashed
    assert math.isclose(r_c99.distance_m, r_py.distance_m, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(r_c99.distance_m, r_vec.distance_m, rel_tol=1e-9, abs_tol=1e-9)
