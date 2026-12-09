"""Regression tests for T-05: 6DoF simulate_batch passivity and full polar finiteness validation."""

from dataclasses import replace
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar


def _base_polar() -> VLMPolar:
    return VLMPolar(
        cl0=0.10,
        cl_alpha=3.2,
        cd0=0.025,
        induced_k=0.35,
        cm0=0.02,
        cm_alpha=-0.30,
        stall_alpha_deg=22.0,
        cl_max=0.95,
        ref_area_m2=0.024,
        ref_chord_m=0.18,
        ref_span_m=0.14,
        panel_count=84,
        cl_beta=-0.05,
        cn_beta=-0.03,
        cy_beta=-0.05,
        cl_p=-0.25,
        cm_q=-0.40,
        cn_r=-0.10,
        cm_alpha_dot=-0.15,
        polhamus_kv=1.1,
        polhamus_cm_coeff=-0.05,
        ref_speed_mps=8.0,
        cd0_re_exp=0.35,
        dihedral_deg=4.0,
        static_margin_norm=0.25,
    )


def test_simulate_batch_rejects_negative_drag_antidamping_and_nan() -> None:
    sim = LightweightFlight6DoF(device="cpu")
    base = _base_polar()
    bad_polars = [
        replace(base, cd0=-0.05),
        replace(base, induced_k=-2.0),
        replace(base, cl_p=1.5),
        replace(base, cm_q=0.5),
        replace(base, cn_r=0.5),
        replace(base, cl_beta=float("nan")),
        replace(base, polhamus_kv=float("nan")),
    ]
    for p in bad_polars:
        res = sim.simulate(p, mass_kg=0.005, launch_speed_mps=8.0, launch_roll_deg=3.0, duration_s=2.0)
        assert res.status == "invalid_input"
