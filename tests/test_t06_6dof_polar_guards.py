"""Regression tests for Ticket T-06 (EIN-01):
VLMPolar 12-field finiteness guards, static_margin_norm NaN->1.0 prevention,
and duration_s/dt validation in LightweightFlight6DoF.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar


def _base_polar() -> VLMPolar:
    return VLMPolar(
        cl0=0.05,
        cl_alpha=2.8,
        cm0=0.015,
        cm_alpha=-0.25,
        cd0=0.03,
        induced_k=0.35,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.03,
        ref_chord_m=0.22,
        ref_span_m=0.18,
        static_margin_norm=0.3,
        dihedral_deg=5.0,
        cn_beta=-0.08,
        cy_beta=-0.25,
        cl_beta=-0.07,
        polhamus_kv=0.8,
    )


GUARDED_12_FIELDS = (
    "static_margin_norm",
    "cl_max",
    "polhamus_kv",
    "polhamus_cm_coeff",
    "cm_q",
    "cm_alpha_dot",
    "cl_p",
    "cn_r",
    "cl_beta",
    "dihedral_deg",
    "ref_speed_mps",
    "cd0_re_exp",
)


@pytest.mark.parametrize("field_name", GUARDED_12_FIELDS)
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_vlm_polar_12_fields_nonfinite_rejected_scalar_and_vectorized(
    field_name: str,
    bad_val: float,
) -> None:
    sim = LightweightFlight6DoF(device="cpu")
    bad_polar = replace(_base_polar(), **{field_name: bad_val})

    # Scalar fast path (B=1)
    rs = sim.simulate_batch([bad_polar], [0.005], [8.0], duration_s=0.5)[0]
    assert rs.status == "invalid_input"
    assert rs.diverged is True
    assert rs.crashed is True
    assert rs.stability == 0.0

    # Vectorized path (B=129)
    rv = sim.simulate_batch([bad_polar] * 129, [0.005] * 129, [8.0] * 129, duration_s=0.5)[0]
    assert rv.status == "invalid_input"
    assert rv.diverged is True
    assert rv.crashed is True
    assert rv.stability == 0.0


def test_cl_beta_none_and_valid_finite_polar_unchanged() -> None:
    sim = LightweightFlight6DoF(device="cpu")
    p_valid = _base_polar()
    p_none_cl_beta = replace(p_valid, cl_beta=None)

    res_valid = sim.simulate_batch([p_valid], [0.005], [8.0], duration_s=1.0)[0]
    res_none = sim.simulate_batch([p_none_cl_beta], [0.005], [8.0], duration_s=1.0)[0]

    assert res_valid.status != "invalid_input"
    assert res_valid.diverged is False
    assert 0.0 < res_valid.stability <= 1.0
    assert res_none.status != "invalid_input"
    assert res_none.diverged is False


@pytest.mark.parametrize("bad_dt", [0.0, -0.002, float("nan"), float("inf")])
def test_invalid_dt_raises_value_error(bad_dt: float) -> None:
    sim = LightweightFlight6DoF(device="cpu")
    with pytest.raises(ValueError, match="Invalid dt"):
        sim.simulate_batch([_base_polar()], [0.005], [8.0], duration_s=1.0, dt=bad_dt)


@pytest.mark.parametrize("bad_duration", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_duration_s_raises_value_error(bad_duration: float) -> None:
    sim = LightweightFlight6DoF(device="cpu")
    with pytest.raises(ValueError, match="Invalid duration_s"):
        sim.simulate_batch([_base_polar()], [0.005], [8.0], duration_s=bad_duration, dt=0.002)
