"""Regression tests for Audit T-02: 6DoF single-entry guards (F-02, F-03, E-04) & vectorized lane guard (VN-03)."""
from __future__ import annotations

import warnings
import numpy as np

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar


def _valid_polar(**overrides) -> VLMPolar:
    kw = dict(
        cl0=0.05,
        cl_alpha=2.2,
        cm0=0.02,
        cm_alpha=-0.25,
        cd0=0.04,
        induced_k=0.30,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.025,
        ref_chord_m=0.18,
        ref_span_m=0.16,
        static_margin_norm=0.12,
        dihedral_deg=5.0,
        elevon_deg=2.0,
        ref_speed_mps=8.0,
        valid=True,
    )
    kw.update(overrides)
    return VLMPolar(**kw)


def test_t02_f02_invalid_polar_rejected():
    """F-02 [P0]: VLMPolar with valid=False must be rejected as invalid_input."""
    sim = LightweightFlight6DoF(device="cpu")
    p = _valid_polar(valid=False, panel_count=0)
    res = sim.simulate_batch([p], [0.005], [8.0])[0]
    assert res.status == "invalid_input"
    assert res.landed is False
    assert res.distance_m == 0.0


def test_t02_f03_non_spd_inertia_and_bool_inputs_rejected():
    """F-03 [P0]: Non-SPD inertia tensor and bool inputs must be rejected as invalid_input."""
    sim = LightweightFlight6DoF(device="cpu")
    p = _valid_polar()
    # Non-SPD: eigenvalues are (-1e-5, 1e-5, 3e-5)
    res_non_spd = sim.simulate_batch(
        [p],
        [0.005],
        [8.0],
        inertias_kg_m2=[(1.0e-5, 1.0e-5, 1.0e-5)],
        inertia_products_kg_m2=[(2.0e-5, 0.0, 0.0)],
    )[0]
    assert res_non_spd.status == "invalid_input"
    assert res_non_spd.landed is False

    # Bool inputs must be rejected
    res_bool_m = sim.simulate_batch([p], [True], [8.0])[0]
    assert res_bool_m.status == "invalid_input"
    res_bool_v = sim.simulate_batch([p], [0.005], [np.bool_(True)])[0]
    assert res_bool_v.status == "invalid_input"
    res_bool_alt = sim.simulate_batch([p], [0.005], [8.0], launch_altitudes_m=[True])[0]
    assert res_bool_alt.status == "invalid_input"


def test_t02_e04_anti_passive_derivatives_rejected():
    """E-04 [P1]: Anti-passive cm_alpha_dot > 0 or cy_beta > 0 must be rejected as invalid_input."""
    sim = LightweightFlight6DoF(device="cpu")
    p_bad_cmad = _valid_polar(cm_alpha_dot=0.25)
    p_bad_cyb = _valid_polar(cy_beta=0.30)
    res1 = sim.simulate_batch([p_bad_cmad], [0.005], [8.0])[0]
    res2 = sim.simulate_batch([p_bad_cyb], [0.005], [8.0])[0]
    assert res1.status == "invalid_input"
    assert res2.status == "invalid_input"


def test_t02_vn03_vectorized_mixed_stiffness_no_overflow_and_parity():
    """VN-03 [P1]: Vectorized path with mixed stiffness produces no overflow warnings and matches scalar."""
    sim = LightweightFlight6DoF(device="cpu")
    p_norm = _valid_polar()
    p_stiff = _valid_polar(cm_alpha=-2.0, cm_q=-3.0)
    # Compare scalar (B=2) vs vectorized (temporarily bypassing scalar fastpath on an instance copy)
    res_scalar = sim.simulate_batch(
        [p_norm, p_stiff],
        [0.005, 0.005],
        [8.0, 10.0],
        inertias_kg_m2=[(2e-5, 2e-5, 3e-5), (1e-6, 1e-6, 1.5e-6)],
        duration_s=1.0,
        dt=0.002,
    )
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0  # test instance override only
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res_vec = sim_vec.simulate_batch(
            [p_norm, p_stiff],
            [0.005, 0.005],
            [8.0, 10.0],
            inertias_kg_m2=[(2e-5, 2e-5, 3e-5), (1e-6, 1e-6, 1.5e-6)],
            duration_s=1.0,
            dt=0.002,
        )
    overflow_warns = [w for w in caught if "overflow" in str(w.message).lower()]
    assert not overflow_warns, f"Unexpected overflow warnings: {[str(w.message) for w in overflow_warns]}"
    for rs, rv in zip(res_scalar, res_vec):
        assert rs.status == rv.status
        assert abs(rs.distance_m - rv.distance_m) < 1e-9
