"""Regression tests for T004: 6DoF valid/cy_beta guards, pure-sideslip 3-path parity, C99 int64/shape guards & cache safety."""
from __future__ import annotations

import ctypes
from dataclasses import replace

import numpy as np
import pytest

from milcy.aero import flight_6dof_c99
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar


def _base_polar(**overrides) -> VLMPolar:
    p = VLMPolar(
        cl0=0.08,
        cl_alpha=3.2,
        cm0=0.02,
        cm_alpha=-0.35,
        cd0=0.035,
        induced_k=0.18,
        cl_max=1.1,
        stall_alpha_deg=16.0,
        panel_count=32,
        static_margin_norm=0.12,
        ref_area_m2=0.030,
        ref_chord_m=0.22,
        ref_span_m=0.16,
        dihedral_deg=4.0,
        cy_beta=-0.25,
        valid=True,
    )
    return replace(p, **overrides)


def test_t004_rejects_invalid_polar_and_positive_cy_beta() -> None:
    sim = LightweightFlight6DoF()
    p_invalid = _base_polar(valid=False)
    res_invalid = sim.simulate(p_invalid, 0.005, 8.0, duration_s=1.0)
    assert res_invalid.status == "invalid_input"

    p_pos_cy = _base_polar(cy_beta=0.5, valid=True)
    res_pos_cy = sim.simulate(p_pos_cy, 0.005, 8.0, duration_s=1.0)
    assert res_pos_cy.status == "invalid_input"

    # cy_beta == 0.0 and valid=True must still be accepted
    p_zero_cy = _base_polar(cy_beta=0.0, valid=True)
    res_zero_cy = sim.simulate(p_zero_cy, 0.005, 8.0, duration_s=0.5)
    assert res_zero_cy.status != "invalid_input"


def test_t004_three_path_parity_normal_pure_sideslip_stall_and_gusty(monkeypatch: pytest.MonkeyPatch) -> None:
    polars = [_base_polar(), _base_polar(), _base_polar(), _base_polar()]
    masses = [0.005, 0.005, 0.005, 0.005]
    # 0: normal glide; 1: pure sideslip v_body=(0,0,5) via wind=(0,0,-5) at launch_speed=0;
    # 2: high-stall pitch; 3: gusty flight
    speeds = [8.0, 0.0, 7.0, 8.5]
    pitches = [-4.0, 0.0, 35.0, -2.0]
    winds = [(0.0, 0.0, 0.0), (0.0, 0.0, -5.0), (0.0, 0.0, 0.0), (0.5, 0.0, -0.8)]
    gusts = [0.0, 0.0, 0.0, 0.6]
    seeds = [1, 2, 3, 4]

    kwargs = dict(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=speeds,
        launch_pitches_deg=pitches,
        winds_mps=winds,
        gust_intensities=gusts,
        seeds=seeds,
        duration_s=1.0,
        dt=0.002,
    )

    # Path 1: C99 scalar
    monkeypatch.delenv("MILCY_DISABLE_C99_6DOF", raising=False)
    sim_c99 = LightweightFlight6DoF()
    res_c99 = sim_c99.simulate_batch(**kwargs)

    # Path 2: Pure Python scalar
    monkeypatch.setenv("MILCY_DISABLE_C99_6DOF", "1")
    sim_py = LightweightFlight6DoF()
    res_py = sim_py.simulate_batch(**kwargs)

    # Path 3: Vectorized NumPy
    sim_vec = LightweightFlight6DoF()
    monkeypatch.setattr(sim_vec, "_SCALAR_FASTPATH_MAX_BATCH", 0)
    res_vec = sim_vec.simulate_batch(**kwargs)

    max_diff_c99_py = 0.0
    max_diff_vec_py = 0.0
    for r_c, r_p, r_v in zip(res_c99, res_py, res_vec):
        assert r_c.status == r_p.status == r_v.status
        for attr in ("flight_time_s", "distance_m", "max_altitude_m", "max_ld_ratio", "steady_glide_fraction", "max_abs_roll_deg"):
            max_diff_c99_py = max(max_diff_c99_py, abs(getattr(r_c, attr) - getattr(r_p, attr)))
            max_diff_vec_py = max(max_diff_vec_py, abs(getattr(r_v, attr) - getattr(r_p, attr)))

    assert max_diff_c99_py == 0.0
    assert max_diff_vec_py <= 1.0e-12


def test_t004_c99_int64_steps_and_shape_bounds_guards() -> None:
    lib = flight_6dof_c99.get_c99_rk4_kernel()
    if lib is not None:
        assert lib.simulate_batch_rk4_c99.argtypes[1] is ctypes.c_int64

    p = _base_polar()
    common = dict(
        B=1,
        steps=1,
        dt=0.002,
        rho=1.225,
        g=9.80665,
        polars=[p],
        masses_kg=[0.005],
        cl_beta_list=[-0.05],
        I_mat_np=np.eye(3, dtype=np.float64)[None, :, :] * 1e-5,
        I_inv_np=np.eye(3, dtype=np.float64)[None, :, :] * 1e5,
        y0_np=np.zeros((1, 13), dtype=np.float64),
        winds=[(0.0, 0.0, 0.0)],
        gusts=[0.0],
        alts=[1.5],
        rolls=[0.0],
        gs1_np=np.zeros((1, 3), dtype=np.float64),
        gs2_np=np.zeros((1, 3), dtype=np.float64),
        gst_np=np.zeros((1, 3), dtype=np.float64),
        rg_np=np.zeros((1,), dtype=np.float64),
        noise_np=None,
    )

    with pytest.raises(ValueError, match="B must be a positive int"):
        flight_6dof_c99.run_c99_scalar_batch(**{**common, "B": 0})
    with pytest.raises(ValueError, match="steps must be a non-negative int"):
        flight_6dof_c99.run_c99_scalar_batch(**{**common, "steps": -1})
    with pytest.raises(ValueError, match="y0_np"):
        flight_6dof_c99.run_c99_scalar_batch(**{**common, "y0_np": np.zeros((1, 10), dtype=np.float64)})
    with pytest.raises(ValueError, match="noise_np"):
        flight_6dof_c99.run_c99_scalar_batch(**{**common, "noise_np": np.zeros((2, 1, 4), dtype=np.float64)})


def test_t004_kernel_cache_not_poisoned_by_transient_empty_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MILCY_DISABLE_C99_6DOF", raising=False)
    monkeypatch.delenv("MILCY_C99_CC", raising=False)
    monkeypatch.delenv("CC", raising=False)

    orig_path = flight_6dof_c99.os.environ.get("PATH", "")
    # Simulate transient missing compiler in PATH
    monkeypatch.setenv("PATH", "")
    assert flight_6dof_c99.get_c99_rk4_kernel() is None

    # Restore PATH; kernel must load cleanly without cache poisoning
    monkeypatch.setenv("PATH", orig_path)
    lib = flight_6dof_c99.get_c99_rk4_kernel()
    if flight_6dof_c99._find_compiler() is not None:
        assert lib is not None
