"""Regression tests for BILL-010 (TO-03 Option B): 6DoF landing linear interpolation (y=0)."""

from __future__ import annotations

import math

import pytest

from milcy.aero.flight_6dof import FlightSummary, LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar


def _test_polar(**overrides: object) -> VLMPolar:
    kw: dict[str, object] = dict(
        cl0=0.03,
        cl_alpha=1.65,
        cm0=0.012,
        cm_alpha=-0.18,
        cd0=0.025,
        induced_k=0.48,
        cl_max=1.05,
        stall_alpha_deg=16.0,
        panel_count=24,
        ref_area_m2=0.027,
        ref_chord_m=0.25,
        ref_span_m=0.17,
        static_margin_norm=0.38,
        dihedral_deg=4.5,
        cl_beta=-0.09,
        cn_beta=-0.04,
        cy_beta=-0.12,
        polhamus_kv=0.95,
        cd0_friction_ref=0.011,
        cd0_form_ref=0.014,
    )
    kw.update(overrides)
    return VLMPolar(**kw)  # type: ignore[arg-type]


def _assert_3way_parity(a: FlightSummary, b: FlightSummary, tol: float = 1.0e-12) -> None:
    assert a.status == b.status
    assert a.landed == b.landed and a.crashed == b.crashed and a.diverged == b.diverged
    for fld in (
        "flight_time_s",
        "distance_m",
        "max_altitude_m",
        "max_ld_ratio",
        "steady_glide_fraction",
        "stability",
        "max_abs_roll_deg",
        "ground_skim_fraction",
    ):
        assert math.isclose(getattr(a, fld), getattr(b, fld), rel_tol=tol, abs_tol=tol), (
            f"{fld}: {getattr(a, fld)} vs {getattr(b, fld)}"
        )


def test_bill010_three_path_landing_interpolation_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """C99, Pure-Python scalar, and NumPy vectorized paths must agree <= 1e-12 on interpolated landing."""
    pol = _test_polar()
    cases = [
        dict(mass_kg=0.005, launch_speed_mps=8.0, launch_pitch_deg=0.0, launch_altitude_m=1.5, duration_s=5.0, dt=0.002),
        dict(
            mass_kg=0.005, launch_speed_mps=9.5, launch_pitch_deg=3.0, launch_roll_deg=5.0,
            wind_mps=(-0.8, -0.1, 0.4), gust_intensity=0.4, seed=99, launch_altitude_m=1.2, duration_s=5.0, dt=0.002,
        ),
        # Launch right at y=0 (frac=0 boundary)
        dict(mass_kg=0.005, launch_speed_mps=8.0, launch_pitch_deg=-5.0, launch_altitude_m=0.0, duration_s=1.0, dt=0.002),
    ]

    sim_c99 = LightweightFlight6DoF(device="cpu")
    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    for kw in cases:
        monkeypatch.delenv("MILCY_DISABLE_NATIVE_6DOF", raising=False)
        r_c99 = sim_c99.simulate(pol, **kw)  # type: ignore[arg-type]
        r_vec = sim_vec.simulate(pol, **kw)  # type: ignore[arg-type]

        monkeypatch.setenv("MILCY_DISABLE_NATIVE_6DOF", "1")
        r_sc = sim_sc.simulate(pol, **kw)  # type: ignore[arg-type]

        _assert_3way_parity(r_c99, r_sc, tol=1.0e-12)
        _assert_3way_parity(r_c99, r_vec, tol=1.0e-12)
        assert r_c99.landed is True


def test_bill010_second_order_dt_convergence_with_landing_interpolation() -> None:
    """Linear landing interpolation at y=0 must eliminate O(dt) quantization and achieve ~O(dt^2) convergence."""
    pol = _test_polar()
    sim = LightweightFlight6DoF(device="cpu")
    kw_base = dict(mass_kg=0.005, launch_speed_mps=8.0, launch_pitch_deg=0.0, launch_altitude_m=1.5, duration_s=5.0)

    ref = sim.simulate(pol, dt=0.0001, **kw_base)  # type: ignore[arg-type]
    assert ref.landed is True

    # Note: flight_time_s must NOT be an exact integer multiple of dt=0.002
    r_2ms = sim.simulate(pol, dt=0.002, **kw_base)  # type: ignore[arg-type]
    r_1ms = sim.simulate(pol, dt=0.001, **kw_base)  # type: ignore[arg-type]
    r_05ms = sim.simulate(pol, dt=0.0005, **kw_base)  # type: ignore[arg-type]

    err_t_2 = abs(r_2ms.flight_time_s - ref.flight_time_s)
    err_t_1 = abs(r_1ms.flight_time_s - ref.flight_time_s)
    err_t_05 = abs(r_05ms.flight_time_s - ref.flight_time_s)
    err_d_2 = abs(r_2ms.distance_m - ref.distance_m)
    err_d_05 = abs(r_05ms.distance_m - ref.distance_m)

    # Error at dt=2ms must be sub-microsecond/sub-1e-5 (far below O(dt)=2e-3 quantization)
    assert err_t_2 < 1.0e-5, f"Landing time error too large for O(dt^2): {err_t_2}"
    assert err_d_2 < 1.0e-4, f"Landing distance error too large for O(dt^2): {err_d_2}"
    # Halving dt from 2ms -> 0.5ms (4x finer) must shrink error by >= 8x (2nd order ~ 16x)
    assert err_t_05 <= err_t_2 / 8.0 + 1.0e-12
    assert err_d_05 <= err_d_2 / 8.0 + 1.0e-12
    assert err_t_1 < err_t_2 + 1.0e-12
