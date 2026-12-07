"""Regression tests for BILL-007: C99 ctypes RK4 kernel exact parity & Pure-Python fallback."""

from __future__ import annotations

import math
from typing import List, Tuple

import pytest

from milcy.aero._rk4_native import get_c99_rk4_kernel, is_native_disabled
from milcy.aero.flight_6dof import FlightSummary, LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar


def _polar(**overrides: object) -> VLMPolar:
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


def _assert_summary_parity(a: FlightSummary, b: FlightSummary, tol: float = 1.0e-12) -> None:
    assert a.status == b.status
    assert a.landed == b.landed
    assert a.crashed == b.crashed
    assert a.diverged == b.diverged
    assert math.isclose(a.flight_time_s, b.flight_time_s, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.distance_m, b.distance_m, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.max_altitude_m, b.max_altitude_m, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.max_ld_ratio, b.max_ld_ratio, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.steady_glide_fraction, b.steady_glide_fraction, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.stability, b.stability, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.max_abs_roll_deg, b.max_abs_roll_deg, rel_tol=0.0, abs_tol=tol)
    assert math.isclose(a.ground_skim_fraction, b.ground_skim_fraction, rel_tol=0.0, abs_tol=tol)


def test_bill007_c99_kernel_loads_and_matches_pure_python_normal_and_stiff_flights(monkeypatch: pytest.MonkeyPatch) -> None:
    """C99 kernel must load cleanly and match Pure-Python scalar path within <= 1e-12 across diverse flights."""
    lib = get_c99_rk4_kernel()
    assert lib is not None, "Expected gcc/C99 kernel to compile and load"

    sim = LightweightFlight6DoF(device="cpu")
    cases: List[Tuple[VLMPolar, dict[str, object]]] = [
        # 1. Calm glide
        (_polar(), dict(mass_kg=0.005, launch_speed_mps=8.0, launch_pitch_deg=0.0, duration_s=4.0)),
        # 2. Dryden turbulence + asymmetric roll/yaw
        (
            _polar(cl_roll0=0.003, cn_yaw0=0.001),
            dict(
                mass_kg=0.005, launch_speed_mps=10.0, launch_pitch_deg=4.0, launch_roll_deg=6.0,
                wind_mps=(-1.2, 0.25, 0.8), gust_intensity=0.7, seed=123, duration_s=4.0,
            ),
        ),
        # 3. High-alpha post-stall climb
        (_polar(), dict(mass_kg=0.005, launch_speed_mps=6.5, launch_pitch_deg=35.0, duration_s=3.0)),
        # 4. Stiff translational drag + off-diagonal inertia (n_sub > 1)
        (
            _polar(),
            dict(
                mass_kg=0.0005, launch_speed_mps=8.0, wind_mps=(0.0, 15.0, 0.0),
                inertia_kg_m2=(5.0e-6, 3.0e-5, 2.5e-5), inertia_products_kg_m2=(-4.95e-6, 0.0, 0.0),
                duration_s=0.4, dt=0.002,
            ),
        ),
        # 5. Legacy cd0 (without split refs)
        (_polar(cd0_friction_ref=None, cd0_form_ref=None), dict(mass_kg=0.005, launch_speed_mps=8.0, duration_s=3.0)),
    ]

    for idx, (pol, kw) in enumerate(cases):
        monkeypatch.delenv("MILCY_DISABLE_NATIVE_6DOF", raising=False)
        assert not is_native_disabled()
        res_c99 = sim.simulate(pol, **kw)  # type: ignore[arg-type]

        monkeypatch.setenv("MILCY_DISABLE_NATIVE_6DOF", "1")
        assert is_native_disabled()
        assert get_c99_rk4_kernel() is None
        res_py = sim.simulate(pol, **kw)  # type: ignore[arg-type]

        _assert_summary_parity(res_c99, res_py, tol=1.0e-12)
        assert res_c99.diverged is False, f"Case {idx} unexpectedly diverged"


def test_bill007_c99_matches_pure_python_on_chaos_nan_inf_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """CHAOS-07/08 edge cases (NaN/Inf/negative inertia/gust=NaN/sm_norm=NaN/cl_max<0) must match identically."""
    sim = LightweightFlight6DoF(device="cpu")
    edge_cases: List[Tuple[VLMPolar, dict[str, object]]] = [
        (_polar(cl_max=float("nan")), dict(mass_kg=0.005, launch_speed_mps=8.0, duration_s=0.2)),
        (_polar(polhamus_kv=float("nan")), dict(mass_kg=0.005, launch_speed_mps=8.0, duration_s=0.2)),
        (_polar(static_margin_norm=float("nan")), dict(mass_kg=0.005, launch_speed_mps=8.0, duration_s=0.2)),
        (_polar(cl_max=-0.5), dict(mass_kg=0.005, launch_speed_mps=8.0, duration_s=0.2)),
        (_polar(), dict(mass_kg=0.005, launch_speed_mps=8.0, wind_mps=(float("inf"), float("-inf"), 0.0), duration_s=0.1)),
        (_polar(), dict(mass_kg=float("nan"), launch_speed_mps=8.0, duration_s=0.1)),
        (_polar(), dict(mass_kg=0.005, launch_speed_mps=8.0, inertia_kg_m2=(-1e-5, 1e-5, 1e-5), duration_s=0.1)),
        (_polar(), dict(mass_kg=0.005, launch_speed_mps=8.0, gust_intensity=float("nan"), duration_s=0.1)),
    ]

    for idx, (pol, kw) in enumerate(edge_cases):
        monkeypatch.delenv("MILCY_DISABLE_NATIVE_6DOF", raising=False)
        res_c99 = sim.simulate(pol, **kw)  # type: ignore[arg-type]

        monkeypatch.setenv("MILCY_DISABLE_NATIVE_6DOF", "1")
        res_py = sim.simulate(pol, **kw)  # type: ignore[arg-type]

        _assert_summary_parity(res_c99, res_py, tol=1.0e-12)
        if idx != 3:
            if idx != 2:
                assert res_c99.diverged is True
            else:
                assert res_c99.stability <= 0.5 + 1.0e-12
