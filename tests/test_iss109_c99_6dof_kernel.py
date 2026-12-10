"""Strict parity, fallback, and small-batch throughput tests for optional C99 6DoF RK4 kernel (Issues #103, #109)."""

from __future__ import annotations

import time
from typing import List

import pytest

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.flight_6dof_c99 import (
    C99_COMPILE_FLAGS,
    get_c99_rk4_kernel,
    run_c99_scalar_batch,
)
from milcy.aero.vlm import VLMPolar


def _make_polar(**overrides: object) -> VLMPolar:
    base = dict(
        cl0=0.08,
        cl_alpha=2.4,
        cm0=0.04,
        cm_alpha=-0.28,
        cd0=0.032,
        induced_k=0.34,
        cl_max=0.95,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.025,
        ref_chord_m=0.14,
        ref_span_m=0.18,
        static_margin_norm=0.25,
        dihedral_deg=4.0,
        polhamus_kv=0.35,
        ref_speed_mps=8.0,
        cd0_re_exp=0.35,
    )
    base.update(overrides)
    return VLMPolar(**base)  # type: ignore[arg-type]


def test_iss109_compile_flags_enforce_ffp_contract_off() -> None:
    """#109 AC1: C99 build flags must enforce -ffp-contract=off and -fno-fast-math to prevent FMA ULP drift."""
    assert "-ffp-contract=off" in C99_COMPILE_FLAGS
    assert "-fno-fast-math" in C99_COMPILE_FLAGS
    assert "-std=c99" in C99_COMPILE_FLAGS


def test_iss109_c99_vs_pure_python_strict_parity_all_regimes() -> None:
    """#109 AC2: C99 kernel must strictly match Pure Python scalar kernel across all trajectory regimes."""
    if get_c99_rk4_kernel() is None:
        return

    polars: List[VLMPolar] = [
        # 0: Nominal landing (legacy cd0 scaling)
        _make_polar(),
        # 1: Component-wise cd0 scaling (Re^-0.5 / Re^-exp / Re^0)
        _make_polar(cd0=0.036, cd0_lam=0.014, cd0_re_form=0.012, cd0_const=0.010),
        # 2: High-speed dive / crash
        _make_polar(cl0=-0.05, cm0=-0.08, cm_alpha=-0.10),
        # 3: Deep post-stall + Polhamus vortex lift
        _make_polar(polhamus_kv=0.90, stall_alpha_deg=12.0),
        # 4: Reverse / backward airflow (strong headwind)
        _make_polar(),
        # 5: Diverged trajectory (extreme pitch instability / tiny inertia -> angular velocity > 90 rad/s)
        _make_polar(cl_alpha=5.0, cm_alpha=2.5, cm_q=0.0, cm_alpha_dot=0.0),
        # 6: Low-altitude ground-skim & bounce/flare regime
        _make_polar(cl0=0.14, cm0=0.06),
        # 7: Dryden turbulence + roll gust
        _make_polar(cd0=0.035, cd0_lam=0.015, cd0_re_form=0.010, cd0_const=0.010),
        # 8: Stiff/tiny inertia triggering adaptive sub-stepping (n_sub > 1)
        _make_polar(cm_alpha=-0.65, cm_q=-1.8),
        # 9: Short-duration timeout (never reaches ground)
        _make_polar(cl0=0.12, cm0=0.05),
    ]
    masses = [0.005] * len(polars)
    speeds = [7.5, 6.0, 22.0, 8.0, 1.0, 25.0, 6.5, 8.0, 9.0, 7.0]
    pitches = [0.0, 2.0, -55.0, 35.0, 5.0, 0.0, -2.0, 3.0, 0.0, 10.0]
    rolls = [0.0, 5.0, 10.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0]
    alts = [0.8, 0.8, 1.2, 1.5, 1.5, 5.0, 0.14, 1.5, 1.5, 25.0]
    winds = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (6.0, 0.0, 0.0),  # tailwind > launch speed -> backward relative airflow (vx < 0)
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.5, -0.2, 0.4),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    ]
    gusts = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, 0.0, 0.0]
    in0 = (1.5e-5, 3.0e-5, 2.0e-5)
    inertias = [in0] * len(polars)
    inertias[5] = (1.0e-7, 1.0e-7, 1.0e-7)  # triggers diverged (>90 rad/s)
    inertias[8] = (2.0e-7, 4.0e-7, 3.0e-7)  # stiff rotational dynamics -> n_sub > 1

    kwargs = dict(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=speeds,
        launch_pitches_deg=pitches,
        launch_rolls_deg=rolls,
        launch_altitudes_m=alts,
        winds_mps=winds,
        gust_intensities=gusts,
        seeds=[42 + i for i in range(len(polars))],
        inertias_kg_m2=inertias,
        duration_s=3.5,
        dt=0.002,
    )

    sim_py = LightweightFlight6DoF(device="cpu")
    sim_py._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_py._USE_C99_KERNEL = False
    res_py = sim_py.simulate_batch(**kwargs)  # type: ignore[arg-type]

    sim_c99 = LightweightFlight6DoF(device="cpu")
    sim_c99._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_c99._USE_C99_KERNEL = True
    res_c99 = sim_c99.simulate_batch(**kwargs)  # type: ignore[arg-type]

    # Verify we actually exercised all core statuses
    statuses = {r.status for r in res_py}
    assert {"landed", "crashed", "diverged", "timeout"}.issubset(statuses), f"Missing statuses: {statuses}"
    assert res_py[6].ground_skim_fraction > 0.0

    float_fields = (
        "flight_time_s",
        "distance_m",
        "max_altitude_m",
        "max_ld_ratio",
        "steady_glide_fraction",
        "stability",
        "max_abs_roll_deg",
        "ground_skim_fraction",
    )
    for idx, (rp, rc) in enumerate(zip(res_py, res_c99)):
        assert rc.status == rp.status, f"case {idx}: status mismatch {rc.status} vs {rp.status}"
        assert rc.landed == rp.landed
        assert rc.crashed == rp.crashed
        assert rc.diverged == rp.diverged
        for field in float_fields:
            vp, vc = getattr(rp, field), getattr(rc, field)
            assert vc == pytest.approx(vp, rel=1e-10, abs=1e-10), f"case {idx} field {field}: {vc} vs {vp}"


def test_iss109_automatic_pure_python_fallback_when_compiler_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """#109 AC3: Missing C compiler or MILCY_DISABLE_C99_6DOF=1 must silently fall back to Pure Python."""
    assert get_c99_rk4_kernel(compiler="__nonexistent_milcy_cc__", force_rebuild=True) is None
    assert (
        run_c99_scalar_batch(
            B=0, steps=1, dt=0.002, rho=1.225, g=9.80665,
            polars=[], masses_kg=[], cl_beta_list=[],
            I_mat_np=None, I_inv_np=None, y0_np=None,  # type: ignore[arg-type]
            winds=[], gusts=[], alts=[], rolls=[],
            gs1_np=None, gs2_np=None, gst_np=None, rg_np=None, noise_np=None,  # type: ignore[arg-type]
            compiler="__nonexistent_milcy_cc__",
        )
        is None
    )

    pol = _make_polar()
    sim = LightweightFlight6DoF(device="cpu")
    sim._SCALAR_FASTPATH_MAX_BATCH = 64

    monkeypatch.setenv("MILCY_DISABLE_C99_6DOF", "1")
    assert get_c99_rk4_kernel() is None
    res_fallback = sim.simulate_batch([pol], [0.005], [8.0], duration_s=1.0, dt=0.002)
    assert len(res_fallback) == 1
    assert res_fallback[0].distance_m > 0.0


def test_iss109_small_batch_c99_speedup() -> None:
    """#109 AC2: Small batches (B=1..3) with C99 kernel must achieve substantial wall-clock speedup over Pure Python."""
    if get_c99_rk4_kernel() is None:
        return

    pol = _make_polar()
    sim_py = LightweightFlight6DoF(device="cpu")
    sim_py._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_py._USE_C99_KERNEL = False

    sim_c99 = LightweightFlight6DoF(device="cpu")
    sim_c99._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_c99._USE_C99_KERNEL = True

    # Warm up C99 shared library load
    sim_c99.simulate_batch([pol], [0.005], [8.0], duration_s=0.5, dt=0.002)

    for b in (1, 2, 3):
        pols = [pol] * b
        ms = [0.005] * b
        vs = [8.0] * b
        t0 = time.perf_counter()
        r_py = sim_py.simulate_batch(pols, ms, vs, duration_s=4.0, dt=0.002)
        dt_py = time.perf_counter() - t0

        t1 = time.perf_counter()
        r_c99 = sim_c99.simulate_batch(pols, ms, vs, duration_s=4.0, dt=0.002)
        dt_c99 = time.perf_counter() - t1

        assert r_c99[0].distance_m == pytest.approx(r_py[0].distance_m, rel=1e-10, abs=1e-10)
        assert dt_c99 < dt_py * 0.25, f"Expected >=4x speedup for B={b}, got {dt_py / max(dt_c99, 1e-9):.2f}x"


def test_t008_large_batch_c99_dispatch_parity_and_speedup() -> None:
    """T008: CPU simulate_batch must dispatch C99 for B >= 129 with rtol <= 1e-12 and >= 1.3x speedup."""
    if get_c99_rk4_kernel() is None:
        return

    sim_default = LightweightFlight6DoF(device="cpu")
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    # Warm up C99 library load
    sim_default.simulate_batch([_make_polar()], [0.005], [8.0], duration_s=0.2, dt=0.002)

    float_fields = (
        "flight_time_s",
        "distance_m",
        "max_altitude_m",
        "max_ld_ratio",
        "steady_glide_fraction",
        "stability",
        "max_abs_roll_deg",
        "ground_skim_fraction",
    )
    for b in (129, 256):
        pols = [_make_polar(cm0=0.02 + 0.002 * (i % 10)) for i in range(b)]
        masses = [0.0045 + 0.0002 * (i % 6) for i in range(b)]
        speeds = [6.0 + 0.6 * (i % 8) for i in range(b)]
        pitches = [-2.0 + 1.0 * (i % 5) for i in range(b)]
        rolls = [(-4.0 if i % 2 else 4.0) if i % 3 == 0 else 0.0 for i in range(b)]
        alts = [0.5 + 0.15 * (i % 10) for i in range(b)]
        gusts = [0.35 if i % 4 == 0 else 0.0 for i in range(b)]
        seeds = [500 + i for i in range(b)]

        t0 = time.perf_counter()
        res_c99 = sim_default.simulate_batch(
            pols, masses, speeds,
            launch_pitches_deg=pitches, launch_rolls_deg=rolls, launch_altitudes_m=alts,
            gust_intensities=gusts, seeds=seeds, duration_s=4.0, dt=0.002,
        )
        dt_c99 = time.perf_counter() - t0

        t1 = time.perf_counter()
        res_vec = sim_vec.simulate_batch(
            pols, masses, speeds,
            launch_pitches_deg=pitches, launch_rolls_deg=rolls, launch_altitudes_m=alts,
            gust_intensities=gusts, seeds=seeds, duration_s=4.0, dt=0.002,
        )
        dt_vec = time.perf_counter() - t1

        assert dt_vec / max(dt_c99, 1e-9) >= 1.3, f"B={b}: expected >=1.3x speedup, got {dt_vec / max(dt_c99, 1e-9):.2f}x"
        for idx, (rc, rv) in enumerate(zip(res_c99, res_vec)):
            assert rc.status == rv.status, f"B={b} idx={idx}: {rc.status} vs {rv.status}"
            for field in float_fields:
                vc, vv = getattr(rc, field), getattr(rv, field)
                assert vc == pytest.approx(vv, rel=1e-12, abs=1e-12), f"B={b} idx={idx} {field}: {vc} vs {vv}"


def test_t008_large_batch_c99_disabled_falls_back_to_vectorized_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """T008: When MILCY_DISABLE_C99_6DOF=1, B >= 129 must fall back to Vectorized NumPy (not Python scalar)."""
    monkeypatch.setenv("MILCY_DISABLE_C99_6DOF", "1")
    sim = LightweightFlight6DoF(device="cpu")

    def _forbid_python_scalar(*args: object, **kwargs: object) -> List[object]:
        raise AssertionError("B=129 with C99 disabled must not enter Pure Python scalar loop")

    monkeypatch.setattr(sim, "_simulate_batch_cpu_scalar", _forbid_python_scalar)
    pols = [_make_polar()] * 129
    res = sim.simulate_batch(pols, [0.005] * 129, [8.0] * 129, duration_s=0.1, dt=0.002)
    assert len(res) == 129
    assert all(r.distance_m > 0.0 for r in res)
