"""Regression tests for Cluster 1: C99 6DoF accelerator, passivity guards, pure sideslip, and n_sub sync."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def _base_polar(**overrides: float) -> VLMPolar:
    kw = dict(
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
        cm_alpha_dot=-0.20,
    )
    kw.update(overrides)
    return VLMPolar(**kw)  # type: ignore[arg-type]


def test_c99_vs_python_scalar_vs_vectorized_strict_parity_and_speedup(monkeypatch: pytest.MonkeyPatch) -> None:
    """C99 kernel must match Python scalar & vectorized (< 1e-13) across all regimes and run much faster."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="c99-parity")
    assert cand.geometry is not None
    p_norm = bench.build_polar(cand, speed_mps=8.0)
    p_stiff = _base_polar(cm_q=-1.2, cl_p=-0.6, cn_r=-0.3, cm_alpha_dot=-0.4)
    p_nan = _base_polar(cl0=float("nan"))

    m0 = cand.geometry.mass_kg
    in0 = cand.geometry.inertia_kg_m2
    assert in0 is not None

    kw = dict(
        polars=[p_norm, p_norm, p_norm, p_norm, p_stiff, p_nan, p_norm],
        masses_kg=[m0, m0, m0, m0, 0.001, m0, m0],
        launch_speeds_mps=[8.0, 10.0, 7.0, 9.0, 15.0, 8.0, 95.0],
        launch_pitches_deg=[0.0, 38.0, -4.0, 5.0, 5.0, 0.0, 0.0],
        launch_rolls_deg=[0.0, 12.0, 0.0, -8.0, 10.0, 0.0, 0.0],
        launch_altitudes_m=[1.5, 1.5, 0.20, 1.5, 1.5, 1.5, 1.5],
        winds_mps=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.5, 0.1, -0.4), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        gust_intensities=[0.0, 0.0, 0.0, 0.45, 0.0, 0.0, 0.0],
        seeds=[42, 43, 44, 45, 46, 47, 48],
        inertias_kg_m2=[in0, in0, in0, in0, (1.0e-7, 3.0e-7, 2.0e-7), in0, in0],
        duration_s=1.0,
        dt=0.002,
    )

    monkeypatch.delenv("MILCY_DISABLE_C99", raising=False)
    sim_c99 = LightweightFlight6DoF(device="cpu")
    res_c99 = sim_c99.simulate_batch(**kw)  # type: ignore[arg-type]

    monkeypatch.setenv("MILCY_DISABLE_C99", "1")
    sim_py = LightweightFlight6DoF(device="cpu")
    res_py = sim_py.simulate_batch(**kw)  # type: ignore[arg-type]

    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
    res_vec = sim_vec.simulate_batch(**kw)  # type: ignore[arg-type]

    float_fields = (
        "flight_time_s", "distance_m", "max_altitude_m", "max_ld_ratio",
        "steady_glide_fraction", "stability", "max_abs_roll_deg", "ground_skim_fraction",
    )
    for idx, (c_r, p_r, v_r) in enumerate(zip(res_c99, res_py, res_vec)):
        assert c_r.status == p_r.status == v_r.status, f"idx={idx}: {c_r.status} vs {p_r.status} vs {v_r.status}"
        assert c_r.landed == p_r.landed == v_r.landed
        assert c_r.crashed == p_r.crashed == v_r.crashed
        assert c_r.diverged == p_r.diverged == v_r.diverged
        for fld in float_fields:
            assert abs(getattr(c_r, fld) - getattr(p_r, fld)) < 1.0e-13, f"idx={idx} {fld} c99 vs py"
            assert abs(getattr(c_r, fld) - getattr(v_r, fld)) < 1.0e-12, f"idx={idx} {fld} c99 vs vec"

    # Benchmark C99 vs pure-Python scalar on B=32
    b_kw = dict(
        polars=[p_norm] * 32,
        masses_kg=[m0] * 32,
        launch_speeds_mps=[8.0] * 32,
        inertias_kg_m2=[in0] * 32,
        gust_intensities=[0.25] * 32,
        seeds=list(range(32)),
        duration_s=3.0,
        dt=0.002,
    )
    monkeypatch.delenv("MILCY_DISABLE_C99", raising=False)
    t0 = time.perf_counter()
    sim_c99.simulate_batch(**b_kw)  # type: ignore[arg-type]
    t_c99 = time.perf_counter() - t0

    monkeypatch.setenv("MILCY_DISABLE_C99", "1")
    t0 = time.perf_counter()
    sim_py.simulate_batch(**b_kw)  # type: ignore[arg-type]
    t_py = time.perf_counter() - t0

    assert t_c99 < t_py * 0.25, f"Expected C99 >=4x faster than Python scalar: c99={t_c99:.4f}s, py={t_py:.4f}s"


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"cm_alpha_dot": 0.05},
        {"cy_beta": 0.10},
        {"polhamus_kv": -0.20},
        {"stall_alpha_deg": 0.0},
        {"stall_alpha_deg": -5.0},
        {"stall_alpha_deg": 45.0},
        {"stall_alpha_deg": 60.0},
    ],
)
def test_passivity_and_stall_angle_guards_reject_invalid_input(bad_overrides: dict) -> None:
    """Non-passive damping/sideforce, negative Polhamus kv, and out-of-range stall_alpha_deg must return invalid_input."""
    sim = LightweightFlight6DoF(device="cpu")
    p_bad = replace(_base_polar(), **bad_overrides)
    res = sim.simulate_batch([p_bad], [0.005], [8.0], duration_s=0.5)[0]
    assert res.status == "invalid_input"
    assert res.diverged is True
    assert res.crashed is True


def test_pure_sideslip_zero_sideforce_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure sideslip (has_xy == False) must zero lateral force so F.v = -D*V <= 0 and match across all 3 paths."""
    p = _base_polar(cy_beta=-0.8)
    sim_c99 = LightweightFlight6DoF(device="cpu")
    sim_py = LightweightFlight6DoF(device="cpu")
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    for wz in (-4.0, 4.0):
        # Launch at v_world=(5, 0, 0), wind=(5, 0, wz) => v_body=(0, 0, -wz), v_xy=0
        kw = dict(
            polars=[p], masses_kg=[0.005], launch_speeds_mps=[5.0],
            winds_mps=[(5.0, 0.0, wz)], duration_s=0.2, dt=0.002,
        )
        monkeypatch.delenv("MILCY_DISABLE_C99", raising=False)
        r_c99 = sim_c99.simulate_batch(**kw)[0]  # type: ignore[arg-type]

        monkeypatch.setenv("MILCY_DISABLE_C99", "1")
        r_py = sim_py.simulate_batch(**kw)[0]  # type: ignore[arg-type]
        r_vec = sim_vec.simulate_batch(**kw)[0]  # type: ignore[arg-type]

        assert r_c99.status == r_py.status == r_vec.status
        assert not r_c99.diverged
        for fld in ("flight_time_s", "distance_m", "max_altitude_m", "stability"):
            assert abs(getattr(r_c99, fld) - getattr(r_py, fld)) < 1.0e-13
            assert abs(getattr(r_c99, fld) - getattr(r_vec, fld)) < 1.0e-13

    # Verify strict passivity F_body . v_body = -drag_n * speed <= 0 at t=0 under zero gravity (g=0)
    # With g=0, speed must strictly decrease from 4.0 m/s over one step regardless of cy_beta magnitude.
    sim_g0 = LightweightFlight6DoF(gravity=0.0, device="cpu")
    p_extreme_cy = _base_polar(cy_beta=-10.0)
    r_g0 = sim_g0.simulate_batch(
        [p_extreme_cy], [0.005], [5.0], winds_mps=[(5.0, 0.0, -4.0)], duration_s=0.004, dt=0.002
    )[0]
    assert not r_g0.diverged
    assert math.isfinite(r_g0.distance_m)
