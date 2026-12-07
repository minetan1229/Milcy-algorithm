"""Regression tests for ISS-301: CPU scalar 6DoF fastpath strict-dominance equivalence."""

from __future__ import annotations

import math

from milcy.aero.aero_model import evaluate_attached_aero, evaluate_attached_aero_scalar
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss301_attached_aero_scalar_matches_vector_and_preserves_nan() -> None:
    """evaluate_attached_aero_scalar must match evaluate_attached_aero and propagate NaN."""
    for alpha in (-0.4, 0.0, 0.12, 0.6):
        v_out = evaluate_attached_aero(alpha, 0.05 + 3.2 * alpha, 0.02 - 0.35 * alpha, 0.03, 0.35, 1.5, -0.11, 0.08, 1.2)
        s_out = evaluate_attached_aero_scalar(alpha, 0.05 + 3.2 * alpha, 0.02 - 0.35 * alpha, 0.03, 0.35, 1.5, -0.11, 0.08, 1.2)
        for v_i, s_i in zip(v_out, s_out):
            assert abs(float(v_i) - s_i) < 1.0e-14

    nan_out = evaluate_attached_aero_scalar(float("nan"), 0.5, 0.0, 0.03, 0.35, 1.5, -0.11, 0.08, 1.2)
    assert all(math.isnan(x) for x in nan_out)
    nan_cl = evaluate_attached_aero_scalar(0.1, float("nan"), 0.0, 0.03, 0.35, 1.5, -0.11, 0.08, 1.2)
    assert math.isnan(nan_cl[0]) and math.isnan(nan_cl[2])


def test_iss301_scalar_fastpath_strict_equivalence_across_all_regimes() -> None:
    """Scalar CPU fastpath must match vectorized reference (< 1e-12) across normal, stall, skim, gust, stiff, and NaN."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss301-eq")
    assert cand.geometry is not None
    p_norm = bench.build_polar(cand, speed_mps=8.0)

    p_stiff = VLMPolar(
        cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5,
        cm_q=-1.2, cl_p=-0.6, cn_r=-0.3, cm_alpha_dot=-0.4,
    )
    p_nan = VLMPolar(
        cl0=float("nan"), cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5,
    )

    m0 = cand.geometry.mass_kg
    in0 = cand.geometry.inertia_kg_m2
    assert in0 is not None
    kwargs = dict(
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
        duration_s=0.4,
        dt=0.002,
    )

    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_sc._SCALAR_FASTPATH_MAX_BATCH = 64
    res_sc = sim_sc.simulate_batch(**kwargs)  # type: ignore[arg-type]

    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
    res_vec = sim_vec.simulate_batch(**kwargs)  # type: ignore[arg-type]

    float_fields = (
        "flight_time_s", "distance_m", "max_altitude_m", "max_ld_ratio",
        "steady_glide_fraction", "stability", "max_abs_roll_deg", "ground_skim_fraction",
    )
    for idx, (sc, vc) in enumerate(zip(res_sc, res_vec)):
        assert sc.status == vc.status, f"idx={idx}: {sc.status} != {vc.status}"
        assert sc.landed == vc.landed and sc.crashed == vc.crashed and sc.diverged == vc.diverged
        for fld in float_fields:
            diff = abs(getattr(sc, fld) - getattr(vc, fld))
            assert math.isclose(getattr(sc, fld), getattr(vc, fld), rel_tol=1.0e-12, abs_tol=1.0e-12), f"idx={idx} field={fld}: diff={diff:.3e}"

    # Verify NaN and over-speed cases were properly caught as diverged, and stiff case converged
    assert res_sc[4].diverged is False and res_sc[4].distance_m > 1.0
    assert res_sc[5].diverged is True
    assert res_sc[6].diverged is True

    # ISS-302 batch invariance preserved on scalar fastpath
    solo_0 = sim_sc.simulate(p_norm, mass_kg=m0, launch_speed_mps=8.0, inertia_kg_m2=in0, duration_s=0.4, dt=0.002)
    assert abs(solo_0.distance_m - res_sc[0].distance_m) == 0.0
    assert abs(solo_0.max_ld_ratio - res_sc[0].max_ld_ratio) == 0.0


def test_iss301_cl_max_nan_and_pure_sideslip_fallback_parity() -> None:
    """PR #53 review fixes: cl_max=NaN must diverge identically and vxy<=1e-6 must match (< 1e-12)."""
    nan_clmax = evaluate_attached_aero_scalar(0.1, 0.35, -0.02, 0.03, 0.35, 1.5, -0.11, 0.08, float("nan"))
    assert all(math.isnan(x) for x in nan_clmax)

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss301-rev")
    assert cand.geometry is not None
    p_norm = bench.build_polar(cand, speed_mps=8.0)
    p_nan_clmax = VLMPolar(
        cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=float("nan"), stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5,
    )
    m0, in0 = cand.geometry.mass_kg, cand.geometry.inertia_kg_m2
    assert in0 is not None

    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_sc._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    # Case A: cl_max=NaN must diverge identically in both paths
    sc_nan = sim_sc.simulate(p_nan_clmax, mass_kg=m0, launch_speed_mps=8.0, inertia_kg_m2=in0, duration_s=0.2, dt=0.002)
    vc_nan = sim_vec.simulate(p_nan_clmax, mass_kg=m0, launch_speed_mps=8.0, inertia_kg_m2=in0, duration_s=0.2, dt=0.002)
    assert sc_nan.diverged is True and vc_nan.diverged is True
    assert sc_nan.status == vc_nan.status == "diverged"
    assert sc_nan.distance_m == vc_nan.distance_m == 0.0

    # Case B: Pure sideslip (vxy <= 1e-6 at launch: v_body=(0,0,4))
    kw_ss = dict(
        polars=[p_norm], masses_kg=[m0], launch_speeds_mps=[5.0],
        winds_mps=[(5.0, 0.0, -4.0)], inertias_kg_m2=[in0], duration_s=0.5, dt=0.002,
    )
    sc_ss = sim_sc.simulate_batch(**kw_ss)[0]  # type: ignore[arg-type]
    vc_ss = sim_vec.simulate_batch(**kw_ss)[0]  # type: ignore[arg-type]
    assert sc_ss.status == vc_ss.status
    for fld in ("flight_time_s", "distance_m", "max_altitude_m", "max_ld_ratio", "steady_glide_fraction", "stability", "max_abs_roll_deg", "ground_skim_fraction"):
        assert abs(getattr(sc_ss, fld) - getattr(vc_ss, fld)) < 1.0e-12


def test_iss701_scalar_hotloop_nan_propagation_inf_sum_and_polhamus_parity() -> None:
    """ISS-701: verify NaN propagation across all aero params, isfinite(sum) Inf/-Inf guard, and Polhamus parity."""
    # IEEE-754 sum guard boundary: +Inf + (-Inf) = NaN -> not isfinite; Inf + finite = Inf -> not isfinite
    assert not math.isfinite(float("inf") + float("-inf") + 1.0)
    assert not math.isfinite(float("inf") + 0.0)
    assert not math.isfinite(float("nan") + 1.0)

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss701-nan")
    assert cand.geometry is not None
    m0, in0 = cand.geometry.mass_kg, cand.geometry.inertia_kg_m2
    assert in0 is not None
    p_base = bench.build_polar(cand, speed_mps=8.0)

    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_sc._SCALAR_FASTPATH_MAX_BATCH = 64
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    # 1. NaN propagation across all aerodynamic inputs (cl_max, cl_alpha, cd0, cm_alpha, stall_alpha_deg, polhamus_kv)
    nan_overrides = [
        {"cl_max": float("nan")},
        {"cl_alpha": float("nan")},
        {"cd0": float("nan")},
        {"cm_alpha": float("nan")},
        {"stall_alpha_deg": float("nan")},
        {"polhamus_kv": float("nan")},
    ]
    for ov in nan_overrides:
        base_kw = dict(
            cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
            cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
            ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5, polhamus_kv=1.2,
        )
        base_kw.update(ov)
        p_nan = VLMPolar(**base_kw)  # type: ignore[arg-type]
        sc = sim_sc.simulate(p_nan, mass_kg=m0, launch_speed_mps=8.0, inertia_kg_m2=in0, duration_s=0.1, dt=0.002)
        vc = sim_vec.simulate(p_nan, mass_kg=m0, launch_speed_mps=8.0, inertia_kg_m2=in0, duration_s=0.1, dt=0.002)
        assert sc.diverged is True and vc.diverged is True, f"Failed NaN diverge for {ov}"
        assert sc.status == vc.status == "diverged"

    # 2. +Inf wind (produces Inf / NaN state) must diverge identically via isfinite(sum)
    sc_inf = sim_sc.simulate(p_base, mass_kg=m0, launch_speed_mps=8.0, wind_mps=(float("inf"), float("-inf"), 0.0), inertia_kg_m2=in0, duration_s=0.1, dt=0.002)
    vc_inf = sim_vec.simulate(p_base, mass_kg=m0, launch_speed_mps=8.0, wind_mps=(float("inf"), float("-inf"), 0.0), inertia_kg_m2=in0, duration_s=0.1, dt=0.002)
    assert sc_inf.diverged is True and vc_inf.diverged is True

    # 3. Polhamus kv=0 vs kv=1.8 (attached & stalled) must match vectorized reference (< 1e-12)
    p_kv0 = VLMPolar(
        cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5, polhamus_kv=0.0,
    )
    p_kv_hi = VLMPolar(
        cl0=0.05, cl_alpha=3.0, cm0=0.02, cm_alpha=-0.30, cd0=0.03, induced_k=0.35,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=32, ref_area_m2=0.03,
        ref_chord_m=0.20, ref_span_m=0.20, static_margin_norm=0.5, polhamus_kv=1.8,
    )
    kw_kv = dict(
        polars=[p_kv0, p_kv_hi, p_kv_hi],
        masses_kg=[m0, m0, m0],
        launch_speeds_mps=[8.0, 8.0, 10.0],
        launch_pitches_deg=[0.0, 5.0, 42.0],
        inertias_kg_m2=[in0, in0, in0],
        duration_s=0.5,
        dt=0.002,
    )
    res_sc = sim_sc.simulate_batch(**kw_kv)  # type: ignore[arg-type]
    res_vc = sim_vec.simulate_batch(**kw_kv)  # type: ignore[arg-type]
    for sc_r, vc_r in zip(res_sc, res_vc):
        assert sc_r.status == vc_r.status
        for fld in ("flight_time_s", "distance_m", "max_altitude_m", "max_ld_ratio", "steady_glide_fraction", "stability", "max_abs_roll_deg", "ground_skim_fraction"):
            assert abs(getattr(sc_r, fld) - getattr(vc_r, fld)) < 1.0e-12
