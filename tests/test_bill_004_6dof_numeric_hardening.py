"""Regression tests for BILL-004: adaptive RK4 eigenvalues, numeric boundary hardening, zero RuntimeWarnings, and polar_flex SSOT."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import pytest

from milcy.aero.benchmark import (
    DeterministicFlightBenchmark,
    apply_aeroelastic_flex_to_polar,
    stall_and_zoom_factor,
)
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import EvaluationMetric, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def _base_polar(**overrides: object) -> VLMPolar:
    kw: dict[str, object] = dict(
        cl0=0.04,
        cl_alpha=1.8,
        cm0=0.01,
        cm_alpha=-0.20,
        cd0=0.03,
        induced_k=0.45,
        cl_max=1.1,
        stall_alpha_deg=16.0,
        panel_count=24,
        ref_area_m2=0.025,
        ref_chord_m=0.22,
        ref_span_m=0.18,
        static_margin_norm=0.45,
        dihedral_deg=4.0,
        cl_beta=-0.08,
        cn_beta=-0.04,
        cy_beta=-0.12,
        polhamus_kv=0.8,
    )
    kw.update(overrides)
    return VLMPolar(**kw)  # type: ignore[arg-type]


def test_bill004_dyn01_stiff_translational_and_offdiagonal_inertia_converges() -> None:
    """DYN-01: mass=0.0005, wind=(0,15,0), and off-diagonal inertia -4.95e-6 must converge cleanly at dt=0.002."""
    polar = _base_polar()
    inertia = (5.0e-6, 3.0e-5, 2.5e-5)
    offdiag = (-4.95e-6, 0.0, 0.0)

    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    res_sc = sim_sc.simulate(
        polar,
        mass_kg=0.0005,
        launch_speed_mps=8.0,
        wind_mps=(0.0, 15.0, 0.0),
        inertia_kg_m2=inertia,
        inertia_products_kg_m2=offdiag,
        duration_s=0.4,
        dt=0.002,
    )
    res_vec = sim_vec.simulate(
        polar,
        mass_kg=0.0005,
        launch_speed_mps=8.0,
        wind_mps=(0.0, 15.0, 0.0),
        inertia_kg_m2=inertia,
        inertia_products_kg_m2=offdiag,
        duration_s=0.4,
        dt=0.002,
    )
    assert res_sc.diverged is False and res_vec.diverged is False
    assert math.isfinite(res_sc.distance_m) and math.isfinite(res_vec.distance_m)
    assert math.isclose(res_sc.distance_m, res_vec.distance_m, rel_tol=1e-9, abs_tol=1e-9)


def test_bill004_chaos08_invalid_dt_duration_vlm_bounds_raise_value_error() -> None:
    """CHAOS-08: dt<=0, non-finite dt/duration, and VLM speed<=0 / n_span<=0 / ref_area<=0 must raise ValueError."""
    sim = LightweightFlight6DoF(device="cpu")
    polar = _base_polar()

    for bad_dt in (0.0, -0.001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sim.simulate(polar, mass_kg=0.005, launch_speed_mps=8.0, dt=bad_dt)

    for bad_dur in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sim.simulate(polar, mass_kg=0.005, launch_speed_mps=8.0, duration_s=bad_dur)

    vlm = VLMSolver(device="cpu")
    with pytest.raises(ValueError):
        vlm.evaluate_mesh([], cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.02, ref_chord_m=0.2, ref_span_m=0.2, speed_mps=0.0)
    with pytest.raises(ValueError):
        vlm.evaluate_mesh([], cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.02, ref_chord_m=0.2, ref_span_m=0.2, speed_mps=-5.0)
    with pytest.raises(ValueError):
        vlm.evaluate_mesh([], cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.02, ref_chord_m=0.2, ref_span_m=0.2, n_span=0)
    with pytest.raises(ValueError):
        vlm.evaluate_mesh([], cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.0, ref_chord_m=0.2, ref_span_m=0.2)


def test_bill004_chaos07_08_09_nan_negative_inertia_mass_gust_sm_clmax_isolated() -> None:
    """Non-finite mass/inertia/gust/sm_norm, negative inertia, and cl_max<0 must isolate safely with zero RuntimeWarnings."""
    polar = _base_polar()
    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Non-finite mass -> no LinAlgError, isolated as diverged
        for bad_m in (float("nan"), float("inf"), 0.0, -0.01):
            r_sc = sim_sc.simulate(polar, mass_kg=bad_m, launch_speed_mps=8.0, duration_s=0.1)
            r_vc = sim_vec.simulate(polar, mass_kg=bad_m, launch_speed_mps=8.0, duration_s=0.1)
            assert r_sc.diverged is True and r_vc.diverged is True

        # Negative / zero / NaN inertia -> isolated as diverged, no crash
        for bad_i in ((0.0, 0.0, 0.0), (-1e-5, 1e-5, 1e-5), (float("nan"), 1e-5, 1e-5)):
            r_sc = sim_sc.simulate(polar, mass_kg=0.005, launch_speed_mps=8.0, inertia_kg_m2=bad_i, duration_s=0.1)
            r_vc = sim_vec.simulate(polar, mass_kg=0.005, launch_speed_mps=8.0, inertia_kg_m2=bad_i, duration_s=0.1)
            assert r_sc.diverged is True and r_vc.diverged is True

        # Non-finite gust_intensity -> isolated as diverged
        for bad_g in (float("nan"), -0.5):
            r_sc = sim_sc.simulate(polar, mass_kg=0.005, launch_speed_mps=8.0, gust_intensity=bad_g, duration_s=0.1)
            r_vc = sim_vec.simulate(polar, mass_kg=0.005, launch_speed_mps=8.0, gust_intensity=bad_g, duration_s=0.1)
            assert r_sc.diverged is True and r_vc.diverged is True

        # sm_norm=NaN must NOT give stability=1.0
        p_nan_sm = _base_polar(static_margin_norm=float("nan"))
        r_sm_sc = sim_sc.simulate(p_nan_sm, mass_kg=0.005, launch_speed_mps=8.0, duration_s=0.1)
        r_sm_vc = sim_vec.simulate(p_nan_sm, mass_kg=0.005, launch_speed_mps=8.0, duration_s=0.1)
        assert r_sm_sc.stability <= 0.5 + 1e-9 and r_sm_vc.stability <= 0.5 + 1e-9

        # cl_max < 0 scalar/vector parity
        p_neg_cl = _base_polar(cl_max=-0.5)
        r_cl_sc = sim_sc.simulate(p_neg_cl, mass_kg=0.005, launch_speed_mps=8.0, duration_s=0.2)
        r_cl_vc = sim_vec.simulate(p_neg_cl, mass_kg=0.005, launch_speed_mps=8.0, duration_s=0.2)
        assert math.isclose(r_cl_sc.distance_m, r_cl_vc.distance_m, rel_tol=1e-9, abs_tol=1e-9)

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning) and "flight_6dof" in str(w.filename)]
    assert rt_warns == [], f"Unexpected RuntimeWarnings in flight_6dof: {[str(w.message) for w in rt_warns]}"


def test_bill004_chaos07_chaos09_dihedral_clamp_and_nan_max_altitude() -> None:
    """dihedral_deg=99999/NaN must be clamped/blocked before VLM; max_altitude_m=NaN must not pass."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, device="cpu")
    base = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="dih-base", include_macro=False)

    # 99999 deg clamped to 15.0 deg
    c_big_dih = replace(base, config=replace(base.config, wing=replace(base.config.wing, dihedral_deg=99999.0)))
    p_big = bench.build_polar(c_big_dih)
    assert p_big.dihedral_deg == 15.0

    # NaN dihedral blocked (valid=False)
    c_nan_dih = replace(base, config=replace(base.config, wing=replace(base.config.wing, dihedral_deg=float("nan"))))
    assert bench.build_polar(c_nan_dih).valid is False
    assert bench.evaluate(c_nan_dih).valid is False

    # CHAOS-09: max_altitude_m=NaN in EvaluationMetric and stall_and_zoom_factor
    metric_nan = EvaluationMetric(
        speed_mps=8.0, flight_time_s=2.0, max_ld_ratio=5.0, steady_glide_fraction=1.0,
        stability=1.0, distance_m=10.0, max_altitude_m=float("nan"),
        landed=True, crashed=False, diverged=False, status="landed",
    )
    assert metric_nan.deterministic_score == 0.0
    assert stall_and_zoom_factor(_base_polar(), float("nan"), 1.5, 1.5) == 0.05


def test_bill004_dyn06_dyn07_polar_flex_ssot_and_docstring() -> None:
    """DYN-06/07: apply_aeroelastic_flex_to_polar shared across benchmark & robustness; docstring accurate."""
    import milcy.aero.flight_6dof as f6

    assert "translationally energy-passive" in (f6.__doc__ or "")
    assert "translationally energy-passive" in (LightweightFlight6DoF.__doc__ or "")

    polar = _base_polar()
    flex = apply_aeroelastic_flex_to_polar(polar, tip_ratio=0.4, flex_dih_deg=6.0, ref_speed_mps=10.0)
    assert flex.induced_k > polar.induced_k
    assert flex.cd0 > polar.cd0
    assert flex.dihedral_deg == polar.dihedral_deg + 6.0

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="rob-flex", include_macro=False)
    rob = RobustnessEvaluator(duration_s=1.0, device="cpu").evaluate(cand)
    assert math.isfinite(rob.overall_robustness_score)
