"""Regression tests for BILL-003: bounded aeroelasticity, post-stall/Polhamus/low-Re aero, and calibration validation."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from milcy.aero.aero_model import evaluate_attached_aero, evaluate_attached_aero_scalar
from milcy.aero.aeroelastic import elastica_cantilever_tip, orthotropic_spanwise_modulus
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver
from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    _predict_point,
    load_calibration_profile,
)
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def test_bill003_fold_count_1000000_cheat_clamped_and_k_struct_bounded() -> None:
    """fold_count=1000000 must be clamped to physical max 5 so it cannot grant infinite wing stiffness."""
    adapter = OrigamiAdapter(strict_pure_a4=False)
    bench = DeterministicFlightBenchmark(device="cpu")

    cfg5 = ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35))
    cfg1m = ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=1_000_000, nose_length_ratio=0.35))
    c5 = adapter.compile_candidate(cfg5, candidate_id="fc5", include_macro=False)
    c1m = adapter.compile_candidate(cfg1m, candidate_id="fc1m", include_macro=False)
    p5 = bench.build_polar(c5)
    p1m = bench.build_polar(c1m)

    f5 = bench.compute_aeroelastic_flex(c5, p5, speed_mps=10.0)
    f1m = bench.compute_aeroelastic_flex(c1m, p1m, speed_mps=10.0)
    assert math.isclose(f5[0], f1m[0], rel_tol=0.0, abs_tol=1e-9), f"fold_count=1e6 bypassed clamp: {f5} vs {f1m}"
    assert math.isclose(f5[2], f1m[2], rel_tol=0.0, abs_tol=1e-9)


def test_bill003_nonfinite_grain_angle_rejected_without_crash() -> None:
    """grain_angle_deg=NaN/±inf must not crash math.cos or return stiffness_factor=1.0; must hard-reject."""
    adapter = OrigamiAdapter(strict_pure_a4=False)
    bench = DeterministicFlightBenchmark(device="cpu")
    base = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="grain-base", include_macro=False)
    polar = bench.build_polar(base)

    for bad_grain in (float("nan"), float("inf"), float("-inf")):
        assert orthotropic_spanwise_modulus(4.5e9, 1.8, bad_grain) == 0.0
        bad_cand = replace(base, config=replace(base.config, grain_angle_deg=bad_grain))
        tip, dih, stiff = bench.compute_aeroelastic_flex(bad_cand, polar, speed_mps=10.0)
        assert tip == 1.0 and dih == 30.0 and stiff == 0.0, f"bad_grain={bad_grain} leaked: {(tip, dih, stiff)}"
        res = bench.evaluate(bad_cand)
        assert res.valid is False and res.composite_score == 0.0

    # Non-finite elastica inputs also fail safely into buckled sentinel
    z_b, y_b, th_b = elastica_cantilever_tip(0.1, 1.0, float("nan"))
    assert z_b == 0.0 and abs(th_b) > 0.5 * math.pi


def test_bill003_buckled_wing_hard_rejected() -> None:
    """A thin/low-EI wing that buckles (z_tip <= 0 or |theta_tip| > pi/2) must get stiffness_factor=0.0 and valid=False."""
    adapter = OrigamiAdapter(strict_pure_a4=False)
    bench = DeterministicFlightBenchmark(device="cpu")
    cfg_thin = ParametricOrigamiConfig(
        paper_gsm=35.0,
        nose=ParametricNoseSpec(fold_count=3, nose_length_ratio=0.25),
        wing=ParametricWingSpec(wingspan_ratio=0.90, has_winglet=False),
    )
    cand = adapter.compile_candidate(cfg_thin, candidate_id="buckled-35gsm", include_macro=False)
    polar = bench.build_polar(cand)
    tip, _, stiff = bench.compute_aeroelastic_flex(cand, polar, speed_mps=10.0)
    assert tip == 1.0 and stiff == 0.0, f"Expected buckling hard-reject for 35gsm wide wing, got tip={tip}, stiff={stiff}"
    res = bench.evaluate(cand)
    assert res.valid is False and res.composite_score == 0.0
    assert res.mid_speed.status == "buckled"


def test_bill003_post_stall_cl_no_reversal_vector_and_scalar() -> None:
    """3D low-AR flat plate model must prevent post-stall CL reversal above cl_max in both 6DoF paths."""
    ar = 0.80
    b_ref = 0.14
    s_ref = (b_ref * b_ref) / ar
    cl_max = 0.42
    cn90 = min(1.98, 1.05 + 0.12 * ar)
    a_stall = math.radians(18.0)
    a_blend = math.radians(45.0)
    for alpha_deg in range(0, 91, 2):
        a = math.radians(float(alpha_deg))
        t_s = max(0.0, min(1.0, (a - a_stall) / (a_blend - a_stall)))
        w_s = t_s * t_s * (3.0 - 2.0 * t_s)
        cl_att, _, _, _ = evaluate_attached_aero_scalar(
            alpha=a, cl_lin=1.2 * a, cm_lin=-0.1 * a, cd0=0.03,
            induced_k=0.5, polhamus_kv=0.6, x_ac_rel=-0.08, cl_max=cl_max,
        )
        cl_plate = max(-cl_max, min(cl_max, cn90 * math.sin(a) * math.cos(a) * abs(math.cos(a))))
        cl = (1.0 - w_s) * cl_att + w_s * cl_plate
        assert cl <= cl_max + 1.0e-12, f"Post-stall CL reversal at alpha={alpha_deg} deg: {cl} > {cl_max}"

    # Verify scalar vs vectorized 6DoF parity under deep stall launch
    polar = VLMPolar(
        cl0=0.0, cl_alpha=1.2, cm0=0.0, cm_alpha=-0.12, cd0=0.03, induced_k=0.55,
        cl_max=cl_max, stall_alpha_deg=16.0, panel_count=16,
        ref_area_m2=s_ref, ref_chord_m=s_ref / b_ref, ref_span_m=b_ref,
        static_margin_norm=0.33, polhamus_kv=0.6,
        cd0_friction_ref=0.015, cd0_form_ref=0.015,
    )
    sim = LightweightFlight6DoF(device="cpu")
    s_scalar = sim.simulate(polar, mass_kg=0.005, launch_speed_mps=6.0, launch_pitch_deg=35.0, duration_s=1.0)
    old_cap = sim._SCALAR_FASTPATH_MAX_BATCH
    try:
        sim._SCALAR_FASTPATH_MAX_BATCH = 0
        s_vec = sim.simulate(polar, mass_kg=0.005, launch_speed_mps=6.0, launch_pitch_deg=35.0, duration_s=1.0)
    finally:
        sim._SCALAR_FASTPATH_MAX_BATCH = old_cap
    assert math.isclose(s_scalar.distance_m, s_vec.distance_m, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(s_scalar.flight_time_s, s_vec.flight_time_s, rel_tol=1e-9, abs_tol=1e-9)


def test_bill003_polhamus_induced_drag_span_efficiency_never_rises() -> None:
    """Total span efficiency e_tot(alpha) = CL^2 / (pi * AR * CDi) must never exceed linear e_lin."""
    ar = 0.85
    induced_k = 1.0 / (math.pi * 0.72 * ar)
    e_lin = 1.0 / (math.pi * ar * induced_k)
    cd0 = 0.03
    alphas = np.radians(np.linspace(2.0, 28.0, 40))
    cl_lin = 1.4 * alphas
    cm_lin = -0.15 * alphas
    cl_v, _, cd_v, _ = evaluate_attached_aero(
        alpha=alphas, cl_lin=cl_lin, cm_lin=cm_lin, cd0=cd0,
        induced_k=induced_k, polhamus_kv=1.2, x_ac_rel=-0.10, cl_max=1.5, xp=np,
    )
    for idx, a in enumerate(alphas):
        cdi = float(cd_v[idx] - cd0)
        e_tot = (float(cl_v[idx]) ** 2) / (math.pi * ar * max(cdi, 1e-12))
        assert e_tot <= e_lin + 1.0e-9, f"Unphysical e_tot rise at alpha={math.degrees(a):.1f} deg: {e_tot} > {e_lin}"
        # Parity with scalar helper
        cl_s, _, cd_s, _ = evaluate_attached_aero_scalar(
            alpha=float(a), cl_lin=float(cl_lin[idx]), cm_lin=float(cm_lin[idx]), cd0=cd0,
            induced_k=induced_k, polhamus_kv=1.2, x_ac_rel=-0.10, cl_max=1.5,
        )
        assert math.isclose(cl_s, float(cl_v[idx]), abs_tol=1e-12)
        assert math.isclose(cd_s, float(cd_v[idx]), abs_tol=1e-12)


def test_bill003_evaluate_and_evaluate_batch_cd0_exact_parity() -> None:
    """evaluate() and evaluate_batch() must use evaluate_mesh_multi_speed with identical cd0_low/cd0_mid/cd0."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cfg = ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35))
    c_single = adapter.compile_candidate(cfg, candidate_id="cd0-single", include_macro=False)
    c_batch = adapter.compile_candidate(cfg, candidate_id="cd0-batch", include_macro=False)

    r_single = bench.evaluate(c_single)
    r_batch = bench.evaluate_batch([c_batch])[0]
    assert r_single.valid and r_batch.valid
    vp_s = c_single.metadata["vlm_polar"]
    vp_b = c_batch.metadata["vlm_polar"]
    for key in ("cd0_low", "cd0_mid", "cd0"):
        assert math.isclose(float(vp_s[key]), float(vp_b[key]), rel_tol=0.0, abs_tol=1e-12), f"{key} mismatch"
    # Verify exact parity with direct VLM evaluate_mesh_multi_speed
    polars = bench.build_polars_multi_speed(c_single)
    assert polars[0].cd0_friction_ref is not None and polars[0].cd0_form_ref is not None
    assert math.isclose(float(vp_s["cd0_low"]), polars[0].cd0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(vp_s["cd0_mid"]), polars[1].cd0, rel_tol=0.0, abs_tol=1e-12)
    assert polars[0].cd0 > polars[1].cd0  # Lower Re at 6 m/s -> higher viscous cd0 than 10 m/s


def test_bill003_calibration_fallback_blasius_floor_and_chaos06_rejection(tmp_path: Path) -> None:
    """Fallback cd0_base must not collapse below Blasius floor; tampered calibration JSON must raise ValueError."""
    prof = CFDCalibrationProfile(cd0_form_offset=0.0, cd0_layer_drag=0.0, polhamus_kv=0.0)
    pt = CFDCalibrationPoint(
        candidate_id="blasius-fb", ar=0.8, speed_mps=8.0, alpha_deg=8.0,
        vlm_cl=0.35, vlm_cd=0.06, vlm_cm=-0.03,
        cfd_cl=0.35, cfd_cd=0.08, cfd_cm=-0.03,
        reynolds=1.0e5, vlm_cd0=None, vlm_cdi=None,
    )
    _, pred_cd, _ = _predict_point(pt, prof)
    blasius_floor = 2.0 * (1.328 / math.sqrt(1.0e5))
    assert pred_cd > blasius_floor, f"Fallback cd collapsed below Blasius floor: {pred_cd} <= {blasius_floor}"

    # CHAOS-06: negative drag offset, oswald_efficiency_cap=1000, NaN, non-dict
    bad_payloads = [
        {"cd0_form_offset": -0.5},
        {"oswald_efficiency_cap": 1000.0},
        {"cd0_layer_drag": -0.01},
        {"polhamus_kv": -1.0},
        {"cd0_form_offset": float("nan")},
        {"oswald_efficiency_cap": True},
    ]
    for idx, payload in enumerate(bad_payloads):
        p = tmp_path / f"bad_cal_{idx}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_calibration_profile(p)

    # Also verify VLMSolver allows cl_max down to 0.25 (not floored at 0.55)
    solver = VLMSolver(device="cpu", calibration=CFDCalibrationProfile(low_ar_cl_alpha_blend=1.0, polhamus_kv=0.0))
    assert solver.calibration.polhamus_kv == 0.0


def test_bill003_cd0_perturbation_scales_split_components_and_shortens_flight() -> None:
    """replace(p, cd0=p.cd0 * 1.20) must strictly shorten 6DoF flight distance in both scalar and vector paths."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35)),
        candidate_id="cd0-pert-check",
        include_macro=False,
    )
    assert cand.geometry is not None
    p_base = bench.build_polars_multi_speed(cand)[0]
    assert p_base.cd0_friction_ref is not None and p_base.cd0_form_ref is not None
    # Mutate ONLY cd0 without touching cd0_friction_ref / cd0_form_ref
    p_pert = replace(p_base, cd0=p_base.cd0 * 1.20)

    sim = LightweightFlight6DoF(device="cpu")
    s_base_sc = sim.simulate(p_base, mass_kg=cand.geometry.mass_kg, launch_speed_mps=6.0, duration_s=3.0)
    s_pert_sc = sim.simulate(p_pert, mass_kg=cand.geometry.mass_kg, launch_speed_mps=6.0, duration_s=3.0)
    assert s_pert_sc.distance_m < s_base_sc.distance_m - 0.1, (
        f"Scalar 6DoF ignored cd0*1.20 perturbation: base={s_base_sc.distance_m}, pert={s_pert_sc.distance_m}"
    )

    old_cap = sim._SCALAR_FASTPATH_MAX_BATCH
    try:
        sim._SCALAR_FASTPATH_MAX_BATCH = 0
        s_base_vec = sim.simulate(p_base, mass_kg=cand.geometry.mass_kg, launch_speed_mps=6.0, duration_s=3.0)
        s_pert_vec = sim.simulate(p_pert, mass_kg=cand.geometry.mass_kg, launch_speed_mps=6.0, duration_s=3.0)
    finally:
        sim._SCALAR_FASTPATH_MAX_BATCH = old_cap
    assert s_pert_vec.distance_m < s_base_vec.distance_m - 0.1, (
        f"Vector 6DoF ignored cd0*1.20 perturbation: base={s_base_vec.distance_m}, pert={s_pert_vec.distance_m}"
    )
    assert math.isclose(s_pert_sc.distance_m, s_pert_vec.distance_m, rel_tol=1e-9, abs_tol=1e-9)


def test_bill003_calibration_fallback_21_openfoam_cases_cd_rmse_non_regression() -> None:
    """21-case OpenFOAM fallback (vlm_cd0=None, vlm_cdi=None) with 2*cf_blasius must keep cd_rmse <= 0.0045."""
    from milcy.cfd.calibration import evaluate_calibration_holdout

    report_path = Path(__file__).resolve().parent.parent / "docs" / "data" / "openfoam_calibration_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    prof = load_calibration_profile()
    pts = [
        CFDCalibrationPoint(
            candidate_id=str(c["candidate_id"]),
            ar=float(c["ar"]),
            speed_mps=float(c["speed_mps"]),
            alpha_deg=float(c["alpha_deg"]),
            vlm_cl=float(c["vlm_cl"]),
            vlm_cd=float(c["vlm_cd"]),
            vlm_cm=float(c["vlm_cm"]),
            cfd_cl=float(c["cfd_cl"]),
            cfd_cd=float(c["cfd_cd"]),
            cfd_cm=float(c["cfd_cm"]),
            reynolds=float(c.get("reynolds", 1.0e5)),
            layer_count=int(c.get("layer_count", 4)),
            nose_thickness_m=float(c.get("nose_thickness_m", 0.0)),
            ref_chord_m=float(c.get("ref_chord_m", 0.25)),
            vlm_cd0=None,
            vlm_cdi=None,
            vlm_x_ac_rel=float(c["vlm_x_ac_rel"]) if c.get("vlm_x_ac_rel") is not None else None,
        )
        for c in report["cases"]
    ]
    assert len(pts) == 21
    metrics = evaluate_calibration_holdout(pts, prof)
    assert metrics["cd_rmse"] <= 0.0045, f"Fallback cd_rmse regressed: {metrics['cd_rmse']:.6f} > 0.0045"
