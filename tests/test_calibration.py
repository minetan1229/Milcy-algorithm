"""Unit tests for Sim-to-Real physical calibration module and benchmark integration."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMPolar
from milcy.eval.calibration import (
    CalibrationProfile,
    RealFlightTrial,
    SimToRealCalibrator,
    load_real_flight_log,
)
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def test_calibration_profile_bounds_and_yaml_roundtrip(tmp_path: Path) -> None:
    extreme = CalibrationProfile(
        cd0_bias=-0.50,
        cl_alpha_scale=5.0,
        cm0_bias=1.0,
        stiffness_scale=0.01,
        source_trials=10,
    )
    clamped = extreme.clamped()
    assert clamped.cd0_bias == -0.010
    assert clamped.cl_alpha_scale == 1.15
    assert clamped.cm0_bias == 0.04
    assert clamped.stiffness_scale == 0.35

    base_polar = VLMPolar(
        cl0=0.02, cl_alpha=6.0, cm0=0.0, cm_alpha=-0.25, cd0=0.015, induced_k=0.35,
        cl_max=0.95, stall_alpha_deg=15.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.14, ref_span_m=0.18, static_margin_norm=0.75,
    )
    cal_polar = clamped.apply_to_polar(base_polar)
    # Hard physical limits: laminar skin-friction floor >= 0.012, thin-airfoil ceiling <= 2*pi
    assert cal_polar.cd0 >= 0.012
    assert cal_polar.cl_alpha <= 2.0 * math.pi + 1e-12

    out_yaml = tmp_path / "sim2real.yaml"
    clamped.to_yaml(out_yaml)
    reloaded = CalibrationProfile.from_yaml(out_yaml)
    assert reloaded == clamped


def test_benchmark_applies_calibration_profile_to_polar_and_flex() -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="cal_hook")
    bench_base = DeterministicFlightBenchmark(duration_s=3.0, device="cpu", perturbation_weight=0.0)
    prof = CalibrationProfile(
        cd0_bias=0.020,
        cl_alpha_scale=0.90,
        cm0_bias=0.015,
        stiffness_scale=0.50,
    )
    bench_cal = DeterministicFlightBenchmark(
        duration_s=3.0, device="cpu", perturbation_weight=0.0, calibration=prof
    )

    p_base = bench_base.build_polar(cand, speed_mps=8.0)
    p_cal = bench_cal.build_polar(cand, speed_mps=8.0)
    assert abs((p_cal.cd0 - p_base.cd0) - 0.020) < 1e-9
    assert abs(p_cal.cl_alpha - p_base.cl_alpha * 0.90) < 1e-9
    assert abs((p_cal.cm0 - p_base.cm0) - 0.015) < 1e-9

    tip_base, _, _ = bench_base.compute_aeroelastic_flex(cand, p_base, speed_mps=10.0)
    tip_cal, _, _ = bench_cal.compute_aeroelastic_flex(
        cand, p_base, speed_mps=10.0, stiffness_scale=prof.stiffness_scale
    )
    # Lower stiffness_scale must produce strictly larger wingtip deflection
    assert tip_cal > tip_base > 0.0


def test_sim_to_real_calibrator_recovers_synthetic_bias_and_passes_loco() -> None:
    adapter = OrigamiAdapter()
    c1 = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=0.4),
            wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0, dihedral_deg=4.0),
        ),
        candidate_id="cal_c1",
    )
    c2 = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=0.8),
            wing=ParametricWingSpec(elevon_left_deg=3.0, elevon_right_deg=3.0, dihedral_deg=5.0),
        ),
        candidate_id="cal_c2",
    )

    # Generate synthetic "real-world" observations from a known true residual profile
    true_prof = CalibrationProfile(cd0_bias=0.032, cl_alpha_scale=0.92, cm0_bias=0.012, stiffness_scale=0.85)
    calibrator = SimToRealCalibrator(duration_s=2.0, dt=0.002, device="cpu", prior_reg=0.02)
    trials = []
    for cand in (c1, c2):
        for spd in (6.5, 9.0):
            base_p = calibrator.benchmark.build_polar(cand, speed_mps=spd)
            pred_t, pred_d, pred_stall = calibrator._simulate_trials(
                [RealFlightTrial(cand, spd, 1.5, 1.0, 5.0)], [base_p], true_prof
            )[0]
            trials.append(
                RealFlightTrial(
                    candidate=cand,
                    launch_speed_mps=spd,
                    launch_altitude_m=1.5,
                    flight_time_s=pred_t,
                    distance_m=pred_d,
                    stall_observed=pred_stall,
                )
            )

    res = calibrator.fit(trials, max_evals=32, min_loco_improvement=0.005)
    assert res.accepted is True
    assert res.train_mae_after < res.train_mae_before
    assert res.loco_mae_after < res.loco_mae_before
    assert res.profile.cd0_bias > 0.005


def test_load_real_flight_log_json(tmp_path: Path) -> None:
    cfg = ParametricOrigamiConfig()
    elite_json = tmp_path / "elite_rank1_test.json"
    elite_json.write_text(
        json.dumps({"candidate_id": "elite_log_1", "config": cfg.to_dict()}),
        encoding="utf-8",
    )
    log_json = tmp_path / "real_flights.json"
    log_json.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "trials": [
                    {
                        "elite_json": str(elite_json),
                        "launch_speed_mps": 8.0,
                        "launch_altitude_m": 1.5,
                        "flight_time_s": 2.1,
                        "distance_m": 9.8,
                        "stall_observed": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    trials = load_real_flight_log(log_json)
    assert len(trials) == 1
    assert trials[0].candidate.candidate_id == "elite_log_1"
    assert trials[0].candidate.geometry is not None
    assert abs(trials[0].distance_m - 9.8) < 1e-9
