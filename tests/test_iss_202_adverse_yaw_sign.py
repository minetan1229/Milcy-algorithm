"""Regression tests for ISS-202: adverse yaw perturbation sign in +X fwd/+Y up/+Z right frame."""

from __future__ import annotations

import math
from typing import Any, List, Tuple

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import FlightSummary
from milcy.aero.vlm import VLMPolar
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    AircraftCandidate,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter


def _build_ref_glider(
    elevon_left_deg: float = 7.0,
    elevon_right_deg: float = 7.0,
    candidate_id: str = "iss-202-ref",
) -> AircraftCandidate:
    adapter = OrigamiAdapter()
    return adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(
                fold_count=4,
                taper_ratio=0.45,
                nose_length_ratio=0.24,
                nose_ballast_g=0.0,
            ),
            wing=ParametricWingSpec(
                wingspan_ratio=0.58,
                dihedral_deg=6.5,
                elevon_left_deg=elevon_left_deg,
                elevon_right_deg=elevon_right_deg,
            ),
        ),
        candidate_id=candidate_id,
    )


def test_vlm_asymmetric_elevon_produces_same_sign_adverse_yaw() -> None:
    """In Milcy's +X fwd / +Y up / +Z right frame, real 3D VLM adverse yaw has same sign as roll."""
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand_left_up = _build_ref_glider(elevon_left_deg=2.7, elevon_right_deg=1.2, candidate_id="iss-202-l-up")
    cand_right_up = _build_ref_glider(elevon_left_deg=1.2, elevon_right_deg=2.7, candidate_id="iss-202-r-up")

    pol_left = bench.build_polar(cand_left_up, speed_mps=8.0, n_span=12, n_chord=6)
    pol_right = bench.build_polar(cand_right_up, speed_mps=8.0, n_span=12, n_chord=6)

    # Left elevon up -> left wing drops (cl_roll0 < 0), higher induced drag on right wing -> nose right (cn_yaw0 < 0)
    assert pol_left.cl_roll0 < -1.0e-4
    assert pol_left.cn_yaw0 < -1.0e-4
    assert pol_left.cl_roll0 * pol_left.cn_yaw0 > 0.0

    # Right elevon up -> symmetric opposite signs, still strictly same sign
    assert pol_right.cl_roll0 > 1.0e-4
    assert pol_right.cn_yaw0 > 1.0e-4
    assert pol_right.cl_roll0 * pol_right.cn_yaw0 > 0.0
    assert math.isclose(pol_left.cl_roll0, -pol_right.cl_roll0, rel_tol=1.0e-6, abs_tol=1.0e-9)
    assert math.isclose(pol_left.cn_yaw0, -pol_right.cn_yaw0, rel_tol=1.0e-6, abs_tol=1.0e-9)


def test_stage4_robustness_uses_same_sign_adverse_yaw_perturbations() -> None:
    """Stage 4 fold-asymmetry and combined perturbations must inject same-sign adverse yaw."""
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench, duration_s=2.0, device="cpu", n_span=12, n_chord=6)
    cand = _build_ref_glider(elevon_left_deg=7.0, elevon_right_deg=7.0, candidate_id="iss-202-stage4")

    captured: List[List[VLMPolar]] = []
    orig_simulate_batch = ev.sim.simulate_batch

    def _spy_simulate_batch(*args: Any, **kwargs: Any) -> Any:
        polars_arg = kwargs["polars"] if "polars" in kwargs else args[0]
        captured.append(list(polars_arg))
        return orig_simulate_batch(*args, **kwargs)

    ev.sim.simulate_batch = _spy_simulate_batch  # type: ignore[method-assign]
    rep = ev.evaluate(cand, seed=42)

    assert len(captured) == 1
    polars = captured[0]
    assert len(polars) == 16
    base = polars[0]

    for idx_pos, idx_neg in [(10, 11), (14, 15)]:
        d_cl_pos = polars[idx_pos].cl_roll0 - base.cl_roll0
        d_cn_pos = polars[idx_pos].cn_yaw0 - base.cn_yaw0
        d_cl_neg = polars[idx_neg].cl_roll0 - base.cl_roll0
        d_cn_neg = polars[idx_neg].cn_yaw0 - base.cn_yaw0
        assert math.isclose(d_cl_pos, +0.0025, abs_tol=1.0e-12)
        assert math.isclose(d_cn_pos, +0.0010, abs_tol=1.0e-12)
        assert math.isclose(d_cl_neg, -0.0025, abs_tol=1.0e-12)
        assert math.isclose(d_cn_neg, -0.0010, abs_tol=1.0e-12)
        assert d_cl_pos * d_cn_pos > 0.0
        assert d_cl_neg * d_cn_neg > 0.0

    assert rep.details["fold_asymmetry_score"] > 0.08
    assert rep.details["combined_disturbance_score"] > 0.05
    assert rep.overall_robustness_score > 0.25
    assert rep.overall_robustness_score / rep.details["stiffness_factor"] > 0.55


def test_stage2_and_stage25_benchmark_use_same_sign_adverse_yaw_perturbations() -> None:
    """Stage 2 and Stage 2.5 trim perturbations must inject same-sign adverse yaw without spiral crash."""
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = _build_ref_glider(candidate_id="iss-202-stage2")

    captured: List[Tuple[List[VLMPolar], List[FlightSummary]]] = []
    orig_simulate_batch = bench.sim.simulate_batch

    def _spy_simulate_batch(*args: Any, **kwargs: Any) -> Any:
        polars_arg = kwargs["polars"] if "polars" in kwargs else args[0]
        summaries = orig_simulate_batch(*args, **kwargs)
        captured.append((list(polars_arg), list(summaries)))
        return summaries

    bench.sim.simulate_batch = _spy_simulate_batch  # type: ignore[method-assign]

    res2 = bench.evaluate(cand)
    res25 = bench.evaluate_high_fidelity(cand)

    assert res2.valid and res25.valid
    assert len(captured) == 2

    for polars, summaries in captured:
        # [PERF-02] Symmetric aircraft reuses +roll summary for -roll (4 slots in Stage 2; 5 in Stage 2.5)
        assert len(polars) in (4, 5)
        assert len(summaries) == len(polars)
        mid_flex = polars[1]
        trim_pos = polars[3]
        d_cl_pos = trim_pos.cl_roll0 - mid_flex.cl_roll0
        d_cn_pos = trim_pos.cn_yaw0 - mid_flex.cn_yaw0
        assert math.isclose(d_cl_pos, +0.0035, abs_tol=1.0e-12)
        assert math.isclose(d_cn_pos, +0.0015, abs_tol=1.0e-12)
        assert d_cl_pos * d_cn_pos > 0.0
        trim_summaries = [summaries[3]]
        if len(polars) == 5:
            trim_neg = polars[4]
            d_cl_neg = trim_neg.cl_roll0 - mid_flex.cl_roll0
            d_cn_neg = trim_neg.cn_yaw0 - mid_flex.cn_yaw0
            assert math.isclose(d_cl_neg, -0.0035, abs_tol=1.0e-12)
            assert math.isclose(d_cn_neg, -0.0015, abs_tol=1.0e-12)
            assert d_cl_neg * d_cn_neg > 0.0
            trim_summaries.append(summaries[4])

        # Trim perturbations must survive stably rather than spiral-crashing (>90 deg roll)
        for trim_summary in trim_summaries:
            assert not trim_summary.diverged
            assert not trim_summary.crashed
            assert trim_summary.max_abs_roll_deg < 75.0
