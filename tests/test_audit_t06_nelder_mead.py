"""Regression tests for T-06: Nelder-Mead boundary penalty, asymmetric midpoint, NaN guard, and bounds SSOT."""

import math
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import EvaluationMetric, FlightBenchmarkResult, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_nelder_mead_default_bounds_match_yaml_ssot() -> None:
    opt = NelderMeadTrimOptimizer(adapter=OrigamiAdapter(), benchmark=DeterministicFlightBenchmark(device="cpu"))
    assert opt.elevon_bounds == (-4.0, 8.0)
    assert opt.dihedral_bounds == (0.0, 8.0)


def test_evaluate_point_stores_pure_cost_without_barrier_penalty() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu", duration_s=1.5)
    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, elevon_bounds=(-4.0, 8.0), dihedral_bounds=(0.0, 8.0))
    cand = adapter.compile_candidate(ParametricOrigamiConfig())
    cost_in, pt_in, _ = opt._evaluate_point(8.0, 4.0, cand)
    cost_out, pt_out, _ = opt._evaluate_point(12.0, 4.0, cand)
    assert pt_in == pt_out == (8.0, 4.0)
    assert abs(cost_in - cost_out) < 1.0e-12


def test_asymmetric_midpoint_optimum_not_discarded() -> None:
    adapter = OrigamiAdapter()

    class _PeakAtMidpointBench(DeterministicFlightBenchmark):
        def evaluate_candidate(self, cand):
            el = cand.config.wing.elevon_left_deg
            er = cand.config.wing.elevon_right_deg
            sc = 0.80 if (abs(el - 1.5) < 0.2 and abs(er - 1.5) < 0.2) else 0.20
            m = EvaluationMetric(6.0, 1.5, 5.0, 0.8, 0.9, 10.0, 1.6, True, False, False, "landed")
            res = FlightBenchmarkResult(low_speed=m, mid_speed=m, composite_score=sc, valid=True)
            cand.benchmark = res
            return res

        def evaluate_batch(self, candidates):
            return [self.evaluate_candidate(c) for c in candidates]

    bench = _PeakAtMidpointBench(device="cpu")
    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=5, elevon_bounds=(-4.0, 8.0), dihedral_bounds=(0.0, 8.0))
    cand = adapter.compile_candidate(ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=4.5, elevon_right_deg=-1.5, has_winglet=False)))
    cand.benchmark = bench.evaluate_candidate(cand)
    res = opt.optimize_trim(cand)
    assert res.optimized_score >= res.initial_score
    assert res.optimized_score >= 0.79


def test_optimize_trim_rejects_nan_and_tier0_invalid_without_mutation() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu", duration_s=1.5)
    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=3)
    bad = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=float("nan"), dihedral_deg=float("nan")))
    )
    assert bad.metadata.get("tier0_valid") is False
    res = opt.optimize_trim(bad)
    assert res.optimized_score == 0.0
    assert not res.converged
    assert bad.metadata.get("tier0_valid") is False
    assert math.isnan(bad.config.wing.elevon_left_deg)
