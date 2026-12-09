"""Regression tests for Ticket T-15 (SHA-05 Category A): Nelder-Mead boundary penalty & asymmetric trim discard."""

from __future__ import annotations

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    EvaluationMetric,
    FlightBenchmarkResult,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def _metric() -> EvaluationMetric:
    return EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.8, 10.0, 1.5, True, False, False, "landed")


class _BoundaryOptMockBench(DeterministicFlightBenchmark):
    """Benchmark whose true optimum lies on the upper elevon box boundary (e = 8.0)."""

    def __init__(self) -> None:
        super().__init__(device="cpu")

    def evaluate_candidate(self, candidate) -> FlightBenchmarkResult:
        e = 0.5 * (candidate.config.wing.elevon_left_deg + candidate.config.wing.elevon_right_deg)
        d = candidate.config.wing.dihedral_deg
        score = 0.85 - 0.008 * abs(8.0 - e) - 0.005 * abs(4.0 - d)
        res = FlightBenchmarkResult(_metric(), _metric(), composite_score=max(0.05, score), valid=True)
        candidate.benchmark = res
        return res

    def evaluate_batch(self, candidates) -> list[FlightBenchmarkResult]:
        return [self.evaluate_candidate(c) for c in candidates]


class _SymPeakMockBench(DeterministicFlightBenchmark):
    """Benchmark whose peak for symmetric configs is at (e=2.5, d=3.5) with score 0.65."""

    def __init__(self) -> None:
        super().__init__(device="cpu")

    def evaluate_candidate(self, candidate) -> FlightBenchmarkResult:
        e = 0.5 * (candidate.config.wing.elevon_left_deg + candidate.config.wing.elevon_right_deg)
        d = candidate.config.wing.dihedral_deg
        score = max(0.10, 0.65 - 0.05 * ((e - 2.5) ** 2 + (d - 3.5) ** 2))
        res = FlightBenchmarkResult(_metric(), _metric(), composite_score=score, valid=True)
        candidate.benchmark = res
        return res

    def evaluate_batch(self, candidates) -> list[FlightBenchmarkResult]:
        return [self.evaluate_candidate(c) for c in candidates]


def test_t15_boundary_projection_does_not_penalize_boundary_optimum() -> None:
    """Projected feasible boundary point must store pure -score without barrier_penalty contamination."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=4.0, dihedral_deg=4.0)),
        candidate_id="t15-bound",
    )
    opt = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=_BoundaryOptMockBench(),
        elevon_bounds=(-4.0, 8.0),
        dihedral_bounds=(0.0, 8.0),
        max_iter=4,
    )
    cost_boundary, pt_boundary, _ = opt._evaluate_point(12.0, 4.0, cand)
    cost_interior, pt_interior, _ = opt._evaluate_point(7.5, 4.0, cand)
    assert pt_boundary == pytest.approx((8.0, 4.0))
    assert pt_interior == pytest.approx((7.5, 4.0))
    assert cost_boundary == pytest.approx(-0.85)
    assert cost_interior == pytest.approx(-0.846)
    assert cost_boundary < cost_interior


def test_t15_asymmetric_elevon_improvement_is_applied_without_regression() -> None:
    """Asymmetric candidate improved by symmetrized p0 must apply improvement and never report regression."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=1.5, elevon_right_deg=3.5, dihedral_deg=3.5)),
        candidate_id="t15-asym-improve",
    )
    cand.benchmark = FlightBenchmarkResult(_metric(), _metric(), composite_score=0.50, valid=True)

    opt = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=_SymPeakMockBench(),
        elevon_bounds=(-4.0, 8.0),
        dihedral_bounds=(0.0, 8.0),
        max_iter=4,
        high_fidelity=False,
    )
    res = opt.optimize_trim(cand)
    assert res.initial_score == pytest.approx(0.50)
    assert res.optimized_score == pytest.approx(0.65)
    assert res.optimized_score >= res.initial_score
    assert (cand.config.wing.elevon_left_deg, cand.config.wing.elevon_right_deg) == pytest.approx((2.5, 2.5))
    assert cand.benchmark is not None and cand.benchmark.composite_score == pytest.approx(0.65)


def test_t15_asymmetric_elevon_better_than_symmetric_is_preserved() -> None:
    """Asymmetric candidate scoring higher than symmetric search must be preserved without regression."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=1.5, elevon_right_deg=3.5, dihedral_deg=3.5)),
        candidate_id="t15-asym-keep",
    )
    cand.benchmark = FlightBenchmarkResult(_metric(), _metric(), composite_score=0.90, valid=True)

    opt = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=_SymPeakMockBench(),
        elevon_bounds=(-4.0, 8.0),
        dihedral_bounds=(0.0, 8.0),
        max_iter=4,
        high_fidelity=False,
    )
    res = opt.optimize_trim(cand)
    assert res.initial_score == pytest.approx(0.90)
    assert res.optimized_score == pytest.approx(0.90)
    assert (cand.config.wing.elevon_left_deg, cand.config.wing.elevon_right_deg) == pytest.approx((1.5, 3.5))
