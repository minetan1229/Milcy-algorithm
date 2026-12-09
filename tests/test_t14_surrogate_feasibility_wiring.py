"""Regression tests for T-14 (SHA-04): engine.py surrogate feasibility wiring."""

from __future__ import annotations

from milcy.interfaces import (
    AircraftCandidate,
    AirframeGeometry,
    BehaviorDescriptor,
    EvaluationMetric,
    FlightBenchmarkResult,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive


class _FastAdapter:
    def compile_candidate(self, config: ParametricOrigamiConfig, candidate_id: str = "c", include_macro: bool = False) -> AircraftCandidate:
        geom = AirframeGeometry(
            mass_kg=0.005,
            wing_area_m2=0.03,
            wingspan_m=0.16,
            chord_m=0.22,
            aspect_ratio=0.9,
            cg_m=(0.05, 0.0, 0.0),
            keel_height_m=0.015,
            keel_length_m=0.15,
            keel_layers=4,
            step_count=16,
            planform_area_m2=0.03,
            planform_aspect_ratio=0.9,
            penetrations=0,
            fold_valid=True,
            thickness_limit_ok=True,
            flat_foldable_ok=True,
        )
        return AircraftCandidate(
            candidate_id=candidate_id,
            config=config,
            step_count=16,
            geometry=geom,
            descriptor=BehaviorDescriptor(
                wing_loading_kg_m2=0.18,
                static_stability=0.35,
                aspect_ratio=0.90,
            ),
            metadata={"tier0_valid": True, "tier0_reasons": []},
        )


class _ThresholdValidBenchmark:
    """Marks candidates with wingspan_ratio > 0.60 as crashed/buckled (valid=False)."""

    def evaluate_candidate(self, candidate: AircraftCandidate) -> FlightBenchmarkResult:
        if candidate.config.wing.wingspan_ratio > 0.60:
            m = EvaluationMetric(6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, True, False, "aeroelastic_buckled")
            res = FlightBenchmarkResult(m, m, composite_score=0.0, valid=False, rejection_reason="buckled")
        else:
            m = EvaluationMetric(6.0, 3.0, 6.0, 0.9, 0.9, 10.0, 1.5, True, False, False, "landed")
            res = FlightBenchmarkResult(m, m, composite_score=0.75, valid=True)
        candidate.benchmark = res
        return res

    def evaluate_batch(self, candidates):
        return [self.evaluate_candidate(c) for c in candidates]


def _make_seeded_engine(seed: int = 42) -> MAPElitesEngine:
    adapter = _FastAdapter()
    bench = _ThresholdValidBenchmark()
    archive = MAPElitesGridArchive()
    engine = MAPElitesEngine(
        archive=archive,
        adapter=adapter,  # type: ignore[arg-type]
        benchmark=bench,  # type: ignore[arg-type]
        seed=seed,
        use_surrogate=True,
        surrogate_min_samples=4,
    )
    seed_cfg = ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.58))
    seed_cand = adapter.compile_candidate(seed_cfg, candidate_id="seed-0")
    bench.evaluate_candidate(seed_cand)
    engine.surrogate.observe(seed_cand.config, seed_cand.benchmark.composite_score, feasible=True)
    archive.add_candidate(seed_cand)
    engine._update_island(0, seed_cand)
    return engine


def test_engine_run_iterations_marks_benchmark_invalid_as_infeasible() -> None:
    """run_iterations must pass feasible=False to surrogate.observe when benchmark.valid is False."""
    engine = _make_seeded_engine(seed=42)
    engine.run_iterations(iterations=20, mutation_rate=0.8)

    infeas_count = sum(1 for y in engine.surrogate._feas_ys if y == 0.0)
    assert infeas_count > 0, "Expected benchmark-invalid candidates to be recorded as infeasible (0.0)"
    assert all(y > 0.0 for y in engine.surrogate._ys), (
        f"Score GP must not be polluted with 0.0 from benchmark-invalid candidates: {engine.surrogate._ys}"
    )


def test_engine_run_batch_iterations_marks_benchmark_invalid_as_infeasible() -> None:
    """run_batch_iterations must pass feasible=False to surrogate.observe when benchmark.valid is False."""
    engine = _make_seeded_engine(seed=43)
    engine.run_batch_iterations(iterations=20, batch_size=4, mutation_rate=0.8)

    infeas_count = sum(1 for y in engine.surrogate._feas_ys if y == 0.0)
    assert infeas_count > 0, "Expected benchmark-invalid candidates in batch mode to be recorded as infeasible (0.0)"
    assert all(y > 0.0 for y in engine.surrogate._ys), (
        f"Score GP must not be polluted with 0.0 from benchmark-invalid candidates: {engine.surrogate._ys}"
    )
    q_good = ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.58))
    q_bad = ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.80))
    pf = engine.surrogate.predict_feasibility([q_good, q_bad])
    assert pf[0] > pf[1], f"Expected P(feas|good)={pf[0]:.4f} > P(feas|buckled)={pf[1]:.4f}"
