"""Audit T-08a regression tests: CLI bootstrap feasibility + empty shortlist guard, and Surrogate (Xf, yf) cache."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cli import _bootstrap_random_population, run_pipeline
from milcy.interfaces import FlightBenchmarkResult, EvaluationMetric, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.engine import MAPElitesEngine
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features


def test_t08a_surrogate_feasibility_cache_bit_exact() -> None:
    """S-09: Cached (Xf, yf) produces bit-identical P(feasible|x) and invalidates cleanly on observe()."""
    m = RBFSurrogateModel(max_samples=64)
    for i in range(40):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(elevon_left_deg=-4.0 + 0.2 * i, elevon_right_deg=-4.0 + 0.2 * i)
        )
        m.observe(cfg, score=float(i), feasible=(i % 3 != 0))
    queries = [
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=-1.0 + 0.5 * j, elevon_right_deg=-1.0 + 0.5 * j))
        for j in range(8)
    ]
    xq = np.stack([extract_config_features(c, include_extended=True) for c in queries], axis=0)
    p1 = m.predict_feasibility(queries, _xq=xq)
    p2 = m.predict_feasibility(queries, _xq=xq)
    assert np.array_equal(p1, p2)

    # New observation must invalidate cache and update predictions
    m.observe(queries[0], score=0.0, feasible=False)
    p3 = m.predict_feasibility(queries, _xq=xq)
    assert p3[0] < p1[0]


def test_t08a_cli_bootstrap_records_infeasible_samples() -> None:
    """S-05/VN-02: _bootstrap_random_population must pass feasible=bool(b.valid) and record Tier-0 failures."""
    archive = MAPElitesGridArchive(bins=(4, 4, 4))
    bench = DeterministicFlightBenchmark(duration_s=0.5, dt=0.005, device="cpu")
    engine = MAPElitesEngine(archive=archive, benchmark=bench, adapter=OrigamiAdapter(), seed=7)
    observed: list[tuple[float, bool]] = []
    orig_obs = engine.surrogate.observe

    def _spy(cfg: ParametricOrigamiConfig, score: float, feasible: bool = True) -> None:
        observed.append((score, feasible))
        orig_obs(cfg, score, feasible=feasible)

    engine.surrogate.observe = _spy  # type: ignore[method-assign]
    with patch("milcy.cli.validate_tier0", return_value=(False, ["forced_tier0_fail"])):
        _bootstrap_random_population(engine, count=2)
    assert len(observed) > 0
    assert all(feas is False and sc == 0.0 for sc, feas in observed)


def test_t08a_cli_shortlist_drops_invalid_stage25_elites(tmp_path) -> None:
    """W-02/ATK-W-5: If Stage 2.5 high-fidelity rejects all shortlisted elites, top_results must not export invalid elites."""
    bad_metric = EvaluationMetric(speed_mps=6.0, flight_time_s=0.0, max_ld_ratio=0.0, stability=0.0, distance_m=0.0, steady_glide_fraction=0.0, max_altitude_m=0.0, landed=False, diverged=False, status="crashed", crashed=True)
    bad_hf = FlightBenchmarkResult(low_speed=bad_metric, mid_speed=bad_metric, composite_score=0.0, valid=False, rejection_reason="forced_hf_fail")
    with patch.object(DeterministicFlightBenchmark, "evaluate_high_fidelity", return_value=bad_hf):
        res = run_pipeline(
            iterations=2,
            seed=42,
            output_dir=str(tmp_path),
            top_k=2,
            trim_iterations=0,
            bootstrap_count=2,
            mcts_iterations=4,
            device="cpu",
        )
    assert res["top_results"] == []
