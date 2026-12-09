"""Regression tests for Cluster 03 paper-review audit tickets (T-08, T-09)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from milcy.cli import _bootstrap_random_population
from milcy.interfaces import (
    EvaluationMetric,
    FlightBenchmarkResult,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def _dummy_metric(valid: bool = False) -> EvaluationMetric:
    return EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=3.0 if valid else 0.0,
        max_ld_ratio=8.0 if valid else 0.0,
        steady_glide_fraction=0.8 if valid else 0.0,
        stability=0.9 if valid else 0.0,
        distance_m=12.0 if valid else 0.0,
        max_altitude_m=1.5 if valid else 0.0,
        landed=valid,
        crashed=not valid,
        diverged=False,
        status="landed" if valid else "rejected",
        launch_altitude_m=1.5,
    )


def test_t08_bootstrap_random_population_passes_feasible_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Infeasible benchmark and Tier-0 failures must be observed with feasible=False."""

    class _FailBench:
        def evaluate_candidate(self, cand: object) -> FlightBenchmarkResult:
            m0 = _dummy_metric(valid=False)
            res = FlightBenchmarkResult(
                low_speed=m0,
                mid_speed=m0,
                composite_score=0.0,
                valid=False,
                rejection_reason="diverged",
            )
            cand.benchmark = res  # type: ignore[attr-defined]
            return res

    eng = MAPElitesEngine(
        archive=MAPElitesGridArchive(),
        adapter=OrigamiAdapter(),
        benchmark=_FailBench(),  # type: ignore[arg-type]
        seed=42,
    )
    _bootstrap_random_population(eng, count=2)
    assert eng.surrogate._ys == [], "Invalid benchmark results must not enter GP regression _ys"
    assert len(eng.surrogate._feas_ys) > 0
    assert all(v == 0.0 for v in eng.surrogate._feas_ys), "Invalid benchmark results must record feasible=False (0.0)"

    # Also verify Tier-0 invalid seeds are observed with feasible=False
    eng_t0 = MAPElitesEngine(
        archive=MAPElitesGridArchive(),
        adapter=OrigamiAdapter(),
        benchmark=_FailBench(),  # type: ignore[arg-type]
        seed=42,
    )
    monkeypatch.setattr("milcy.cli.validate_tier0", lambda _cand: (False, ["forced_tier0_fail"]))
    _bootstrap_random_population(eng_t0, count=2)
    assert eng_t0.surrogate._ys == []
    assert len(eng_t0.surrogate._feas_ys) > 0
    assert all(v == 0.0 for v in eng_t0.surrogate._feas_ys)


def test_t08_nelder_mead_default_bounds_match_yaml_ssot() -> None:
    """NelderMeadTrimOptimizer default bounds must match config/milcy_map_elites.yaml."""
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "milcy_map_elites.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    trim_cfg = cfg["trim"]
    opt = NelderMeadTrimOptimizer()
    assert opt.elevon_bounds == tuple(float(x) for x in trim_cfg["elevon_bounds"])
    assert opt.dihedral_bounds == tuple(float(x) for x in trim_cfg["dihedral_bounds"])
    assert opt.elevon_bounds == (-4.0, 8.0)
    assert opt.dihedral_bounds == (0.0, 8.0)
