"""Regression tests for T-13 (SHA-03): no_mcts init parity, Holm-Bonferroni/Wilcoxon/Cliff's delta, ARCHIVE_BINS SSOT, and post-reeval invalid elite purge."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import pytest

import tools.run_paper_benchmarks as rpb
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator


def test_t13_make_archive_uses_archive_ssot(monkeypatch: pytest.MonkeyPatch) -> None:
    """_make_archive() must pass ARCHIVE_BINS and ARCHIVE_RANGES rather than hardcoded defaults."""
    custom_bins = (4, 5, 6)
    custom_ranges = ((0.15, 0.25), (0.12, 0.60), (0.65, 1.20))
    monkeypatch.setattr(rpb, "ARCHIVE_BINS", custom_bins)
    monkeypatch.setattr(rpb, "ARCHIVE_RANGES", custom_ranges)

    grid = rpb._make_archive()
    assert grid.bins == custom_bins
    assert grid.ranges == custom_ranges


def test_t13_no_mcts_uses_random_bootstrap_not_single_default() -> None:
    """no_mcts with iterations=0 must evaluate bootstrap_count random candidates (matching cli --no-mcts), not 1 default."""
    bench = DeterministicFlightBenchmark(duration_s=1.0, dt=0.005, device="cpu", perturbation_weight=0.25)
    rob = RobustnessEvaluator(benchmark=bench, duration_s=1.0, dt=0.005, device="cpu")
    res = rpb._run_variant(
        variant="no_mcts",
        iterations=0,
        seed=42,
        bootstrap_count=3,
        mcts_iterations=10,
        batch_size=2,
        eval_benchmark=bench,
        robustness_eval=rob,
    )
    assert res["total_evaluations"] >= 2.0, f"no_mcts only evaluated {res['total_evaluations']} (single default bug)"


def test_t13_post_reeval_purges_invalid_elites_from_coverage_and_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When canonical re-evaluation invalidates no_perturbation elites, coverage and elites must reflect the purged archive."""
    bench = DeterministicFlightBenchmark(duration_s=1.0, dt=0.005, device="cpu", perturbation_weight=0.25)
    rob = RobustnessEvaluator(benchmark=bench, duration_s=1.0, dt=0.005, device="cpu")

    def _invalidate_all(candidates: Sequence[Any]) -> list[Any]:
        out = []
        for c in candidates:
            if c.benchmark is not None:
                c.benchmark = replace(c.benchmark, valid=False, composite_score=0.0)
            out.append(c.benchmark)
        return out

    monkeypatch.setattr(bench, "evaluate_batch", _invalidate_all)
    res = rpb._run_variant(
        variant="no_perturbation",
        iterations=0,
        seed=42,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        eval_benchmark=bench,
        robustness_eval=rob,
    )
    assert res["elites"] == 0.0
    assert res["coverage"] == 0.0
    assert res["best_score"] == 0.0
    assert res["qd_score"] == 0.0


def test_t13_holm_bonferroni_wilcoxon_and_cliffs_delta_present() -> None:
    """run_paper_benchmarks summary must report Wilcoxon p, Holm-Bonferroni adjusted p >= raw p, and Cliff's delta."""
    rep = rpb.run_paper_benchmarks(
        seeds=(42, 43),
        iterations=1,
        bootstrap_count=2,
        mcts_iterations=2,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "no_mcts", "random_search"),
        output_dir=None,
    )
    for variant in ("no_mcts", "random_search"):
        entry = rep["summary"][variant]
        for metric in ("best", "qd", "robustness"):
            raw_mw = entry[f"mannwhitney_p_vs_full_{metric}"]
            holm_mw = entry[f"holm_adjusted_p_vs_full_{metric}"]
            raw_wx = entry[f"wilcoxon_p_vs_full_{metric}"]
            holm_wx = entry[f"holm_adjusted_wilcoxon_p_vs_full_{metric}"]
            delta = entry[f"cliffs_delta_vs_full_{metric}"]
            assert 0.0 <= raw_mw <= holm_mw <= 1.0
            assert 0.0 <= raw_wx <= holm_wx <= 1.0
            assert -1.0 <= delta <= 1.0
