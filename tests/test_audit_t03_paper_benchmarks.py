"""Regression tests for T-03 (SHA-01, WLD-02, SHA-05): SSOT archive, no_mcts eval parity, uniform random, Holm/Cliff's delta."""

from pathlib import Path

import tools.run_paper_benchmarks as rpb
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator


def test_t03_make_archive_uses_yaml_ssot_ranges() -> None:
    """SHA-01/WLD-02: _make_archive() must pass ARCHIVE_BINS and ARCHIVE_RANGES."""
    arc = rpb._make_archive()
    assert arc.bins == rpb.ARCHIVE_BINS
    assert arc.ranges == rpb.ARCHIVE_RANGES


def test_t03_no_mcts_eval_parity_and_holm_cliffs_delta(tmp_path: Path) -> None:
    """WLD-02/SHA-05: no_mcts matches full_milcy bootstrap eval count; report includes Holm p and Cliff's delta."""
    eval_bench = DeterministicFlightBenchmark(duration_s=1.0, dt=0.002, device="cpu", perturbation_weight=0.25)
    rob_eval = RobustnessEvaluator(benchmark=eval_bench, duration_s=1.0, dt=0.002, device="cpu")
    r_full = rpb._run_variant(
        "full_milcy", iterations=4, seed=42, bootstrap_count=3, mcts_iterations=8, batch_size=2,
        eval_benchmark=eval_bench, robustness_eval=rob_eval,
    )
    r_nomcts = rpb._run_variant(
        "no_mcts", iterations=4, seed=42, bootstrap_count=3, mcts_iterations=8, batch_size=2,
        eval_benchmark=eval_bench, robustness_eval=rob_eval,
    )
    assert r_nomcts["total_evaluations"] == r_full["total_evaluations"]

    rep = rpb.run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "no_mcts", "random_search"),
        output_dir=tmp_path,
    )
    for v in ("no_mcts", "random_search"):
        sv = rep["summary"][v]
        assert "holm_p_vs_full_best" in sv
        assert "cliffs_delta_vs_full_best" in sv
        assert "a12_vs_full_best" in sv
        assert 0.0 <= sv["holm_p_vs_full_best"] <= 1.0
        assert -1.0 <= sv["cliffs_delta_vs_full_best"] <= 1.0
