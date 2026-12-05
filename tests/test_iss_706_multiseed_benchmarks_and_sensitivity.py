"""Regression tests for ISS-706 (TD-06): 10-seed benchmark statistical tests
(Cliff's delta, Holm-Bonferroni, Wilcoxon, 95% bootstrap CI), reward sensitivity
analysis (Spearman rho / Kendall tau), and generated docs/data reports integrity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from tools.run_paper_benchmarks import (
    bootstrap_mean_ci,
    cliffs_delta,
    holm_bonferroni_adjust,
    wilcoxon_signed_rank_p,
)
from tools.run_reward_sensitivity import (
    kendall_tau_corr,
    run_reward_sensitivity,
    spearman_rank_corr,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_iss706_statistical_helpers_exact_math() -> None:
    """Cliff's delta, Holm-Bonferroni, Wilcoxon, and bootstrap CI match exact mathematical properties."""
    # Complete separation -> delta = +1.0 / -1.0; identical -> 0.0
    a = [10.0, 11.0, 12.0, 13.0]
    b = [1.0, 2.0, 3.0, 4.0]
    assert math.isclose(cliffs_delta(a, b), 1.0, abs_tol=1e-12)
    assert math.isclose(cliffs_delta(b, a), -1.0, abs_tol=1e-12)
    assert math.isclose(cliffs_delta(a, a), 0.0, abs_tol=1e-12)
    assert cliffs_delta([], a) == 0.0

    # Holm-Bonferroni step-down exact values
    adj = holm_bonferroni_adjust([0.04, 0.01, 0.20])
    # Sorted: 0.01 (*3 = 0.03), 0.04 (*2 = 0.08), 0.20 (*1 = 0.20)
    assert math.isclose(adj[1], 0.03, abs_tol=1e-12)
    assert math.isclose(adj[0], 0.08, abs_tol=1e-12)
    assert math.isclose(adj[2], 0.20, abs_tol=1e-12)
    assert holm_bonferroni_adjust([]) == []

    # Paired Wilcoxon signed-rank on identical vs shifted sequences
    assert wilcoxon_signed_rank_p(a, a) == 1.0
    assert wilcoxon_signed_rank_p([1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]) < 0.05

    # Deterministic 95% bootstrap CI brackets the sample mean
    ci_lo, ci_hi = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=1000, seed=42)
    ci_lo2, ci_hi2 = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=1000, seed=42)
    assert ci_lo == ci_lo2 and ci_hi == ci_hi2
    assert ci_lo < 3.0 < ci_hi

    # Rank correlation helpers
    assert math.isclose(spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]), 1.0, abs_tol=1e-12)
    assert math.isclose(spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]), -1.0, abs_tol=1e-12)
    assert math.isclose(kendall_tau_corr([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]), 1.0, abs_tol=1e-12)
    assert math.isclose(kendall_tau_corr([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]), -1.0, abs_tol=1e-12)


def test_iss706_generated_10seed_paper_benchmarks_integrity() -> None:
    """docs/data/paper_benchmarks.json & .md contain 10 seeds, all 3 valid baselines, Cliff's d, Holm p, CI, provenance."""
    json_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.json"
    md_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.md"
    rep = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert len(rep["seeds"]) == 10
    assert rep["iterations"] >= 60
    assert "provenance" in rep and "config_ssot" in rep

    # All 3 hand-designed reference baselines valid == 1.0
    for name in ("ref_classic_dart", "ref_balanced_glider", "ref_wide_glider"):
        assert rep["reference_hand_designs"][name]["valid"] == 1.0
        assert rep["reference_hand_designs"][name]["composite_score"] > 0.0

    # Summary includes 95% CI and non-reference comparisons include Cliff's d, Wilcoxon, Holm-Bonferroni
    for v, sv in rep["summary"].items():
        for metric in ("best_score", "qd_score", "coverage"):
            assert "ci95_low" in sv[metric] and "ci95_high" in sv[metric]
            assert sv[metric]["ci95_low"] <= sv[metric]["mean"] <= sv[metric]["ci95_high"]
        if v != "full_milcy":
            assert -1.0 <= sv["cliffs_delta_vs_full_best"] <= 1.0
            assert -1.0 <= sv["cliffs_delta_vs_full_qd"] <= 1.0
            assert 0.0 <= sv["holm_p_vs_full_best"] <= 1.0
            assert 0.0 <= sv["holm_p_vs_full_qd"] <= 1.0
            assert 0.0 <= sv["wilcoxon_p_vs_full_best"] <= 1.0
            assert 0.0 <= sv["wilcoxon_p_vs_full_qd"] <= 1.0

    assert "Cliff's d" in md_text
    assert "Holm" in md_text


def test_iss706_reward_sensitivity_smoke_and_report_integrity(tmp_path: Path) -> None:
    """run_reward_sensitivity executes cleanly and docs/data/reward_sensitivity_report.json is complete."""
    smoke = run_reward_sensitivity(
        iterations=4,
        bootstrap_count=2,
        mcts_iterations=4,
        seed=42,
        duration_s=1.5,
        output_path=tmp_path / "reward_sens.json",
    )
    assert (tmp_path / "reward_sens.json").is_file()
    assert smoke["pool_size"] >= 3
    assert len(smoke["scenarios"]) == 10
    assert "provenance" in smoke

    rep_path = REPO_ROOT / "docs" / "data" / "reward_sensitivity_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["pool_size"] >= 5
    assert "provenance" in rep
    assert len(rep["scenarios"]) == 10
    for sc in rep["scenarios"].values():
        assert -1.0 <= sc["spearman_rho"] <= 1.0
        assert -1.0 <= sc["kendall_tau"] <= 1.0
    assert rep["summary"]["min_spearman_rho"] > 0.8
    assert rep["summary"]["min_kendall_tau"] > 0.7
