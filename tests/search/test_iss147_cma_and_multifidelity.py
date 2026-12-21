"""Tests for Issue #147 [6-2] & [6-3]: CMA-ES, CMA-ME, and multi-fidelity ablation variants."""
from __future__ import annotations

import math

import pytest

from tools.run_paper_benchmarks import (
    SUPPORTED_BENCHMARK_VARIANTS,
    _RigidWingBenchmark,
    _uncalibrated_profile,
    run_paper_benchmarks,
)


def test_supported_variants_and_ablation_helpers() -> None:
    for v in ("cma_es", "cma_me", "no_calibration", "no_stage25", "no_aeroelastic"):
        assert v in SUPPORTED_BENCHMARK_VARIANTS
    assert _RigidWingBenchmark.compute_aeroelastic_flex_detailed() == (0.0, 0.0, 1.0, 1.0)
    uncal = _uncalibrated_profile()
    assert uncal.polhamus_kv == 0.0
    assert uncal.cd0_form_offset == 0.0
    assert uncal.oswald_efficiency_cap == 1.0
    assert uncal.x_ac_shift_c == 0.0


def test_cma_and_multifidelity_variants_exact_budget() -> None:
    variants = ("full_milcy", "cma_es", "cma_me", "no_calibration", "no_stage25", "no_aeroelastic")
    rep = run_paper_benchmarks(
        seeds=(42,),
        iterations=12,
        bootstrap_count=3,
        mcts_iterations=6,
        batch_size=4,
        duration_s=3.0,
        variants=variants,
        eval_budget=14,
        strict_budget=True,
        strict_v2=False,
    )
    for v in variants:
        runs = rep["runs"][v]
        assert len(runs) == 1
        r = runs[0]
        assert r["total_evaluations"] == 14.0
        assert r["budget_exact"] == 1.0
        assert math.isfinite(r["best_score"]) and r["best_score"] >= 0.0
        assert math.isfinite(r["qd_score"]) and r["qd_score"] >= 0.0
        assert 0.0 <= r["coverage"] <= 1.0
        if v in ("no_calibration", "no_stage25", "no_aeroelastic") and r["elites"] > 0:
            assert r["canonical_re_evals"] >= 1.0


def test_cma_baselines_under_strict_v2() -> None:
    rep = run_paper_benchmarks(
        seeds=(43,),
        iterations=10,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=4,
        duration_s=3.0,
        variants=("cma_es", "cma_me"),
        eval_budget=12,
        strict_budget=True,
        strict_v2=True,
    )
    assert rep["strict_v2"] is True
    for v in ("cma_es", "cma_me"):
        r = rep["runs"][v][0]
        assert r["total_evaluations"] == 12.0
        assert r["budget_exact"] == 1.0
        assert r["elites"] >= 1.0


def test_unknown_variant_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported benchmark variant"):
        run_paper_benchmarks(
            seeds=(42,),
            iterations=4,
            bootstrap_count=1,
            mcts_iterations=2,
            batch_size=2,
            duration_s=2.0,
            variants=("nonexistent_variant",),
            eval_budget=4,
        )
