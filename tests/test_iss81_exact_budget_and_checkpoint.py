from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import tools.run_paper_benchmarks as rpb
from tools.run_paper_benchmarks import (
    BudgetExceededError,
    _CountingBenchmarkProxy,
    parse_seed_spec,
    run_paper_benchmarks,
)


def test_iss81_parse_seed_spec_ranges_and_lists() -> None:
    assert parse_seed_spec("42..61") == list(range(42, 62))
    assert parse_seed_spec("42-44,50,60..61") == [42, 43, 44, 50, 60, 61]
    with pytest.raises(ValueError, match="descending"):
        parse_seed_spec("61..42")
    with pytest.raises(ValueError, match="Empty"):
        parse_seed_spec(" , ")


def test_iss81_counting_proxy_hard_budget_guard() -> None:
    class _DummyBench:
        def evaluate_candidate(self, cand: Any) -> str:
            return "ok"

        def evaluate_batch(self, cands: list[Any]) -> list[str]:
            return ["ok"] * len(cands)

    proxy = _CountingBenchmarkProxy(_DummyBench(), max_evaluations=3)  # type: ignore[arg-type]
    proxy.evaluate_candidate(object())
    proxy.evaluate_batch([object(), object()])
    assert proxy.eval_count == 3
    assert proxy.remaining == 0
    with pytest.raises(BudgetExceededError):
        proxy.evaluate_candidate(object())
    assert proxy.eval_count == 3


def test_iss81_exact_eval_budget_bootstrap_inclusive_all_variants(tmp_path: Path) -> None:
    """Every variant must hit exact eval_budget (bootstrap + search) with complete accounting & coverage stats."""
    out_dir = tmp_path / "iss81_exact"
    rep = run_paper_benchmarks(
        seeds=(42, 43),
        iterations=999,  # ignored when eval_budget is set
        bootstrap_count=3,
        mcts_iterations=8,
        batch_size=4,
        duration_s=1.0,
        variants=("full_milcy", "no_surrogate", "no_perturbation", "no_mcts", "random_search"),
        output_dir=out_dir,
        eval_budget=10,
        strict_budget=True,
    )
    assert rep["budget_mode"] == "exact_eval_budget"
    assert rep["eval_budget"] == 10
    assert isinstance(rep["git_dirty"], bool)
    assert "timestamp_utc" in rep

    for variant in ("full_milcy", "no_surrogate", "no_perturbation", "no_mcts", "random_search"):
        sv = rep["summary"][variant]
        assert sv["all_runs_budget_exact"] is True
        assert sv["total_evaluations"]["mean"] == pytest.approx(10.0, abs=1.0e-9)
        assert sv["total_evaluations"]["std"] == pytest.approx(0.0, abs=1.0e-9)
        for run in rep["runs"][variant]:
            assert run["total_evaluations"] == 10.0
            assert run["bootstrap_evaluations"] + run["search_evaluations"] == 10.0
            assert run["eval_budget_target"] == 10.0
            assert run["budget_exact"] == 1.0
            assert run["wall_time_s"] >= 0.0
            assert run["tier0_rejected_proposals"] >= 0.0
            assert run["canonical_re_evals"] >= 0.0

        if variant != "full_milcy":
            assert 0.0 <= sv["mannwhitney_p_vs_full_coverage"] <= sv["holm_adjusted_p_vs_full_coverage"] <= 1.0
            assert -1.0 <= sv["cliffs_delta_vs_full_coverage"] <= 1.0


def test_iss81_checkpoint_resume_skips_completed_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Running with resume=True must reuse cached (variant, seed) checkpoint records without re-running."""
    out_dir = tmp_path / "iss81_resume"
    rep1 = run_paper_benchmarks(
        seeds=(42, 43),
        bootstrap_count=2,
        mcts_iterations=6,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "random_search"),
        output_dir=out_dir,
        eval_budget=6,
    )
    assert (out_dir / "paper_benchmarks_checkpoint.jsonl").exists()

    call_count = 0
    orig_run_variant = rpb._run_variant

    def _spy_run_variant(*args: Any, **kwargs: Any) -> dict[str, float]:
        nonlocal call_count
        call_count += 1
        return orig_run_variant(*args, **kwargs)

    monkeypatch.setattr(rpb, "_run_variant", _spy_run_variant)
    rep2 = run_paper_benchmarks(
        seeds=(42, 43),
        bootstrap_count=2,
        mcts_iterations=6,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "random_search"),
        output_dir=out_dir,
        eval_budget=6,
        resume=True,
    )
    assert call_count == 0
    assert rep2["summary"]["full_milcy"]["best_score"] == rep1["summary"]["full_milcy"]["best_score"]
    assert rep2["summary"]["random_search"]["qd_score"] == rep1["summary"]["random_search"]["qd_score"]
