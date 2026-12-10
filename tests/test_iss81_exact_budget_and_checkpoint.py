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


def test_iss81_resume_rejects_stale_git_or_input_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resume must not reuse checkpoint entries when git_commit, git_dirty, diff hash, or input_hashes change."""
    out_dir = tmp_path / "iss81_stale"
    run_paper_benchmarks(
        seeds=(42,),
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("random_search",),
        output_dir=out_dir,
        eval_budget=4,
    )

    calls = 0
    orig_run = rpb._run_variant

    def _spy(*args: Any, **kwargs: Any) -> dict[str, float]:
        nonlocal calls
        calls += 1
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(rpb, "_run_variant", _spy)
    monkeypatch.setattr(rpb, "_get_git_commit", lambda: "deadbee")
    run_paper_benchmarks(
        seeds=(42,),
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("random_search",),
        output_dir=out_dir,
        eval_budget=4,
        resume=True,
    )
    assert calls == 1


def test_iss81_failed_attempt_logged_and_counted_with_ci_and_md_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mid-run failure must be persisted to checkpoint JSONL and aggregated into failed_attempts on resume."""
    import json

    out_dir = tmp_path / "iss81_fail_log"
    orig_run = rpb._run_variant
    fail_once = {"triggered": False}

    def _flaky_run(*args: Any, **kwargs: Any) -> dict[str, float]:
        if kwargs.get("variant") == "random_search" and kwargs.get("seed") == 43 and not fail_once["triggered"]:
            fail_once["triggered"] = True
            raise RuntimeError("simulated mid-run crash")
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(rpb, "_run_variant", _flaky_run)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run_paper_benchmarks(
            seeds=(42, 43),
            bootstrap_count=2,
            mcts_iterations=4,
            batch_size=2,
            duration_s=1.0,
            variants=("full_milcy", "random_search"),
            output_dir=out_dir,
            eval_budget=6,
        )

    ckpt_lines = [
        json.loads(line)
        for line in (out_dir / "paper_benchmarks_checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failed_recs = [r for r in ckpt_recs_filter(ckpt_lines, "failed")]
    assert len(failed_recs) == 1
    assert failed_recs[0]["variant"] == "random_search"
    assert failed_recs[0]["seed"] == 43
    assert failed_recs[0]["error_type"] == "RuntimeError"

    # Resume completes remaining seed and aggregates failed_attempts + paired-bootstrap CI + Markdown coverage
    rep = run_paper_benchmarks(
        seeds=(42, 43),
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "random_search"),
        output_dir=out_dir,
        eval_budget=6,
        resume=True,
    )
    assert rep["failed_attempts"]["total"] == 1
    assert rep["failed_attempts"]["by_variant"]["random_search"] == 1
    assert rep["failed_attempts"]["attempt_failure_rate"] == pytest.approx(1.0 / 5.0, abs=1.0e-6)
    assert rep["summary"]["random_search"]["failed_attempts"] == 1
    assert rep["metric_hierarchy"] == {
        "primary": ["qd_score", "best_score"],
        "secondary": ["coverage", "top_robustness_score"],
    }
    for m_key in ("best", "qd", "coverage", "robustness"):
        ci = rep["summary"]["random_search"][f"paired_bootstrap_ci95_vs_full_{m_key}"]
        assert len(ci) == 2 and ci[0] <= ci[1]

    md = (out_dir / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Metric Hierarchy:" in md
    assert "Coverage (Holm MW p / Wilcoxon p / Cliff's d)" in md


def ckpt_recs_filter(recs: list[dict[str, Any]], status: str) -> list[dict[str, Any]]:
    return [r for r in recs if r.get("status") == status]
