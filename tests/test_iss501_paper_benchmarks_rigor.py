"""Regression tests for ISS-501: paper benchmarks rigor, Tier-0 reference validity, provenance, and Markdown completeness."""

from __future__ import annotations

import json
from pathlib import Path

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from tools.run_paper_benchmarks import reference_hand_designs, run_paper_benchmarks

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_iss501_all_reference_hand_designs_pass_tier0_and_benchmark() -> None:
    """All 3 hand-designed reference baselines must pass validate_tier0 and produce valid positive scores."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu", perturbation_weight=0.25)
    designs = reference_hand_designs()
    assert set(designs.keys()) == {"ref_classic_dart", "ref_balanced_glider", "ref_wide_glider"}
    for name, cfg in designs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        ok, reasons = validate_tier0(cand)
        assert ok is True, f"{name} failed validate_tier0: {reasons}"
        res = bench.evaluate_candidate(cand)
        assert res.valid is True
        assert res.composite_score > 0.0


def test_iss501_benchmark_provenance_robustness_no_mcts_and_markdown(tmp_path: Path) -> None:
    """run_paper_benchmarks must emit provenance, eval counts, Stage 4 robustness, no_mcts, and full Markdown tables."""
    out_dir = tmp_path / "bench"
    rep = run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=1,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "no_mcts", "random_search"),
        output_dir=out_dir,
    )

    for key in (
        "git_commit",
        "cfd_calibration_version",
        "batch_size",
        "mcts_iterations",
        "grid_bins",
        "grid_ranges",
        "duration_s",
    ):
        assert key in rep

    for v in ("full_milcy", "no_mcts", "random_search"):
        sv = rep["summary"][v]
        assert "top_robustness_score" in sv
        assert "total_evaluations" in sv
        assert "median" in sv["best_score"] and "iqr" in sv["best_score"]
        assert sv["total_evaluations"]["mean"] >= 0.0
    assert "mannwhitney_p_vs_full_qd" in rep["summary"]["no_mcts"]
    assert "mannwhitney_p_vs_full_robustness" in rep["summary"]["no_mcts"]

    md = (out_dir / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Stage 4 Robustness" in md
    assert "med / IQR" in md
    assert "Best / QD / Rob" in md
    assert "Hand-Designed Reference Baselines" in md
    for name in ("ref_classic_dart", "ref_balanced_glider", "ref_wide_glider"):
        assert name in md


def test_iss501_committed_paper_benchmarks_artifacts_are_valid_and_fresh() -> None:
    """Committed docs/data/paper_benchmarks.{json,md} must have valid baselines, 6.0s duration, and provenance."""
    json_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.json"
    md_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.md"
    assert json_path.exists() and md_path.exists()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["duration_s"] == 6.0
    assert data["grid_bins"] == [6, 6, 6]
    assert data["git_commit"] != "unknown"
    assert data["cfd_calibration_version"] != "unknown"
    assert "no_mcts" in data["summary"]
    for name in ("ref_classic_dart", "ref_balanced_glider", "ref_wide_glider"):
        assert data["reference_hand_designs"][name]["valid"] == 1.0
        assert data["reference_hand_designs"][name]["composite_score"] > 0.0

    md = md_path.read_text(encoding="utf-8")
    assert "ref_balanced_glider" in md
    assert "no_mcts" in md
    assert "Stage 4 Robustness" in md
