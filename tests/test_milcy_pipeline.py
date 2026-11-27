"""End-to-end tests for the 4-stage Milcy-algorithm pipeline (VLM + 6DoF)."""

from __future__ import annotations

from pathlib import Path

from milcy.cli import run_pipeline


def test_end_to_end_milcy_pipeline(tmp_path: Path) -> None:
    out_dir = tmp_path / "milcy_out"
    res = run_pipeline(
        iterations=6,
        seed=42,
        output_dir=str(out_dir),
        top_k=2,
        trim_iterations=4,
        bootstrap_count=3,
        mcts_iterations=8,
    )
    assert res["archive_elites"] >= 1
    assert len(res["top_results"]) >= 1
    top0 = res["top_results"][0]
    assert top0["composite_score"] > 0.0
    assert 0.0 <= top0["robustness_score"] <= 1.0
    assert (out_dir / "summary.json").exists()
