"""End-to-end tests for the 4-stage Milcy-algorithm pipeline (VLM + 6DoF)."""

from __future__ import annotations



def test_end_to_end_milcy_pipeline(shared_cli_pipeline_run) -> None:
    out_dir, res = shared_cli_pipeline_run
    assert res["archive_elites"] >= 1
    assert len(res["top_results"]) >= 1
    top0 = res["top_results"][0]
    assert top0["composite_score"] > 0.0
    assert 0.0 <= top0["robustness_score"] <= 1.0
    assert (out_dir / "summary.json").exists()
