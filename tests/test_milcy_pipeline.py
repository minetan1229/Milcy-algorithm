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


def test_grid_archive_rejects_invalid_bins_and_ranges() -> None:
    import pytest
    from milcy.search.grid import MAPElitesGridArchive

    with pytest.raises(ValueError, match="bins"):
        MAPElitesGridArchive(bins=(0, 6, 6))
    with pytest.raises(ValueError, match="bins"):
        MAPElitesGridArchive(bins=(-1, 6, 6))
    with pytest.raises(ValueError, match="ranges"):
        MAPElitesGridArchive(ranges=((0.34, 0.18), (0.0, 0.5), (0.75, 1.85)))
    with pytest.raises(ValueError, match="ranges"):
        MAPElitesGridArchive(ranges=((0.18, float("nan")), (0.0, 0.5), (0.75, 1.85)))


def test_cli_config_validation_handles_empty_and_malformed_sections(tmp_path: Path) -> None:
    import pytest
    from milcy.cli import _get_config_section

    assert _get_config_section({"map_elites": None}, "map_elites") == {}
    with pytest.raises(ValueError, match="mapping"):
        _get_config_section({"map_elites": 123}, "map_elites")

    bad_bins_yaml = tmp_path / "bad_bins.yaml"
    bad_bins_yaml.write_text("map_elites:\n  bins: [6, 6]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bins"):
        run_pipeline(iterations=1, output_dir=str(tmp_path / "out1"), config_path=str(bad_bins_yaml))

    bad_range_yaml = tmp_path / "bad_range.yaml"
    bad_range_yaml.write_text("map_elites:\n  wing_loading_range: [0.4, 0.2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="wing_loading_range"):
        run_pipeline(iterations=1, output_dir=str(tmp_path / "out2"), config_path=str(bad_range_yaml))

    empty_sec_yaml = tmp_path / "empty_sec.yaml"
    empty_sec_yaml.write_text("map_elites:\nbenchmark:\ntrim:\nsurrogate:\n", encoding="utf-8")
    res = run_pipeline(
        iterations=1,
        seed=42,
        output_dir=str(tmp_path / "out3"),
        top_k=1,
        trim_iterations=1,
        bootstrap_count=1,
        mcts_iterations=2,
        config_path=str(empty_sec_yaml),
    )
    assert (tmp_path / "out3" / "summary.json").exists()
    assert "archive_elites" in res
