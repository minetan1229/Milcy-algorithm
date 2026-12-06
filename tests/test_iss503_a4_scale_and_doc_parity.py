"""Regression tests for ISS-503: A4 84% preview disclosure, N/A fallbacks, and doc/code parity."""

from __future__ import annotations

from pathlib import Path

from milcy.interfaces import MAX_FOLD_STEPS, MIN_FOLD_STEPS
from milcy.search.grid import MAPElitesGridArchive
from tools.generate_printable_a4 import (
    _build_tuning_tip_text,
    _format_benchmark_subtitle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_iss503_unevaluated_json_uses_na_not_fabricated_numbers() -> None:
    """Missing benchmark metrics must display N/A instead of fabricated 2.40s / 4.50m."""
    sub = _format_benchmark_subtitle("unbenchmarked-id", {"candidate_id": "unbenchmarked-id", "config": {}})
    assert "2.40s" not in sub
    assert "4.50m" not in sub
    assert "複合滑空スコア: N/A" in sub
    assert "6DoF滞空時間: N/A" in sub
    assert "飛行距離: N/A" in sub

    # Evaluated metrics still format cleanly
    sub_eval = _format_benchmark_subtitle(
        "eval-id",
        {"benchmark": {"composite_score": 0.51234, "mid_speed": {"flight_time_s": 3.12, "distance_m": 11.45}}},
    )
    assert "0.5123" in sub_eval
    assert "3.12s" in sub_eval
    assert "11.45m" in sub_eval


def test_iss503_page2_tuning_tips_reflect_dihedral_and_zero_deg_launch() -> None:
    """Page 2 tuning tips must use actual aircraft dihedral and 0-deg horizontal launch reference."""
    tip = _build_tuning_tip_text(7.5)
    assert "7.5度" in tip
    assert "約3〜4度" not in tip
    assert "5度程度" not in tip
    assert "水平 0°" in tip


def test_iss503_page1_scale_disclosure_and_no_exaggeration() -> None:
    """Page 1 must disclose 84% preview scaling and point 1:1 printing to *_max_fullsize.png."""
    src = (REPO_ROOT / "tools" / "generate_printable_a4.py").read_text(encoding="utf-8")
    assert "Actual 1:1 scale for direct folding" not in src
    assert "航空工学的に最適な高性能グライダーが完成します" not in src
    assert "84%縮小" in src
    assert "*_max_fullsize.png" in src


def test_iss503_readme_and_docstrings_match_implementation() -> None:
    """README, robustness.py, and grid.py docstrings must match live implementation constants."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{MIN_FOLD_STEPS}〜{MAX_FOLD_STEPS} 工程パラメトリック折り紙文法" in readme
    assert "16〜24 工程" not in readme
    assert "16 フライト一括バッチ" in readme
    assert "10 フライト一括バッチ" not in readme

    rob_src = (REPO_ROOT / "milcy" / "eval" / "robustness.py").read_text(encoding="utf-8")
    assert "16-flight single batch" in rob_src
    assert "All 16 stress-test flights" in rob_src
    assert "Run all 16 stress tests" in rob_src
    assert "10-flight" not in rob_src

    grid = MAPElitesGridArchive()
    grid_src = (REPO_ROOT / "milcy" / "search" / "grid.py").read_text(encoding="utf-8")
    for lo, hi in grid.ranges:
        assert f"[{lo:.2f}, {hi:.2f}]" in grid_src
