"""Audit T-09 regression tests: Sim-to-Real validation & Markdown (S-02/ATK-W-4) and benchmark Markdown stats (S-03)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from tools.analyze_sim_to_real import CSV_FIELDNAMES, analyze_trials
from tools.run_paper_benchmarks import run_paper_benchmarks


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        w.writeheader()
        for r in rows:
            full = {k: "" for k in CSV_FIELDNAMES}
            full.update({k: str(v) for k, v in r.items()})
            w.writerow(full)


def test_t09_s02_sim_to_real_rejects_negative_distance_and_non_positive_height_or_time(tmp_path: Path) -> None:
    """S-02: analyze_trials must reject negative distances and non-positive launch height / flight time."""
    base = [
        {"design_id": "d1", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 5.0, "measured_distance_m": 4.8, "launch_height_m": 1.5, "flight_time_s": 1.2},
        {"design_id": "d2", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 8.0, "measured_distance_m": 7.5, "launch_height_m": 1.5, "flight_time_s": 1.8},
    ]
    for mut in [
        {"measured_distance_m": -1.0},
        {"sim_distance_m": -2.0},
        {"launch_height_m": 0.0},
        {"flight_time_s": 0.0},
    ]:
        rows = [dict(base[0], **mut), dict(base[1])]
        p = tmp_path / "bad.csv"
        _write_csv(p, rows)
        with pytest.raises(ValueError):
            analyze_trials(p, bootstrap=50, seed=42)


def test_t09_s02_sim_to_real_markdown_includes_stratified_spearman_and_power_warning(tmp_path: Path) -> None:
    """ATK-W-4: Markdown report must include speed-stratified Spearman and low-N power warning."""
    rows = [
        {"design_id": "d1", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 5.0, "measured_distance_m": 4.5, "launch_height_m": 1.5},
        {"design_id": "d2", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 7.0, "measured_distance_m": 6.5, "launch_height_m": 1.5},
        {"design_id": "d1", "trial_idx": 1, "launch_speed_class": "mid_10ms", "sim_distance_m": 10.0, "measured_distance_m": 9.2, "launch_height_m": 1.5},
        {"design_id": "d2", "trial_idx": 1, "launch_speed_class": "mid_10ms", "sim_distance_m": 13.0, "measured_distance_m": 12.1, "launch_height_m": 1.5},
    ]
    csv_p = tmp_path / "multi.csv"
    md_p = tmp_path / "report.md"
    _write_csv(csv_p, rows)
    analyze_trials(csv_p, output_md=md_p, bootstrap=50, seed=42)
    md = md_p.read_text(encoding="utf-8")
    assert "Speed-Stratified Within-Stratum Spearman" in md
    assert "Statistical Power Warning" in md


def test_t09_s03_paper_benchmarks_markdown_includes_holm_wilcoxon_cliffs_and_power_warning(tmp_path: Path) -> None:
    """S-03: run_paper_benchmarks Markdown report must expose Holm-Bonferroni, Wilcoxon, Cliff's delta, and low-seed warning."""
    run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "random_search"),
        output_dir=tmp_path,
    )
    md = (tmp_path / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Holm-Adj MW p" in md
    assert "Paired Wilcoxon p" in md
    assert "Cliff's delta" in md
    assert "Low-Seed Power Warning" in md
