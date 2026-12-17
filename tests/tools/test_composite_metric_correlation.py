"""Regression tests for in-sim composite score vs physical metric correlation (ID 1-2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from tools.eval_composite_metric_correlation import (
    DEFAULT_OUT_FIG,
    DEFAULT_OUT_JSON,
    render_correlation_figure,
    sample_and_evaluate,
)


def test_archived_correlation_json_and_figures_exist() -> None:
    assert DEFAULT_OUT_JSON.is_file()
    assert DEFAULT_OUT_FIG.with_suffix(".png").is_file()
    assert DEFAULT_OUT_FIG.with_suffix(".svg").is_file()

    data = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
    assert data["config"]["n_evaluated"] >= 20
    for key in ("composite_vs_mean_distance_m", "composite_vs_mean_flight_time_s"):
        entry = data["correlations"][key]
        assert -1.0 <= entry["spearman_rho"] <= 1.0
        assert entry["ci95_low"] <= entry["spearman_rho"] <= entry["ci95_high"]
        assert math.isfinite(entry["spearman_p"])


def test_sample_and_evaluate_small_deterministic(tmp_path: Path) -> None:
    report = sample_and_evaluate(n_target=6, seed=123, duration_s=3.0, strict_v2=False)
    assert report["config"]["n_evaluated"] >= 4
    c_d = report["correlations"]["composite_vs_mean_distance_m"]
    assert math.isfinite(c_d["spearman_rho"])
    png_p, svg_p = render_correlation_figure(report, tmp_path / "corr_test")
    assert png_p.is_file() and png_p.stat().st_size > 1000
    assert svg_p.is_file() and svg_p.stat().st_size > 1000
