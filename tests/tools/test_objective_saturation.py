"""Regression tests for objective-function clamping & saturation diagnostic (ID 5-3)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from milcy.interfaces import EvaluationMetric
from tools.eval_objective_saturation import (
    DEFAULT_OUT_FIG,
    DEFAULT_OUT_JSON,
    decompose_metric_terms,
    evaluate_saturation_regime,
    render_saturation_figure,
)


def test_archived_saturation_report_and_figures_valid() -> None:
    assert DEFAULT_OUT_JSON.is_file()
    assert DEFAULT_OUT_FIG.with_suffix(".png").is_file()
    assert DEFAULT_OUT_FIG.with_suffix(".svg").is_file()

    data = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
    assert isinstance(data.get("diagnosis"), str) and len(data["diagnosis"]) > 20
    for regime in ("strict_v2", "baseline"):
        s = data["regimes"][regime]["summary"]
        assert s["n"] >= 10
        for sp in ("low_speed", "mid_speed"):
            assert s[sp]["max_reconstruction_err"] < 1e-10
            assert 0.0 <= s[sp]["eff_ld_25_clamp_rate"] <= 1.0
            assert 0.0 <= s[sp]["stability_1_clamp_rate"] <= 1.0
            assert 0.0 <= s[sp]["speed_factor_1_clamp_rate"] <= 1.0
            assert "variance_attribution_spearman" in s[sp]


def test_decompose_metric_terms_anti_cheat_and_timeout_edges() -> None:
    # Energy-altitude cap violation must be explicitly flagged
    m_cheat = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=2.0,
        max_ld_ratio=10.0,
        steady_glide_fraction=0.9,
        stability=0.8,
        distance_m=10.0,
        max_altitude_m=50.0,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    d_cheat = decompose_metric_terms(m_cheat)
    assert d_cheat["deterministic_score"] == 0.0
    assert d_cheat["anti_cheat_zeroed"] is True
    assert d_cheat["zero_reason"] == "energy_altitude_cap_exceeded"
    assert d_cheat["reconstruction_abs_err"] == 0.0

    # Timeout penalty must reconstruct exactly
    m_timeout = EvaluationMetric(
        speed_mps=10.0,
        flight_time_s=5.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.7,
        distance_m=20.0,
        max_altitude_m=2.0,
        landed=False,
        crashed=False,
        diverged=False,
        status="timeout",
    )
    d_to = decompose_metric_terms(m_timeout)
    assert d_to["anti_cheat_zeroed"] is False
    assert d_to["timeout_penalty"] == 0.85
    assert d_to["reconstruction_abs_err"] < 1e-12


def test_saturation_regime_small_run(tmp_path: Path) -> None:
    reg_s = evaluate_saturation_regime(strict_v2=True, n_target=4, seed=11, duration_s=3.0)
    reg_b = evaluate_saturation_regime(strict_v2=False, n_target=4, seed=22, duration_s=3.0)
    assert reg_s["summary"]["n"] >= 2
    assert reg_b["summary"]["n"] >= 2
    assert reg_s["summary"]["mid_speed"]["max_reconstruction_err"] < 1e-10
    assert math.isfinite(reg_s["summary"]["composite_mean"])

    png_p, svg_p = render_saturation_figure(
        {"regimes": {"strict_v2": reg_s, "baseline": reg_b}},
        tmp_path / "sat_test",
    )
    assert png_p.is_file() and png_p.stat().st_size > 1000
    assert svg_p.is_file() and svg_p.stat().st_size > 1000
