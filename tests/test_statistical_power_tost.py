"""Regression tests for post-hoc power analysis and TOST equivalence testing (ID 6-2)."""

from __future__ import annotations

import json
import math

import numpy as np

from tools.eval_statistical_power_tost import (
    DEFAULT_OUTPUT_JSON,
    posthoc_two_sample_power,
    welch_tost,
)


def test_archived_power_tost_json_is_complete_and_finite() -> None:
    assert DEFAULT_OUTPUT_JSON.is_file()
    data = json.loads(DEFAULT_OUTPUT_JSON.read_text(encoding="utf-8"))
    comps = data["comparisons"]
    assert len(comps) >= 9
    for c in comps:
        assert math.isfinite(c["cohens_d"])
        assert 0.0 <= c["posthoc_power_alpha05"] <= 1.0
        assert c["mde_cohens_d_80pct_power"] > 0.0
        assert "smd_0.5" in c["tost"]
        t05 = c["tost"]["smd_0.5"]
        assert 0.0 <= t05["p_tost"] <= 1.0


def test_welch_tost_detects_equivalence_and_non_equivalence() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(10.0, 0.2, size=30)
    y_eq = rng.normal(10.01, 0.2, size=30)
    y_diff = rng.normal(11.5, 0.2, size=30)

    res_eq = welch_tost(x, y_eq, low_bound=-0.5, high_bound=0.5, alpha=0.05)
    res_neq = welch_tost(x, y_diff, low_bound=-0.5, high_bound=0.5, alpha=0.05)
    assert res_eq["equivalent_at_alpha"] is True
    assert res_neq["equivalent_at_alpha"] is False


def test_posthoc_power_monotonic_and_large_d_safe() -> None:
    p_small, mde = posthoc_two_sample_power(0.2, 20, 20)
    p_med, _ = posthoc_two_sample_power(0.8, 20, 20)
    p_huge, _ = posthoc_two_sample_power(5.0, 20, 20)
    assert 0.0 < p_small < p_med <= p_huge <= 1.0
    assert math.isfinite(p_huge) and p_huge > 0.99
    assert 0.7 < mde < 1.1
