"""Regression tests for Tier 0 threshold sensitivity sweep (ID 3-3)."""

from __future__ import annotations

import json

from milcy.origami import adapter as adapter_mod
from tools.eval_tier0_threshold_sensitivity import (
    DEFAULT_OUT_JSON,
    run_threshold_sweep,
)


def test_archived_tier0_sensitivity_json_valid() -> None:
    assert DEFAULT_OUT_JSON.is_file()
    data = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
    assert len(data["grid"]) == 16  # 4 alphas x 4 angle tolerances
    for row in data["grid"]:
        assert 0.0 <= row["acceptance_rate"] <= 1.0
        assert row["n_accepted"] <= row["n_total"]


def test_threshold_sweep_restores_globals() -> None:
    orig_alpha = adapter_mod._TIER0_LAYER_ALPHA
    report = run_threshold_sweep(
        n_candidates=8,
        seed=7,
        alphas=(0.0, 0.30),
        angle_tols_deg=(1.5, 3.0),
    )
    assert adapter_mod._TIER0_LAYER_ALPHA == orig_alpha
    assert len(report["grid"]) == 4
    for row in report["grid"]:
        assert row["n_total"] == 8
        assert 0.0 <= row["acceptance_rate"] <= 1.0
