"""Regression tests for 8-design hand-folded baseline with Stage 3 trim (ID 6-1)."""

from __future__ import annotations

import json
import math

from tools.eval_hand_designs_with_trim import (
    DEFAULT_OUT_JSON,
    build_hand_design_suite,
    evaluate_suite,
)


def test_hand_design_suite_has_at_least_8_distinct_designs() -> None:
    suite = build_hand_design_suite()
    assert len(suite) >= 8
    ids = [cid for cid, _, _ in suite]
    assert len(set(ids)) == len(ids)


def test_archived_hand_designs_trimmed_benchmark_valid() -> None:
    assert DEFAULT_OUT_JSON.is_file()
    data = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
    s = data["summary"]
    assert data["config"]["n_designs"] == 8
    assert s["n_strict_v2_untrimmed_passing"] == 8
    assert s["n_flying_untrimmed"] == 8
    assert s["n_flying_strict_v2_trimmed"] == 8
    assert s["n_improved_by_stage3_trim"] >= 6
    assert s["best_stage3_unconstrained_score"] >= s["best_untrimmed_score"]
    for d in data["designs"]:
        assert d["untrimmed"]["valid"] is True
        assert d["trimmed_strict_v2_dihedral_only"]["strict_v2_ok"] is True
        assert "tier0_strict_v2_trimmed_ok" in d
        assert math.isfinite(d["untrimmed"]["composite_score"])
        assert math.isfinite(d["trimmed_stage3_unconstrained"]["composite_score"])


def test_evaluate_suite_fast_smoke() -> None:
    report = evaluate_suite(max_iter=4, max_restarts=0, duration_s=3.0)
    assert report["config"]["n_designs"] == 8
    assert report["summary"]["n_flying_untrimmed"] == 8
    assert report["summary"]["best_stage3_unconstrained_score"] > 0.0
