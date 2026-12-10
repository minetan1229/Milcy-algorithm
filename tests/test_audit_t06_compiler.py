"""Audit T-06 regression tests: compiler duplicate cluster count (EU-02) and NaN/non-positive guards (F-08)."""

from __future__ import annotations

import math

import pytest

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.compiler import (
    FoldStep,
    compile_steps,
    gallivan_min_fold_length_m,
    paper_thickness_m,
    validate_crease_pattern_physics,
)


def test_t06_f08_paper_thickness_and_gallivan_reject_nan_inf_and_non_positive() -> None:
    """F-08: paper_thickness_m and gallivan_min_fold_length_m must reject NaN/Inf/non-positive/bool inputs."""
    for bad in [math.nan, math.inf, -math.inf, 0.0, -80.0, True]:
        with pytest.raises(ValueError):
            paper_thickness_m(bad)  # type: ignore[arg-type]

    for bad_t in [math.nan, math.inf, -math.inf, 0.0, -1e-4, False]:
        with pytest.raises(ValueError):
            gallivan_min_fold_length_m(bad_t, 3)  # type: ignore[arg-type]

    for bad_n in [-1, True]:
        with pytest.raises(ValueError):
            gallivan_min_fold_length_m(1e-4, bad_n)  # type: ignore[arg-type]

    assert paper_thickness_m(80.0) > 0.0
    assert gallivan_min_fold_length_m(1e-4, 0) == 0.0
    assert gallivan_min_fold_length_m(1e-4, 2) > 0.0


def test_t06_eu02_no_duplicate_maekawa_violation_count() -> None:
    """EU-02: Removing duplicate _collect_vertex_clusters at compiler.py:525-526 avoids inflated violation counts."""
    steps = [
        FoldStep(
            step_index=1,
            label="fold_1",
            crease_line=((0.5, 0.0), (0.5, 1.0)),
            fold_angle_deg=180.0,
            mountain=True,
            group="g1",
        ),
        FoldStep(
            step_index=2,
            label="fold_2",
            crease_line=((0.0, 0.5), (1.0, 0.5)),
            fold_angle_deg=180.0,
            mountain=True,
            group="g2",
        ),
    ]
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0)
    assert res.flat_foldable_ok is False
    # Previously, lines 509-510 AND 525-526 both extended vertex_clusters with uv_segments (3x inflation)
    assert res.maekawa_violations <= 2

    # Standard compiled parametric origami remains flat-foldable
    compiled = compile_steps(ParametricOrigamiConfig())
    ok_res = validate_crease_pattern_physics(compiled, paper_gsm=80.0)
    assert ok_res.flat_foldable_ok is True
    assert ok_res.maekawa_violations == 0
