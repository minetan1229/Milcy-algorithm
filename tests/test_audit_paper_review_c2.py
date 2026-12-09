"""Regression & TO-DOMINANT speedup tests for Cluster 02 (T-04, T-05, T-06, T-07)."""

from __future__ import annotations

from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.genome import FoldStep


def test_t04_validate_crease_pattern_physics_no_duplicate_vertex_counts() -> None:
    """T-04: Interior vertices must be counted once (no 2x/3x inflation from duplicate clustering)."""
    steps = [
        FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="f1"),
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="f2"),
        FoldStep(step_index=2, crease_line=((0.0, 0.25), (1.0, 0.25)), fold_angle_deg=180.0, mountain=True, label="f3"),
    ]
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=3)
    assert not res.flat_foldable_ok
    assert res.maekawa_violations == 2
    assert len(res.reasons) == 2
