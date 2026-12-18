"""Regression tests for Issue #172: local ply-count parameterized Gallivan bend limit."""

from __future__ import annotations

import math

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    gallivan_min_fold_length_for_plies_m,
    gallivan_min_fold_length_m,
    paper_thickness_m,
    validate_crease_pattern_physics,
)


def test_iss172_gallivan_for_plies_matches_exact_power_of_two() -> None:
    t = paper_thickness_m(80.0)
    for n in range(1, 6):
        assert math.isclose(
            gallivan_min_fold_length_for_plies_m(t, 1 << n),
            gallivan_min_fold_length_m(t, n),
            rel_tol=1e-12,
        )


def test_iss172_fc5_fc6_use_local_ply_gallivan_monotonically() -> None:
    comp = ParametricOrigamiCompiler()
    reqs = {}
    for fc in (4, 5, 6):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc), paper_gsm=80.0)
        steps = comp.compile_steps(cfg)
        res = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=fc)
        reqs[fc] = res.required_length_m
    t = paper_thickness_m(80.0)
    assert math.isclose(reqs[4], gallivan_min_fold_length_for_plies_m(t, 16), rel_tol=1e-9)
    assert math.isclose(reqs[5], gallivan_min_fold_length_for_plies_m(t, 24), rel_tol=1e-9)
    assert math.isclose(reqs[6], gallivan_min_fold_length_for_plies_m(t, 28), rel_tol=1e-9)
    assert reqs[4] < reqs[5] < reqs[6]
