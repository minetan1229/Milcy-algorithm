"""Regression tests for ISS-103: flat-foldability validator replay, crease clipping, and slit detection."""

from __future__ import annotations

import math

import pytest

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics
from milcy.origami.genome import FoldStep
from milcy.origami.kernel_25d import Sequential2DOrigamiKernel


def test_isolated_interior_slit_rejected_even_when_valid_vertex_exists() -> None:
    """An isolated interior degree-1 slit must fail flat-foldability even alongside a valid 4-ray vertex."""
    bad_steps = [
        FoldStep(step_index=0, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="r0"),
        FoldStep(step_index=1, crease_line=((0.5, 0.5), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="r90"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="r180"),
        FoldStep(step_index=3, crease_line=((0.5, 0.5), (0.5, 0.0)), fold_angle_deg=180.0, mountain=False, label="r270"),
        FoldStep(step_index=4, crease_line=((0.2, 0.2), (0.35, 0.35)), fold_angle_deg=180.0, mountain=True, label="impossible_slit"),
    ]
    res = validate_crease_pattern_physics(bad_steps, paper_gsm=80.0, nose_fold_count=1, nose_length_ratio=0.5)
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 1


def test_isolated_interior_slit_rejected_inside_compiled_fc4_sequence() -> None:
    """Injecting an isolated interior slit into a compiled fc=4 sequence must be rejected."""
    comp = ParametricOrigamiCompiler()
    cfg4 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.35),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5),
    )
    steps = comp.compile_steps(cfg4)
    slit = FoldStep(
        step_index=len(steps),
        crease_line=((0.15, 0.15), (0.28, 0.25)),
        fold_angle_deg=180.0,
        mountain=True,
        label="impossible_slit",
    )
    res = validate_crease_pattern_physics(steps + [slit], paper_gsm=100.0, nose_fold_count=4, nose_length_ratio=0.35)
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 1


def test_non_flat_body_fold_excluded_so_left_half_replays_cleanly() -> None:
    """Excluding non-flat body fold keeps u in [0, 0.5] alive so corner_l and collar_l clip polygons."""
    comp = ParametricOrigamiCompiler()
    cfg4 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5),
    )
    steps = comp.compile_steps(cfg4)
    flat_steps = [s for s in steps if abs(abs(s.fold_angle_deg) - 180.0) <= 0.5 and s.label != "body"]
    assert all(s.label != "body" for s in flat_steps)

    kernel = Sequential2DOrigamiKernel()
    for lbl in ("corner_l", "corner_r", "collar_l", "collar_r"):
        s = next(st for st in flat_steps if st.label == lbl)
        u0, v0 = s.crease_line[0]
        u1, v1 = s.crease_line[1]
        hits = sum(1 for poly in kernel.polygons if kernel.clip_polygon(poly, (u0, v0), (u1 - u0, v1 - v0))[2] is not None)
        assert hits >= 1, f"{lbl} missed all polygons in 2.5D replay"


@pytest.mark.parametrize("fold_count", [3, 4, 5, 6])
def test_compiled_nose_creases_clipped_and_flat_foldable(fold_count: int) -> None:
    """Canonical fc=3..6 nose creases must be boundary/hinge-clipped and pass Kawasaki/Maekawa with ~0 error."""
    comp = ParametricOrigamiCompiler()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=fold_count, taper_ratio=0.62, nose_length_ratio=0.35),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5),
    )
    steps = comp.compile_steps(cfg)
    res = validate_crease_pattern_physics(steps, paper_gsm=100.0, nose_fold_count=fold_count, nose_length_ratio=0.35)
    assert res.flat_foldable_ok is True, f"fc={fold_count} failed: {res.reasons}"
    assert res.maekawa_violations == 0
    assert res.kawasaki_max_error_deg <= 1.0e-4

    # Verify nose_tuck endpoints lie on sheet boundary and nose_reinforce has at least one boundary endpoint
    def _on_boundary(pt: tuple[float, float]) -> bool:
        return pt[0] <= 1.0e-6 or pt[0] >= 1.0 - 1.0e-6 or pt[1] <= 1.0e-6 or pt[1] >= 1.0 - 1.0e-6

    for s in steps:
        if s.label in ("nose_tuck_l", "nose_tuck_r"):
            assert _on_boundary(s.crease_line[0]) and _on_boundary(s.crease_line[1])
        elif s.label in ("nose_reinforce_l", "nose_reinforce_r"):
            assert _on_boundary(s.crease_line[0]) or _on_boundary(s.crease_line[1])
        elif s.label in ("nose_lock_l", "nose_lock_r"):
            assert math.hypot(
                s.crease_line[1][0] - s.crease_line[0][0],
                s.crease_line[1][1] - s.crease_line[0][1],
            ) > 0.04
