"""Regression tests for ISS-102: M/V sign separation, group-tagged slits, infinite-line nose replay, and <170 deg audit."""

from __future__ import annotations

from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.genome import FoldStep


def _mk(
    idx: int,
    p0: tuple[float, float],
    p1: tuple[float, float],
    ang: float = 180.0,
    mtn: bool = True,
    group: tuple[str, ...] = (),
    set_group: str = "",
) -> FoldStep:
    return FoldStep(
        step_index=idx,
        crease_line=(p0, p1),
        fold_angle_deg=ang,
        mountain=mtn,
        group=group,
        set_group=set_group,
    )


def test_iss102_counterexample_b_group_tagged_interior_slit_rejected() -> None:
    """Defect 2: interior dead-end slit with group=('body_l',) must be rejected."""
    res = validate_crease_pattern_physics(
        [_mk(0, (0.2, 0.5), (0.8, 0.5), 180.0, True, group=("body_l",), set_group="a")]
    )
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 1


def test_iss102_counterexample_c_165deg_kawasaki_violation_rejected() -> None:
    """Defect 4: 4-ray Kawasaki-violating vertex at 165 deg must not slip past 170 deg filter."""
    res = validate_crease_pattern_physics(
        [
            _mk(0, (0.5, 0.5), (0.9, 0.5), 165.0, True),
            _mk(1, (0.5, 0.5), (0.7, 0.846), 165.0, True),
            _mk(2, (0.5, 0.5), (0.124, 0.637), 165.0, True),
            _mk(3, (0.5, 0.5), (0.3, 0.154), 165.0, False),
        ]
    )
    assert res.flat_foldable_ok is False
    assert res.kawasaki_max_error_deg > 10.0


def test_iss102_chaos_glitch4_169p9deg_and_90deg_degree3_t_junction_rejected() -> None:
    """CHAOS GLITCH #4: degree-3 interior T-junction must be rejected at 169.9 deg and 90 deg alike."""
    for ang in (169.9, 90.0):
        res = validate_crease_pattern_physics(
            [
                _mk(1, (0.5, 0.0), (0.5, 1.0), ang, True),
                _mk(2, (0.0, 0.5), (0.5, 0.5), ang, True),
            ]
        )
        assert res.flat_foldable_ok is False, f"Degree-3 T-junction at {ang} deg should fail"
        assert res.maekawa_violations >= 1


def test_iss102_symmetric_all_mountain_unlabeled_vertex_rejected_by_maekawa() -> None:
    """Defect 1: 4-ray vertex with (+1,+1,+1,+1) must fail Maekawa |M-V|=4 != 2."""
    res = validate_crease_pattern_physics(
        [
            _mk(0, (0.5, 0.0), (0.5, 1.0), 180.0, True),
            _mk(1, (0.0, 0.5), (0.5, 0.5), 180.0, True),
            _mk(2, (0.5, 0.5), (1.0, 0.5), 180.0, True),
        ]
    )
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 1
