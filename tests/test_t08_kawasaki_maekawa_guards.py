"""Regression tests for T-08 (FEY-02): Kawasaki & Maekawa theorem input guards."""

from __future__ import annotations

import math

from milcy.origami.compiler import check_vertex_kawasaki_maekawa
from milcy.origami.geometry_utils import validate_flat_foldable_vertex


def test_kawasaki_maekawa_rejects_nonpositive_sector_angles() -> None:
    """Negative or zero sector angles are geometrically impossible and must fail."""
    neg_deg = [-45.0, 135.0, 225.0, 45.0]
    neg_rad = [math.radians(a) for a in neg_deg]
    ok_g, errs_g = validate_flat_foldable_vertex(neg_rad, [1, 1, 1, -1])
    assert not ok_g and errs_g

    k_ok, m_ok, _ = check_vertex_kawasaki_maekawa(neg_deg, [1, 1, 1, -1])
    assert not k_ok and not m_ok

    zero_deg = [0.0, 180.0, 180.0, 0.0]
    zero_rad = [math.radians(a) for a in zero_deg]
    ok_z, errs_z = validate_flat_foldable_vertex(zero_rad, [1, 1, 1, -1])
    assert not ok_z and errs_z

    kz_ok, mz_ok, _ = check_vertex_kawasaki_maekawa(zero_deg, [1, 1, 1, -1])
    assert not kz_ok and not mz_ok


def test_kawasaki_maekawa_rejects_nan_and_inf_angles() -> None:
    """NaN and Inf sector angles must never pass IEEE-754 comparison checks."""
    nan_rad = [float("nan"), math.pi / 2, math.pi / 2, math.pi / 2]
    ok_nan, errs_nan = validate_flat_foldable_vertex(nan_rad, [1, 1, 1, -1])
    assert not ok_nan and errs_nan

    k_nan, m_nan, _ = check_vertex_kawasaki_maekawa([float("nan"), 90.0, 90.0, 90.0], [1, 1, 1, -1])
    assert not k_nan and not m_nan

    inf_rad = [float("inf"), float("-inf"), math.pi, math.pi]
    ok_inf, errs_inf = validate_flat_foldable_vertex(inf_rad, [1, 1, 1, -1])
    assert not ok_inf and errs_inf

    k_inf, m_inf, _ = check_vertex_kawasaki_maekawa([float("inf"), float("-inf"), 180.0, 180.0], [1, 1, 1, -1])
    assert not k_inf and not m_inf


def test_kawasaki_maekawa_rejects_zero_fold_sign_and_preserves_valid_vertex() -> None:
    """Unassigned/zero fold sign must fail Maekawa while valid 4-valent vertices still pass."""
    ok_zero, errs_zero = validate_flat_foldable_vertex([math.pi / 2] * 4, [0, 0, 1, -1])
    assert not ok_zero and errs_zero

    _, m_zero, _ = check_vertex_kawasaki_maekawa([90.0] * 4, [0, 0, 1, -1])
    assert not m_zero

    # Valid flat-foldable vertex must remain accepted
    ok_valid, errs_valid = validate_flat_foldable_vertex([math.pi / 2] * 4, [1, 1, 1, -1])
    assert ok_valid and not errs_valid

    k_valid, m_valid, err_valid = check_vertex_kawasaki_maekawa([90.0] * 4, [1, 1, 1, -1])
    assert k_valid and m_valid and err_valid == 0.0
