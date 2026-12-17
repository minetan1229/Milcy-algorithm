"""Regression tests for Issue #121: cyclic vertex-order invariance of area_weighted_centroid_3d on concave planar polygons."""

from __future__ import annotations

import math

from milcy.origami.geometry_utils import area_weighted_centroid_3d


def test_iss121_concave_l_shape_area_and_centroid_invariant_to_cyclic_shift() -> None:
    """Concave L-shaped planar polygon (exact area=3.0, centroid=(5/6, 5/6, 0)) must be invariant across all cyclic rotations and reversals."""
    # Unit-grid L-shape: [0,2]x[0,2] minus [1,2]x[1,2] -> area = 3.0, centroid = (5/6, 5/6, 0)
    poly = [
        (0.0, 0.0, 0.0),
        (2.0, 0.0, 0.0),
        (2.0, 1.0, 0.0),
        (1.0, 1.0, 0.0),
        (1.0, 2.0, 0.0),
        (0.0, 2.0, 0.0),
    ]
    exp_area = 3.0
    exp_c = (5.0 / 6.0, 5.0 / 6.0, 0.0)
    n = len(poly)
    for shift in range(n):
        rot = poly[shift:] + poly[:shift]
        for variant in (rot, list(reversed(rot))):
            ctr, area = area_weighted_centroid_3d(variant)
            assert math.isclose(area, exp_area, rel_tol=1.0e-12), f"shift={shift}: area={area} != {exp_area}"
            for i in range(3):
                assert math.isclose(ctr[i], exp_c[i], abs_tol=1.0e-12), f"shift={shift}: ctr={ctr} != {exp_c}"


def test_iss121_tilted_3d_concave_chevron_cyclic_invariance() -> None:
    """Concave chevron lying on an arbitrary tilted 3D plane must conserve area and centroid under cyclic shifts."""
    # 2D chevron in (u, v): (0,0), (2,0), (1,1), (2,2), (0,2) -> area = 3.0
    # Embed in plane z = 0.5*x - 0.25*y + 1.0 (area scales by sqrt(1 + 0.25 + 0.0625) = sqrt(1.3125))
    pts_2d = [(0.0, 0.0), (2.0, 0.0), (1.0, 1.0), (2.0, 2.0), (0.0, 2.0)]
    poly3d = [(x, y, 0.5 * x - 0.25 * y + 1.0) for x, y in pts_2d]
    exp_area = 3.0 * math.sqrt(1.3125)
    c0, a0 = area_weighted_centroid_3d(poly3d)
    assert math.isclose(a0, exp_area, rel_tol=1.0e-12)
    for shift in range(1, len(poly3d)):
        rot = poly3d[shift:] + poly3d[:shift]
        cs, a_s = area_weighted_centroid_3d(rot)
        assert math.isclose(a_s, a0, rel_tol=1.0e-12)
        for i in range(3):
            assert math.isclose(cs[i], c0[i], abs_tol=1.0e-12)


def test_iss121_warped_nonplanar_quad_preserves_fan_behavior() -> None:
    """Non-planar warped quad must still produce finite positive area via 3D fan fallback."""
    warped = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.4), (0.0, 1.0, 0.0)]
    ctr, area = area_weighted_centroid_3d(warped)
    assert area > 1.0
    assert all(math.isfinite(v) for v in ctr)
