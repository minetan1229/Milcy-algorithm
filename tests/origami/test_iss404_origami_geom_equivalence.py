"""Regression tests for ISS-404 origami geometry hotspot optimizations."""

from __future__ import annotations

import random

import numpy as np

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, _compute_mesh_inertia_tensor
from milcy.origami.domain import _convex_overlap, assign_layers
from milcy.origami.geometry_utils import area_weighted_centroid_3d


def _reference_inertia_numpy(
    faces: list[object],
    mass_kg: float,
    cg_m: tuple[float, float, float],
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    if not faces or mass_kg <= 0.0:
        return None, None
    cg = np.asarray(cg_m, dtype=float)
    tri_areas: list[float] = []
    tri_m2: list[tuple[float, float, float, float, float, float]] = []
    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        arr = np.asarray(poly, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            continue
        v0 = arr[0] - cg
        for k in range(1, len(arr) - 1):
            v1 = arr[k] - cg
            v2 = arr[k + 1] - cg
            area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
            if area <= 1.0e-12:
                continue
            xx = (v0[0]*v0[0] + v1[0]*v1[0] + v2[0]*v2[0] + v0[0]*v1[0] + v1[0]*v2[0] + v2[0]*v0[0]) / 6.0
            yy = (v0[1]*v0[1] + v1[1]*v1[1] + v2[1]*v2[1] + v0[1]*v1[1] + v1[1]*v2[1] + v2[1]*v0[1]) / 6.0
            zz = (v0[2]*v0[2] + v1[2]*v1[2] + v2[2]*v2[2] + v0[2]*v1[2] + v1[2]*v2[2] + v2[2]*v0[2]) / 6.0
            xy = (
                2.0 * (v0[0]*v0[1] + v1[0]*v1[1] + v2[0]*v2[1])
                + v0[0]*v1[1] + v1[0]*v0[1]
                + v1[0]*v2[1] + v2[0]*v1[1]
                + v2[0]*v0[1] + v0[0]*v2[1]
            ) / 12.0
            xz = (
                2.0 * (v0[0]*v0[2] + v1[0]*v1[2] + v2[0]*v2[2])
                + v0[0]*v1[2] + v1[0]*v0[2]
                + v1[0]*v2[2] + v2[0]*v1[2]
                + v2[0]*v0[2] + v0[0]*v2[2]
            ) / 12.0
            yz = (
                2.0 * (v0[1]*v0[2] + v1[1]*v1[2] + v2[1]*v2[2])
                + v0[1]*v1[2] + v1[1]*v0[2]
                + v1[1]*v2[2] + v2[1]*v1[2]
                + v2[1]*v0[2] + v0[1]*v2[2]
            ) / 12.0
            tri_areas.append(area)
            tri_m2.append((float(xx), float(yy), float(zz), float(xy), float(xz), float(yz)))
    total_area = sum(tri_areas)
    if total_area <= 1.0e-12:
        return None, None
    ixx = iyy = izz = ixy = ixz = iyz = 0.0
    for area, (xx, yy, zz, xy, xz, yz) in zip(tri_areas, tri_m2, strict=True):
        mk = mass_kg * (area / total_area)
        ixx += mk * (yy + zz)
        iyy += mk * (xx + zz)
        izz += mk * (xx + yy)
        ixy -= mk * xy
        ixz -= mk * xz
        iyz -= mk * yz
    return (max(ixx, 1.0e-7), max(iyy, 1.0e-7), max(izz, 1.0e-7)), (float(ixy), float(ixz), float(iyz))


def _reference_centroid_numpy(
    poly: list[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], float]:
    if len(poly) < 3:
        return (0.0, 0.0, 0.0), 0.0
    p0 = np.asarray(poly[0], dtype=np.float64)
    total_a = 0.0
    moment = np.zeros(3, dtype=np.float64)
    for k in range(1, len(poly) - 1):
        p1 = np.asarray(poly[k], dtype=np.float64)
        p2 = np.asarray(poly[k + 1], dtype=np.float64)
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        if area > 1.0e-15:
            total_a += area
            moment += area * ((p0 + p1 + p2) / 3.0)
    if total_a <= 1.0e-15:
        return (0.0, 0.0, 0.0), 0.0
    c = moment / total_a
    return (float(c[0]), float(c[1]), float(c[2])), total_a


def test_iss404_inertia_centroid_and_layer_equivalence() -> None:
    """Scalar inertia/centroid and symmetric AABB assign_layers must match references."""
    rng = random.Random(42)
    adapter = OrigamiAdapter()

    for idx in range(25):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(
                fold_count=rng.choice([3, 4, 5, 6]),
                taper_ratio=rng.uniform(0.3, 0.9),
                nose_length_ratio=rng.uniform(0.15, 0.45),
                nose_ballast_g=rng.uniform(0.0, 1.5),
            ),
            keel=ParametricKeelSpec(
                keel_depth_ratio=rng.uniform(0.05, 0.25),
                has_lock_fold=rng.choice([True, False]),
                keel_layers=rng.choice([2, 4, 6]),
                crease_offset_u=rng.uniform(0.48, 0.52),
            ),
            wing=ParametricWingSpec(
                wingspan_ratio=rng.uniform(0.4, 0.95),
                dihedral_deg=rng.uniform(-10.0, 25.0),
                elevon_left_deg=rng.uniform(-15.0, 15.0),
                elevon_right_deg=rng.uniform(-15.0, 15.0),
                winglet_angle_deg=rng.uniform(0.0, 85.0),
                has_winglet=rng.choice([True, False]),
            ),
            paper_gsm=rng.choice([80.0, 100.0, 120.0]),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss404-{idx}")
        assert cand.geometry is not None
        geom_obj = cand._folded_cache[1]  # type: ignore[attr-defined]

        # 1. Inertia tensor equivalence
        diag_act, prod_act = _compute_mesh_inertia_tensor(
            geom_obj.faces, cand.geometry.mass_kg, cand.geometry.cg_m
        )
        diag_ref, prod_ref = _reference_inertia_numpy(
            geom_obj.faces, cand.geometry.mass_kg, cand.geometry.cg_m
        )
        assert diag_act is not None and diag_ref is not None
        assert prod_act is not None and prod_ref is not None
        assert np.allclose(diag_act, diag_ref, rtol=1e-14, atol=1e-18)
        assert np.allclose(prod_act, prod_ref, rtol=1e-14, atol=1e-18)

        # 2. Area-weighted 3D centroid equivalence
        for face in geom_obj.faces:
            ctr_act, area_act = area_weighted_centroid_3d(face.poly3d)
            ctr_ref, area_ref = _reference_centroid_numpy(face.poly3d)
            assert np.allclose(ctr_act, ctr_ref, rtol=1e-14, atol=1e-14)
            assert np.isclose(area_act, area_ref, rtol=1e-14, atol=1e-15)

        # 3. assign_layers determinism & overlap symmetry sanity
        la1 = assign_layers(geom_obj.faces)
        la2 = assign_layers(geom_obj.faces)
        assert la1.index == la2.index
        assert la1.max_layers == la2.max_layers
        assert la1.has_cycle == la2.has_cycle
        assert la1.taco_tortilla_violations == la2.taco_tortilla_violations


def test_convex_overlap_symmetry_invariant() -> None:
    """_convex_overlap must be symmetric so upper-triangular evaluation is exact."""
    poly_a = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    poly_b = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    poly_c = [(2.0, 0.0), (3.0, 0.0), (3.0, 1.0), (2.0, 1.0)]
    assert _convex_overlap(poly_a, poly_b) is True
    assert _convex_overlap(poly_b, poly_a) is True
    assert _convex_overlap(poly_a, poly_c) is False
    assert _convex_overlap(poly_c, poly_a) is False
