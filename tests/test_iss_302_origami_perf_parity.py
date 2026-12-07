"""Regression & strict-parity tests for ISS-302: 3D AABB broad-phase, SAT, and scanline optimization."""

from __future__ import annotations

import math
import time

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    _compute_true_silhouette_area_m2,
    detect_strict_self_intersections,
)
from milcy.origami.domain import FoldedFace, _convex_overlap
from milcy.origami.genome import detect_penetrations


def _naive_silhouette_area_m2(faces: list[FoldedFace], cell_m: float = 1.5e-3) -> float:
    """Reference unprefiltered scanline area matching pre-ISS-302 arithmetic."""
    xs: list[float] = []
    zs: list[float] = []
    polys: list[list[tuple[float, float]]] = []
    for face in faces:
        if len(face.poly3d) < 3:
            continue
        p2 = [(float(pt[0]), float(pt[2])) for pt in face.poly3d]
        polys.append(p2)
        for px, pz in p2:
            xs.append(px)
            zs.append(pz)
    if not polys:
        return 0.0
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    nx = max(1, min(400, int(math.ceil((max_x - min_x) / cell_m))))
    nz = max(1, min(400, int(math.ceil((max_z - min_z) / cell_m))))
    dx = max((max_x - min_x) / nx, 1.0e-6)
    dz = max((max_z - min_z) / nz, 1.0e-6)
    covered_cells = 0
    for row in range(nz):
        z_line = min_z + (row + 0.5) * dz
        intervals: list[tuple[float, float]] = []
        for poly in polys:
            crossings: list[float] = []
            m = len(poly)
            for k in range(m):
                ax, az = poly[k]
                bx, bz = poly[(k + 1) % m]
                if (az <= z_line < bz) or (bz <= z_line < az):
                    t = (z_line - az) / (bz - az)
                    crossings.append(ax + t * (bx - ax))
            if len(crossings) >= 2:
                crossings.sort()
                for idx in range(0, len(crossings) - 1, 2):
                    intervals.append((crossings[idx], crossings[idx + 1]))
        if not intervals:
            continue
        intervals.sort()
        merged_lo, merged_hi = intervals[0]
        row_len = 0.0
        for lo, hi in intervals[1:]:
            if lo <= merged_hi:
                merged_hi = max(merged_hi, hi)
            else:
                row_len += max(0.0, merged_hi - merged_lo)
                merged_lo, merged_hi = lo, hi
        row_len += max(0.0, merged_hi - merged_lo)
        covered_cells += int(round(row_len / dx))
    return max(1.0e-5, covered_cells * dx * dz)


def test_iss302_convex_overlap_preserves_degenerate_and_sat_behavior() -> None:
    """Generator-free _convex_overlap must preserve degenerate-polygon True return and exact SAT."""
    sq_a = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    sq_b = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    sq_far = [(2.0, 0.0), (3.0, 0.0), (3.0, 1.0), (2.0, 1.0)]
    degen_a = [(0.5, 0.5), (0.5, 0.5), (0.5, 0.5)]
    degen_b = [(0.5, 0.5), (0.5, 0.5), (0.5, 0.5)]

    assert _convex_overlap(sq_a, sq_b) is True
    assert _convex_overlap(sq_b, sq_a) is True
    assert _convex_overlap(sq_a, sq_far) is False
    assert _convex_overlap(sq_far, sq_a) is False
    # Degenerate zero-edge polygons at the same point must retain legacy True behavior
    assert _convex_overlap(degen_a, degen_b) is True
    assert _convex_overlap([(0.0, 0.0), (1.0, 0.0)], sq_a) is False


def test_iss302_aabb_broadphase_zero_false_negatives_on_piercing_and_crossings() -> None:
    """3D AABB broad-phase (eps_box >= 1.6e-3) must never miss 3D piercing or coplanar '+' crossings."""
    n_y = (0.0, 1.0, 0.0)
    n_z = (0.0, 0.0, 1.0)
    # Orthogonal X-piercing pair
    f_horiz = FoldedFace(
        fid=1,
        poly3d=[(-0.02, 0.0, -0.02), (0.02, 0.0, -0.02), (0.02, 0.0, 0.02), (-0.02, 0.0, 0.02)],
        normal=n_y,
        front=n_y,
        level=0,
        group="a",
        role="a",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=1.6e-3,
    )
    f_vert = FoldedFace(
        fid=2,
        poly3d=[(-0.01, -0.02, 0.0), (0.01, -0.02, 0.0), (0.01, 0.02, 0.0), (-0.01, 0.02, 0.0)],
        normal=n_z,
        front=n_z,
        level=1,
        group="b",
        role="b",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=8.0e-4,
    )
    assert len(detect_penetrations([f_horiz, f_vert])) == 1
    assert len(detect_strict_self_intersections([f_horiz, f_vert])) == 1

    # Coplanar '+' edge-crossing pair (no vertex inside other polygon)
    f_bar1 = FoldedFace(
        fid=3,
        poly3d=[(-0.03, 0.0, -0.003), (0.03, 0.0, -0.003), (0.03, 0.0, 0.003), (-0.03, 0.0, 0.003)],
        normal=n_y,
        front=n_y,
        level=0,
        group="c",
        role="c",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=6.0e-4,
    )
    f_bar2 = FoldedFace(
        fid=4,
        poly3d=[(-0.005, 0.0, -0.03), (0.005, 0.0, -0.03), (0.005, 0.0, 0.03), (-0.005, 0.0, 0.03)],
        normal=n_y,
        front=n_y,
        level=1,
        group="d",
        role="d",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=6.0e-4,
    )
    assert len(detect_strict_self_intersections([f_bar1, f_bar2])) == 1


def test_iss302_compile_candidate_parity_and_scanline_exactness_across_configs() -> None:
    """compile_candidate and scanline silhouette area must match reference across fc=3..6, asym, winglet."""
    adapter = OrigamiAdapter(strict_pure_a4=False)
    configs = [
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, taper_ratio=0.62, nose_length_ratio=0.35, nose_ballast_g=0.0),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=1.2, elevon_right_deg=1.2),
        )
        for fc in (3, 4, 5, 6)
    ] + [
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.30, nose_ballast_g=1.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=0.52),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=5.0, elevon_left_deg=4.0, elevon_right_deg=1.0),
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.50, nose_length_ratio=0.25, nose_ballast_g=0.8),
            wing=ParametricWingSpec(wingspan_ratio=0.70, dihedral_deg=4.0, elevon_left_deg=0.0, elevon_right_deg=0.0, has_winglet=False),
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.78, dihedral_deg=3.5, elevon_left_deg=2.5, elevon_right_deg=2.5, has_winglet=True),
        ),
    ]

    t0 = time.perf_counter()
    for idx, cfg in enumerate(configs):
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss302-cfg-{idx}")
        if cfg.nose.fold_count <= 5:
            assert cand.metadata["tier0_valid"] is True
        else:
            assert cand.metadata["tier0_valid"] is False and any("Gallivan" in r for r in cand.metadata["tier0_reasons"])
        assert cand.geometry is not None
        assert cand.geometry.penetrations == 0
        assert cand.geometry.inertia_kg_m2 is not None
        folded = getattr(cand, "_folded_cache")[1]
        area_opt = _compute_true_silhouette_area_m2(folded.faces)
        area_ref = _naive_silhouette_area_m2(folded.faces)
        assert abs(area_opt - area_ref) <= 1.0e-15, f"cfg {idx}: scanline mismatch {area_opt} vs {area_ref}"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 2000.0, f"compile_candidate suite unexpectedly slow: {elapsed_ms:.1f} ms"


def test_iss302_slightly_tilted_plus_edge_crossing_not_rejected_by_plane_sep() -> None:
    """A 0.16-deg tilted '+' edge crossing (n_dot > 0.99, pj[0].y ~ +0.10mm) must be detected."""
    tilt_rad = math.radians(0.16)
    ny_t, nz_t = math.cos(tilt_rad), -math.sin(tilt_rad)
    n_y = (0.0, 1.0, 0.0)
    n_tilt = (0.0, ny_t, nz_t)
    dy_end = 0.036 * math.tan(tilt_rad)  # ~0.1005 mm (> 0.02 mm, < 0.15 mm stack_clear)

    f_flat = FoldedFace(
        fid=1,
        poly3d=[(-0.03, 0.0, -0.003), (0.03, 0.0, -0.003), (0.03, 0.0, 0.003), (-0.03, 0.0, 0.003)],
        normal=n_y,
        front=n_y,
        level=0,
        group="a",
        role="a",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=6.0e-4,
    )
    # Place pj[0] at the elevated +0.10mm end so single-vertex plane_sep would falsely reject
    f_tilted = FoldedFace(
        fid=2,
        poly3d=[
            (-0.005, dy_end, 0.036),
            (0.005, dy_end, 0.036),
            (0.005, -dy_end, -0.036),
            (-0.005, -dy_end, -0.036),
        ],
        normal=n_tilt,
        front=n_tilt,
        level=1,
        group="b",
        role="b",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=7.2e-4,
    )
    hits = detect_strict_self_intersections([f_flat, f_tilted])
    assert len(hits) == 1
    assert hits[0]["type"] == "edge_piercing_face"

    # When all vertices of pj lie strictly above pi's plane (+0.5 mm), no crossing exists
    f_separated = FoldedFace(
        fid=3,
        poly3d=[(x, y + 5.0e-4, z) for x, y, z in f_tilted.poly3d],
        normal=n_tilt,
        front=n_tilt,
        level=2,
        group="c",
        role="c",
        parent=None,
        centroid3d=(0.0, 5.0e-4, 0.0),
        area_m2=7.2e-4,
    )
    assert detect_strict_self_intersections([f_flat, f_separated]) == []
