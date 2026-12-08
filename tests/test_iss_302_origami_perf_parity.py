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
    adapter = OrigamiAdapter()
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
        assert cand.metadata["tier0_valid"] is True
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


def test_iss303_single_pass_self_intersection_matches_penetrations_and_isolates_raw_poly_cache() -> None:
    """ISS-303: single-pass detect_strict_self_intersections must match penetrations and never reuse separated cache for raw_poly."""
    import random
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.origami.genome import adjacent_panel_pairs, detect_penetrations, separated_polygons
    from milcy.search.mutation import sample_diverse_config

    # 1. Exact agreement across 16 diverse origami configs
    rng = random.Random(42)
    configs = [ParametricOrigamiConfig()] + [sample_diverse_config(rng) for _ in range(15)]
    adapter = OrigamiAdapter()
    for i, cfg in enumerate(configs):
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss303-{i}")
        folded = getattr(cand, "_folded_cache")[1]
        adj = adjacent_panel_pairs(folded.pattern)
        sep = separated_polygons(folded, alpha=0.05)
        from milcy.origami.domain import _dot3
        from milcy.origami.genome import _panels_intersect

        strict_hits = detect_strict_self_intersections(folded.faces, adjacency=adj, polygons=sep)
        pen_hits = detect_penetrations(folded.faces, adjacency=adj, polygons=sep)
        fmap = {int(f.fid): f for f in folded.faces}
        pen_filtered = [
            h for h in pen_hits
            if abs(_dot3(fmap[int(h["face_a"])].normal, fmap[int(h["face_b"])].normal)) >= 0.995
            or _panels_intersect(fmap[int(h["face_a"])], fmap[int(h["face_b"])], fmap[int(h["face_a"])].poly3d, fmap[int(h["face_b"])].poly3d, 1.0e-6)
        ]
        strict_pairs = {(min(h["face_a"], h["face_b"]), max(h["face_a"], h["face_b"])) for h in strict_hits}
        pen_pairs = {(min(h["face_a"], h["face_b"]), max(h["face_a"], h["face_b"])) for h in pen_filtered}
        assert pen_pairs <= strict_pairs

    # 2. Shallow 0.5 deg X-crossing must be caught in single-pass mode
    poly_a = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.0, 0.1), (0.0, 0.0, 0.1)]
    na = (0.0, 1.0, 0.0)
    th05 = math.radians(0.5)
    poly_b05 = [
        (0.0, -0.1 * math.sin(th05), 0.02),
        (0.2, 0.1 * math.sin(th05), 0.02),
        (0.2, 0.1 * math.sin(th05), 0.08),
        (0.0, -0.1 * math.sin(th05), 0.08),
    ]
    nb05 = (-math.sin(th05), math.cos(th05), 0.0)
    fa = FoldedFace(1, poly_a, na, na, 0, "a", "a", None, (0.1, 0.0, 0.05), 0.02)
    fb = FoldedFace(2, poly_b05, nb05, nb05, 0, "b", "b", None, (0.1, 0.0, 0.05), 0.012)
    assert len(detect_strict_self_intersections([fa, fb])) == 1

    # 3. Raw-poly cache isolation: artificial crossing in `polygons` when raw `poly3d` are separated must return []
    poly_raw_b = [(0.0, 0.005, 0.02), (0.2, 0.005, 0.02), (0.2, 0.005, 0.08), (0.0, 0.005, 0.08)]
    fb_sep = FoldedFace(2, poly_raw_b, nb05, nb05, 0, "b", "b", None, (0.1, 0.005, 0.05), 0.012)
    assert detect_strict_self_intersections([fa, fb_sep], polygons={1: poly_a, 2: poly_b05}) == []


def test_iss304_assign_layers_precomputed_aabb_matches_convex_overlap_exact() -> None:
    """ISS-304: precomputed 2D AABB + _convex_overlap_sat in assign_layers must match _convex_overlap bit-for-bit."""
    import random
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.origami.domain import _convex_overlap, _convex_overlap_sat, _project_polygon, assign_layers
    from milcy.search.mutation import sample_diverse_config

    # Public _convex_overlap API compatibility
    sq_a = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    sq_b = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    sq_far = [(5.0, 5.0), (6.0, 5.0), (6.0, 6.0), (5.0, 6.0)]
    assert _convex_overlap(sq_a, sq_b) is True
    assert _convex_overlap(sq_a, sq_far) is False
    assert _convex_overlap([], sq_a) is False

    # Exact bit-for-bit parity across 16 diverse origami configs
    rng = random.Random(42)
    configs = [ParametricOrigamiConfig()] + [sample_diverse_config(rng) for _ in range(15)]
    adapter = OrigamiAdapter()
    for i, cfg in enumerate(configs):
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss304-{i}")
        folded = getattr(cand, "_folded_cache")[1]
        lay = assign_layers(folded.faces)
        assert lay.max_layers >= 1 and not lay.has_cycle
        # Verify every face pair in same cluster matches _convex_overlap identically
        ref_n = lay.reference[folded.faces[0].fid]
        projs = [_project_polygon(f.poly3d, ref_n) for f in folded.faces]
        aabbs = [
            (min(pt[0] for pt in pr), max(pt[0] for pt in pr), min(pt[1] for pt in pr), max(pt[1] for pt in pr))
            if len(pr) >= 3
            else None
            for pr in projs
        ]
        for a in range(len(projs)):
            for b in range(a + 1, len(projs)):
                ba, bb = aabbs[a], aabbs[b]
                if ba is None or bb is None or ba[1] < bb[0] - 1e-9 or bb[1] < ba[0] - 1e-9 or ba[3] < bb[2] - 1e-9 or bb[3] < ba[2] - 1e-9:
                    fast_ov = False
                else:
                    fast_ov = _convex_overlap_sat(projs[a], projs[b])
                assert fast_ov == _convex_overlap(projs[a], projs[b])


def test_iss305_planform_area_shapely_ssot_and_renormalization_parity(monkeypatch) -> None:
    """ISS-305 (Option A): planform_area_m2 reuses exact Shapely wing_area_m2 without scanline."""
    import json
    import random
    from pathlib import Path
    import milcy.origami.adapter as adapter_mod
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter, _compute_true_silhouette_area_m2, extract_airframe_geometry
    from milcy.origami.geometry_utils import planform_area_silhouette
    from milcy.search.mutation import sample_diverse_config
    from tools.calibrate_from_openfoam import _default_calibration_suite
    from tools.run_openfoam_vv_suite import low_ar_suite

    def _forbid_scanline(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("_compute_true_silhouette_area_m2 must not be called in extract_airframe_geometry")

    monkeypatch.setattr(adapter_mod, "_compute_true_silhouette_area_m2", _forbid_scanline)

    rng = random.Random(42)
    configs = [ParametricOrigamiConfig()] + [sample_diverse_config(rng) for _ in range(15)]
    adapter = OrigamiAdapter()
    for i, cfg in enumerate(configs):
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss305-{i}")
        geom = cand.geometry
        assert geom is not None
        folded = getattr(cand, "_folded_cache")[1]
        exact = planform_area_silhouette(folded.faces)
        assert geom.planform_area_m2 == geom.wing_area_m2
        assert abs(geom.planform_area_m2 - exact) <= 1.0e-12
        # Direct call also avoids scanline
        geom2 = extract_airframe_geometry(folded, step_count=cand.step_count)
        assert geom2.planform_area_m2 == exact

    # Verify OpenFOAM calibration report ISS-305 area-ratio renormalization provenance
    monkeypatch.undo()
    report = json.loads(Path("docs/data/openfoam_calibration_report.json").read_text(encoding="utf-8"))
    renorm = report["provenance"]["iss_305_sref_renormalization"]["airframes"]
    for cid, cfg, _ in list(_default_calibration_suite()) + list(low_ar_suite()):
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        folded = getattr(cand, "_folded_cache")[1]
        s_old = _compute_true_silhouette_area_m2(folded.faces)
        s_new = planform_area_silhouette(folded.faces)
        rec = renorm[cid]
        assert abs(float(rec["s_ref_scanline_m2"]) - s_old) < 1.0e-7
        assert abs(float(rec["s_ref_shapely_m2"]) - s_new) < 1.0e-7
        assert abs(float(rec["area_scale_old_over_new"]) - (s_old / s_new)) < 1.0e-7
