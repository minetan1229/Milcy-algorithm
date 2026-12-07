"""OrigamiAdapter: Lossless conversion to OrigamiGenome and strict Tier 0 filter.
Navigation Guide:
  - Entry point: OrigamiAdapter.compile_candidate() -> AircraftCandidate (3D faces + AirframeGeometry)
  - Tier 0 gate: validate_tier0() (strict 3D self-intersection, grip clearance, foldability, silhouette area)
  - Mass/inertia: _compute_mesh_inertia_tensor() (full 3x3 inertia tensor + nose ballast)
  - Called by: milcy/origami/mcts.py, milcy/search/engine.py, milcy/trim/nelder_mead.py, milcy/cli.py, tools/*
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import numpy as np
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from milcy.interfaces import (
    MAX_FOLD_STEPS,
    MIN_FOLD_STEPS,
    AircraftCandidate,
    AirframeGeometry,
    ParametricOrigamiConfig,
)
from milcy.origami.domain import FoldedFace, _dot3, _project_polygon, _sub3, Vec3
from milcy.origami.genome import (
    GripThresholds,
    OrigamiGenome,
    point_in_polygon3d,
    segments_cross,
    separated_polygons,
    adjacent_panel_pairs,
    detect_penetrations,
    evaluate_grip,
    fold_genome,
)
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    paper_thickness_m,
    validate_crease_pattern_physics,
)
from milcy.origami.layout import compute_origami_layout_params


def _segment_pierces_polygon_3d(
    p0: Vec3,
    p1: Vec3,
    polygon: Sequence[Vec3],
    normal: Vec3,
    eps: float = 1.0e-6,
) -> bool:
    """Return True if segment (p0, p1) strictly pierces the interior of planar polygon."""
    if len(polygon) < 3:
        return False
    origin = polygon[0]
    d0 = (
        normal[0] * (p0[0] - origin[0])
        + normal[1] * (p0[1] - origin[1])
        + normal[2] * (p0[2] - origin[2])
    )
    d1 = (
        normal[0] * (p1[0] - origin[0])
        + normal[1] * (p1[1] - origin[1])
        + normal[2] * (p1[2] - origin[2])
    )
    # Require the segment to cross the plane cleanly on both sides beyond single-ply clearance (0.5 mm)
    stack_clear = max(eps, 0.15e-3)
    if (d0 >= -stack_clear and d1 >= -stack_clear) or (d0 <= stack_clear and d1 <= stack_clear):
        return False
    denom = d0 - d1
    if abs(denom) <= 1.0e-12:
        return False
    t = d0 / denom
    if t <= 1.0e-4 or t >= 1.0 - 1.0e-4:
        return False
    hit_pt: Vec3 = (
        p0[0] + t * (p1[0] - p0[0]),
        p0[1] + t * (p1[1] - p0[1]),
        p0[2] + t * (p1[2] - p0[2]),
    )
    return point_in_polygon3d(hit_pt, polygon, normal, eps)


def detect_strict_self_intersections(
    faces: Sequence[FoldedFace],
    adjacency: Optional[Iterable[Tuple[int, int]]] = None,
    tolerance: float = 1.0e-6,
    polygons: Optional[Dict[int, List[Vec3]]] = None,
) -> List[Dict[str, Any]]:
    """Detect both vertex-containment and 3D edge-piercing-face (X-crossing) penetrations."""
    hits = detect_penetrations(
        faces,
        adjacency=adjacency,
        tolerance=tolerance,
        polygons=polygons,
    )
    if hits and polygons is not None:
        from milcy.origami.genome import _panels_intersect

        fmap_hit = {int(f.fid): f for f in faces}
        filtered_hits: List[Dict[str, Any]] = []
        for h in hits:
            fa_h = fmap_hit.get(int(h["face_a"]))
            fb_h = fmap_hit.get(int(h["face_b"]))
            if (
                fa_h is not None
                and fb_h is not None
                and abs(_dot3(fa_h.normal, fb_h.normal)) < 0.995
                and not _panels_intersect(fa_h, fb_h, fa_h.poly3d, fb_h.poly3d, tolerance)
            ):
                continue
            filtered_hits.append(h)
        hits = filtered_hits
    seen_pairs = {
        (min(int(h["face_a"]), int(h["face_b"])), max(int(h["face_a"]), int(h["face_b"])))
        for h in hits
    }
    adjacent = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in (adjacency or ())
    }

    count = len(faces)
    polys: List[Sequence[Tuple[float, float, float]]] = [
        (polygons.get(f.fid, f.poly3d) if polygons is not None else f.poly3d) for f in faces
    ]
    eps_box = max(float(tolerance), 1.6e-3)
    aabbs: List[Optional[Tuple[float, float, float, float, float, float]]] = [None] * count
    for idx, pts in enumerate(polys):
        if len(pts) < 3:
            continue
        x0 = x1 = pts[0][0]
        y0 = y1 = pts[0][1]
        z0 = z1 = pts[0][2]
        for k in range(1, len(pts)):
            px, py, pz = pts[k]
            if px < x0:
                x0 = px
            elif px > x1:
                x1 = px
            if py < y0:
                y0 = py
            elif py > y1:
                y1 = py
            if pz < z0:
                z0 = pz
            elif pz > z1:
                z1 = pz
        aabbs[idx] = (x0 - eps_box, x1 + eps_box, y0 - eps_box, y1 + eps_box, z0 - eps_box, z1 + eps_box)

    for i in range(count):
        bi = aabbs[i]
        if bi is None:
            continue
        fi = faces[i]
        pi = polys[i]
        raw_pi = fi.poly3d
        ix0, ix1, iy0, iy1, iz0, iz1 = bi
        fid_i = fi.fid
        for j in range(i + 1, count):
            bj = aabbs[j]
            if bj is None:
                continue
            if ix1 < bj[0] or bj[1] < ix0 or iy1 < bj[2] or bj[3] < iy0 or iz1 < bj[4] or bj[5] < iz0:
                continue
            fj = faces[j]
            fid_j = fj.fid
            pair_key = (fid_i, fid_j) if fid_i < fid_j else (fid_j, fid_i)
            if pair_key in adjacent or pair_key in seen_pairs:
                continue
            pj = polys[j]

            # [PERF-06] Cache signed vertex-to-plane distances per pair to skip non-crossing pairs in O(V)
            stack_clear = max(float(tolerance), 0.15e-3)
            nx_j, ny_j, nz_j = fj.normal
            q0x, q0y, q0z = pj[0]
            di_list = [(pt[0] - q0x) * nx_j + (pt[1] - q0y) * ny_j + (pt[2] - q0z) * nz_j for pt in pi]
            nx_i, ny_i, nz_i = fi.normal
            p0x, p0y, p0z = pi[0]
            dj_list = [(pt[0] - p0x) * nx_i + (pt[1] - p0y) * ny_i + (pt[2] - p0z) * nz_i for pt in pj]
            pierced = False
            if min(di_list) < -stack_clear and max(di_list) > stack_clear:
                ni = len(pi)
                for k in range(ni):
                    d0, d1 = di_list[k], di_list[(k + 1) % ni]
                    if (d0 >= -stack_clear and d1 >= -stack_clear) or (d0 <= stack_clear and d1 <= stack_clear):
                        continue
                    if _segment_pierces_polygon_3d(pi[k], pi[(k + 1) % ni], pj, fj.normal, tolerance):
                        pierced = True
                        break
            if not pierced and min(dj_list) < -stack_clear and max(dj_list) > stack_clear:
                nj = len(pj)
                for k in range(nj):
                    d0, d1 = dj_list[k], dj_list[(k + 1) % nj]
                    if (d0 >= -stack_clear and d1 >= -stack_clear) or (d0 <= stack_clear and d1 <= stack_clear):
                        continue
                    if _segment_pierces_polygon_3d(pj[k], pj[(k + 1) % nj], pi, fi.normal, tolerance):
                        pierced = True
                        break
            # Exclude artificial layer-separation hinge crossings when unseparated poly3d do not pierce
            if pierced and polygons is not None:
                raw_pj = list(fj.poly3d)
                raw_pierced = any(
                    _segment_pierces_polygon_3d(raw_pi[k], raw_pi[(k + 1) % len(raw_pi)], raw_pj, fj.normal, tolerance)
                    for k in range(len(raw_pi))
                ) or any(
                    _segment_pierces_polygon_3d(raw_pj[k], raw_pj[(k + 1) % len(raw_pj)], raw_pi, fi.normal, tolerance)
                    for k in range(len(raw_pj))
                )
                pierced = raw_pierced
            if not pierced:
                n_dot = abs(
                    fi.normal[0] * fj.normal[0]
                    + fi.normal[1] * fj.normal[1]
                    + fi.normal[2] * fj.normal[2]
                )
                if n_dot > 0.99:
                    edge_eps = max(float(tolerance), 1.0e-5)
                    # Reject only when all vertices of pj lie strictly on one side of pi's plane (reuse dj_list)
                    sep_thresh = edge_eps + 1.0e-5
                    if min(dj_list) > sep_thresh or max(dj_list) < -sep_thresh:
                        continue
                    # Detect coplanar '+' edge-edge crossings where no vertex lies inside the other polygon
                    for ki in range(len(pi)):
                        a0, a1 = pi[ki], pi[(ki + 1) % len(pi)]
                        for kj in range(len(pj)):
                            if segments_cross(a0, a1, pj[kj], pj[(kj + 1) % len(pj)], edge_eps):
                                pierced = True
                                break
                        if pierced:
                            break
                    # Exclude artificial V-keel inward layer-separation collisions when unseparated poly3d do not cross
                    if pierced and polygons is not None:
                        raw_pj = fj.poly3d
                        raw_cross = any(
                            segments_cross(
                                raw_pi[ki],
                                raw_pi[(ki + 1) % len(raw_pi)],
                                raw_pj[kj],
                                raw_pj[(kj + 1) % len(raw_pj)],
                                edge_eps,
                            )
                            for ki in range(len(raw_pi))
                            for kj in range(len(raw_pj))
                        )
                        if not raw_cross:
                            raw_cross = any(
                                _segment_pierces_polygon_3d(raw_pi[k], raw_pi[(k + 1) % len(raw_pi)], raw_pj, fj.normal, tolerance)
                                for k in range(len(raw_pi))
                            ) or any(
                                _segment_pierces_polygon_3d(raw_pj[k], raw_pj[(k + 1) % len(raw_pj)], raw_pi, fi.normal, tolerance)
                                for k in range(len(raw_pj))
                            )
                        pierced = raw_cross

            if pierced:
                seen_pairs.add(pair_key)
                hits.append(
                    {
                        "face_a": int(fi.fid),
                        "face_b": int(fj.fid),
                        "group_a": fi.group,
                        "group_b": fj.group,
                        "type": "edge_piercing_face",
                    }
                )
    return hits


def _compute_true_silhouette_area_m2(
    faces: Sequence[FoldedFace],
    cell_m: float = 1.5e-3,
) -> float:
    """Compute non-overlapping horizontal (x-z) silhouette planform area via scanline."""
    if not faces:
        return 0.0
    min_x = math.inf
    max_x = -math.inf
    min_z = math.inf
    max_z = -math.inf
    # Precompute z-bounds and non-horizontal edges per polygon; keep exact mul/div order for bit parity.
    poly_edges: List[Tuple[float, float, List[Tuple[float, float, float, float]]]] = []
    for face in faces:
        poly3 = face.poly3d
        m = len(poly3)
        if m < 3:
            continue
        p2 = [(float(pt[0]), float(pt[2])) for pt in poly3]
        pz0 = pz1 = p2[0][1]
        for px, pz in p2:
            if px < min_x:
                min_x = px
            if px > max_x:
                max_x = px
            if pz < pz0:
                pz0 = pz
            elif pz > pz1:
                pz1 = pz
        if pz0 < min_z:
            min_z = pz0
        if pz1 > max_z:
            max_z = pz1
        edges: List[Tuple[float, float, float, float]] = []
        for k in range(m):
            ax, az = p2[k]
            bx, bz = p2[(k + 1) % m]
            if az != bz:
                edges.append((ax, az, bx, bz))
        if edges:
            poly_edges.append((pz0, pz1, edges))

    if not poly_edges:
        return 0.0

    nx = max(1, min(400, int(math.ceil((max_x - min_x) / cell_m))))
    nz = max(1, min(400, int(math.ceil((max_z - min_z) / cell_m))))
    dx = max((max_x - min_x) / nx, 1.0e-6)
    dz = max((max_z - min_z) / nz, 1.0e-6)

    covered_cells = 0
    for row in range(nz):
        z_line = min_z + (row + 0.5) * dz
        intervals: List[Tuple[float, float]] = []
        for pz0, pz1, edges in poly_edges:
            if z_line < pz0 or z_line >= pz1:
                continue
            crossings: List[float] = []
            for ax, az, bx, bz in edges:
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


def _compute_mesh_inertia_tensor(
    faces: Sequence[Any],
    mass_kg: float,
    cg_m: Tuple[float, float, float],
) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]]]:
    """Compute full 3x3 inertia tensor (diag=(Ixx,Iyy,Izz), products=(Ixy,Ixz,Iyz)) about cg_m.

    Follows the standard symmetric inertia tensor convention:
        I_ii = int (r^2 - x_i^2) dm,   I_ij = -int (x_i * x_j) dm  (i != j).
    """
    if not faces or mass_kg <= 0.0:
        return None, None
    cg = np.asarray(cg_m, dtype=float)
    tri_areas: List[float] = []
    tri_m2: List[Tuple[float, float, float, float, float, float]] = []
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
            e1x, e1y, e1z = float(v1[0] - v0[0]), float(v1[1] - v0[1]), float(v1[2] - v0[2])
            e2x, e2y, e2z = float(v2[0] - v0[0]), float(v2[1] - v0[1]), float(v2[2] - v0[2])
            cx_a = e1y * e2z - e1z * e2y
            cy_a = e1z * e2x - e1x * e2z
            cz_a = e1x * e2y - e1y * e2x
            area = 0.5 * math.sqrt(cx_a * cx_a + cy_a * cy_a + cz_a * cz_a)
            if area <= 1.0e-12:
                continue
            # Exact second moments of a uniform triangle about cg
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
    ixx = iyy = izz = 0.0
    ixy = ixz = iyz = 0.0
    for area, (xx, yy, zz, xy, xz, yz) in zip(tri_areas, tri_m2):
        mk = mass_kg * (area / total_area)
        ixx += mk * (yy + zz)
        iyy += mk * (xx + zz)
        izz += mk * (xx + yy)
        ixy -= mk * xy
        ixz -= mk * xz
        iyz -= mk * yz
    return (max(ixx, 1.0e-7), max(iyy, 1.0e-7), max(izz, 1.0e-7)), (float(ixy), float(ixz), float(iyz))


def _compute_mesh_inertia_diag(
    faces: Sequence[Any],
    mass_kg: float,
    cg_m: Tuple[float, float, float],
) -> Optional[Tuple[float, float, float]]:
    """Compute diagonal inertia (Ixx, Iyy, Izz) about cg_m from folded 3D triangles."""
    diag, _ = _compute_mesh_inertia_tensor(faces, mass_kg, cg_m)
    return diag


_TIER0_LAYER_ALPHA: float = 0.30


def detect_hinge_layer_penetrations(
    pattern: Any,
    faces: Sequence[FoldedFace],
    layers: Any,
) -> List[Dict[str, Any]]:
    """O(|E_links| * F_coplanar) topological hinge-layer penetration check (Justin / Bern-Hayes).

    For each flat-fold hinge link between coplanar faces (A, B) with layer indices
    L(A) and L(B), verifies that no third coplanar face C with min(L(A), L(B)) < L(C) < max(L(A), L(B))
    contains the hinge midpoint strictly in its projected 2D interior.
    """
    if pattern is None or layers is None or not faces:
        return []
    pfaces = list(pattern.faces) if hasattr(pattern, "faces") else []
    if not pfaces:
        return []
    fmap = {f.fid: f for f in faces}
    l_index: Dict[int, int] = getattr(layers, "index", {})
    l_ref: Dict[int, Tuple[float, float, float]] = getattr(layers, "reference", {})

    # Pre-cache projected 2D polygons and AABBs per (fid, ref) on demand
    proj_cache: Dict[Tuple[int, Tuple[float, float, float]], Tuple[List[Tuple[float, float]], float, float, float, float]] = {}

    def _get_proj(face: FoldedFace, ref: Tuple[float, float, float]) -> Tuple[List[Tuple[float, float]], float, float, float, float]:
        key = (face.fid, ref)
        cached = proj_cache.get(key)
        if cached is not None:
            return cached
        poly2 = _project_polygon(face.poly3d, ref)
        xs = [p[0] for p in poly2]
        ys = [p[1] for p in poly2]
        res = (poly2, min(xs), max(xs), min(ys), max(ys))
        proj_cache[key] = res
        return res

    hits: List[Dict[str, Any]] = []
    seen_edges: set[Tuple[int, int, str]] = set()
    hinge_records: List[Tuple[FoldedFace, FoldedFace, Tuple[float, float, float], int, int, Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float], Tuple[float, float], float, Tuple[float, float]]] = []
    for pf in pfaces:
        fa = fmap.get(pf.fid)
        if fa is None or not fa.poly3d or not pf.poly3d:
            continue
        la_idx = l_index.get(fa.fid)
        ref_a = l_ref.get(fa.fid)
        if la_idx is None or ref_a is None:
            continue
        dy = fa.poly3d[0][1] - pf.poly3d[0][1]
        for lk in getattr(pf, "links", ()):
            nb_fid = int(getattr(lk, "neighbour_fid", -1))
            fb = fmap.get(nb_fid)
            if fb is None:
                continue
            edge_key = (min(fa.fid, fb.fid), max(fa.fid, fb.fid), str(getattr(lk, "key", "")))
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            if abs(_dot3(fa.normal, fb.normal)) < 0.9999:
                continue
            lb_idx = l_index.get(fb.fid)
            if lb_idx is None:
                continue
            lo_l, hi_l = (la_idx, lb_idx) if la_idx < lb_idx else (lb_idx, la_idx)
            if hi_l - lo_l <= 1:
                continue
            a_pt, b_pt = lk.a, lk.b
            if math.sqrt((b_pt[0] - a_pt[0]) ** 2 + (b_pt[1] - a_pt[1]) ** 2 + (b_pt[2] - a_pt[2]) ** 2) <= 5.0e-4:
                continue
            # Exact 2D hinge-segment clipping against coplanar intermediate faces (Justin / Bern-Hayes Cond. 1)
            ha_3d = (a_pt[0], a_pt[1] + dy, a_pt[2])
            hb_3d = (b_pt[0], b_pt[1] + dy, b_pt[2])
            h2_a, h2_b = _project_polygon([ha_3d, hb_3d], ref_a)
            hx, hy = h2_b[0] - h2_a[0], h2_b[1] - h2_a[1]
            h_len = math.hypot(hx, hy)
            if h_len <= 1.0e-5:
                continue
            # Record flat-fold hinge for Condition 2 (interleaved/crossed hinges on same side)
            ca_2d, cb_2d = _project_polygon([fa.centroid3d, fb.centroid3d], ref_a)
            sa_cross = hx * (ca_2d[1] - h2_a[1]) - hy * (ca_2d[0] - h2_a[0])
            sb_cross = hx * (cb_2d[1] - h2_a[1]) - hy * (cb_2d[0] - h2_a[0])
            if sa_cross * sb_cross > 1.0e-14:
                side_sgn = 1.0 if sa_cross > 0.0 else -1.0
                nx_s, ny_s = (-hy / h_len) * side_sgn, (hx / h_len) * side_sgn
                hinge_records.append((fa, fb, ref_a, lo_l, hi_l, ha_3d, hb_3d, h2_a, h2_b, h_len, (nx_s, ny_s)))
            hx0, hx1 = min(h2_a[0], h2_b[0]), max(h2_a[0], h2_b[0])
            hy0, hy1 = min(h2_a[1], h2_b[1]), max(h2_a[1], h2_b[1])
            for fc in faces:
                if fc.fid == fa.fid or fc.fid == fb.fid:
                    continue
                lc_idx = l_index.get(fc.fid)
                if lc_idx is None or not (lo_l < lc_idx < hi_l):
                    continue
                if abs(_dot3(fc.normal, fa.normal)) < 0.9999:
                    continue
                if abs(_dot3(_sub3(fc.centroid3d, fa.centroid3d), fa.normal)) > 1.0e-4:
                    continue
                poly_c, x0, x1, y0, y1 = _get_proj(fc, ref_a)
                if hx1 < x0 - 1.0e-4 or hx0 > x1 + 1.0e-4 or hy1 < y0 - 1.0e-4 or hy0 > y1 + 1.0e-4:
                    continue
                m_c = len(poly_c)
                ts = [0.0, 1.0]
                for k in range(m_c):
                    ax, ay = poly_c[k]
                    bx, by = poly_c[(k + 1) % m_c]
                    ex, ey = bx - ax, by - ay
                    denom = hx * ey - hy * ex
                    if abs(denom) > 1.0e-12:
                        dx_e, dy_e = ax - h2_a[0], ay - h2_a[1]
                        t_h = (dx_e * ey - dy_e * ex) / denom
                        u_e = (dx_e * hy - dy_e * hx) / denom
                        if 0.0 < t_h < 1.0 and -1.0e-6 <= u_e <= 1.0 + 1.0e-6:
                            ts.append(t_h)
                ts.sort()
                inside_len = 0.0
                for ti in range(len(ts) - 1):
                    dt = ts[ti + 1] - ts[ti]
                    if dt * h_len <= 1.0e-5:
                        continue
                    tm = 0.5 * (ts[ti] + ts[ti + 1])
                    mx, my = h2_a[0] + tm * hx, h2_a[1] + tm * hy
                    inside = False
                    on_edge = False
                    for k in range(m_c):
                        ax, ay = poly_c[k]
                        bx, by = poly_c[(k + 1) % m_c]
                        ex, ey = bx - ax, by - ay
                        l2 = ex * ex + ey * ey
                        if l2 > 1.0e-18:
                            t_p = max(0.0, min(1.0, ((mx - ax) * ex + (my - ay) * ey) / l2))
                            if math.hypot(mx - (ax + t_p * ex), my - (ay + t_p * ey)) < 1.0e-4:
                                on_edge = True
                                break
                        if (ay > my) != (by > my) and mx < ax + (my - ay) * (bx - ax) / (by - ay):
                            inside = not inside
                    if inside and not on_edge:
                        inside_len += dt * h_len
                if inside_len > 1.0e-5:
                    hits.append(
                        {
                            "face_a": int(fa.fid),
                            "face_b": int(fb.fid),
                            "pierced_face": int(fc.fid),
                            "group_a": fa.group,
                            "group_b": fb.group,
                            "pierced_group": fc.group,
                            "type": "hinge_layer_penetration",
                        }
                    )

    # Justin / Bern-Hayes Condition 2: collinear same-side interleaved hinges
    for i in range(len(hinge_records)):
        fa1, fb1, ref1, lo1, hi1, _a1_3, _b1_3, p0, p1, len1, nside1 = hinge_records[i]
        dx1, dy1 = (p1[0] - p0[0]) / len1, (p1[1] - p0[1]) / len1
        for j in range(i + 1, len(hinge_records)):
            fa2, fb2, ref2, lo2, hi2, a2_3, b2_3, q0, q1, len2, nside2 = hinge_records[j]
            if not ((lo1 < lo2 < hi1 < hi2) or (lo2 < lo1 < hi2 < hi1)):
                continue
            if {fa1.fid, fb1.fid} & {fa2.fid, fb2.fid}:
                continue
            if abs(_dot3(fa1.normal, fa2.normal)) < 0.9999:
                continue
            if abs(_dot3(_sub3(fa2.centroid3d, fa1.centroid3d), fa1.normal)) > 1.0e-4:
                continue
            if ref2 != ref1:
                q0, q1, c2_1 = _project_polygon([a2_3, b2_3, fa2.centroid3d], ref1)
                len2 = math.hypot(q1[0] - q0[0], q1[1] - q0[1])
                if len2 <= 1.0e-5:
                    continue
                s2c = (q1[0] - q0[0]) * (c2_1[1] - q0[1]) - (q1[1] - q0[1]) * (c2_1[0] - q0[0])
                sgn2 = 1.0 if s2c > 0.0 else -1.0
                nside2 = (-(q1[1] - q0[1]) / len2 * sgn2, (q1[0] - q0[0]) / len2 * sgn2)
            dx2, dy2 = (q1[0] - q0[0]) / len2, (q1[1] - q0[1]) / len2
            if abs(dx1 * dy2 - dy1 * dx2) > 1.0e-3:
                continue
            if abs((q0[0] - p0[0]) * (-dy1) + (q0[1] - p0[1]) * dx1) > 1.0e-4:
                continue
            if nside1[0] * nside2[0] + nside1[1] * nside2[1] <= 0.5:
                continue
            s0 = (q0[0] - p0[0]) * dx1 + (q0[1] - p0[1]) * dy1
            s1 = (q1[0] - p0[0]) * dx1 + (q1[1] - p0[1]) * dy1
            ov = min(len1, max(s0, s1)) - max(0.0, min(s0, s1))
            if ov > 1.0e-5:
                hits.append(
                    {
                        "face_a": int(fa1.fid),
                        "face_b": int(fb1.fid),
                        "face_c": int(fa2.fid),
                        "face_d": int(fb2.fid),
                        "group_a": fa1.group,
                        "group_b": fb1.group,
                        "group_c": fa2.group,
                        "group_d": fb2.group,
                        "type": "hinge_crossing_penetration",
                    }
                )
    return hits


def check_uncut_continuity(pattern: Any, adjacency: Optional[Sequence[Tuple[int, int]]] = None, max_gap_m: float = 1.0e-3, direct_link_max_gap_m: float = 2.0e-4, allow_elevon_slit: bool = False) -> Tuple[bool, float, List[Tuple[str, str, float, float]]]:
    """O(|E_links|) 3D seam continuity check along shared flat-sheet edges."""
    faces = list(pattern.faces) if hasattr(pattern, "faces") else list(pattern)
    if len(faces) < 2:
        return True, 0.0, []
    by_id = {f.fid: idx for idx, f in enumerate(faces)}
    adj_pairs = list(adjacency) if adjacency is not None else adjacent_panel_pairs(pattern)
    direct = {(min(f.fid, lk.neighbour_fid), max(f.fid, lk.neighbour_fid)) for f in faces for lk in getattr(f, "links", ()) if lk.neighbour_fid >= 0}
    face_edges: List[List[Tuple[float, float, float, float, float, float, float]]] = []
    for f in faces:
        poly, r, t = getattr(f, "poly3d", ()), getattr(f, "rot", None), getattr(f, "trans", None)
        if len(poly) < 2 or r is None or t is None:
            face_edges.append([])
            continue
        pts = [(r[0][0]*(p[0]-t[0])+r[1][0]*(p[1]-t[1])+r[2][0]*(p[2]-t[2]), r[0][2]*(p[0]-t[0])+r[1][2]*(p[1]-t[1])+r[2][2]*(p[2]-t[2])) for p in poly]
        face_edges.append([(pts[k][0], pts[k][1], pts[(k+1)%len(pts)][0], pts[(k+1)%len(pts)][1], (pts[(k+1)%len(pts)][0]-pts[k][0])/la, (pts[(k+1)%len(pts)][1]-pts[k][1])/la, la) for k in range(len(pts)) if (la := math.hypot(pts[(k+1)%len(pts)][0]-pts[k][0], pts[(k+1)%len(pts)][1]-pts[k][1])) > 1.0e-6])
    worst_gap, viols = 0.0, []
    for fid_i, fid_j in adj_pairs:
        i, j = by_id.get(fid_i), by_id.get(fid_j)
        if i is None or j is None:
            continue
        fi, fj = faces[i], faces[j]
        gi, gj = str(getattr(fi, "group", "")), str(getattr(fj, "group", ""))
        is_dir = (min(fid_i, fid_j), max(fid_i, fid_j)) in direct
        ri, ti, rj, tj, thresh = fi.rot, fi.trans, fj.rot, fj.trans, (direct_link_max_gap_m if is_dir else max_gap_m)
        for a0x, a0z, _, _, dx, dz, la in face_edges[i]:
            for b0x, b0z, b1x, b1z, _, _, _ in face_edges[j]:
                if abs(dx*(b0z-a0z)-dz*(b0x-a0x)) > 1.0e-5 or abs(dx*(b1z-a0z)-dz*(b1x-a0x)) > 1.0e-5:
                    continue
                t0, t1 = dx*(b0x-a0x)+dz*(b0z-a0z), dx*(b1x-a0x)+dz*(b1z-a0z)
                lo, hi = max(0.0, min(t0, t1)), min(la, max(t0, t1))
                if hi - lo <= 5.0e-4:
                    continue
                pm = max(math.sqrt(sum(((ri[c][0]*(a0x+s*dx)+ri[c][2]*(a0z+s*dz)+ti[c])-(rj[c][0]*(a0x+s*dx)+rj[c][2]*(a0z+s*dz)+tj[c]))**2 for c in (0, 1, 2))) for s in (lo, hi))
                worst_gap = max(worst_gap, pm)
                if pm > thresh:
                    viols.append((gi, gj, (hi - lo) * 1000.0, pm * 1000.0))
    return (len(viols) == 0), worst_gap, viols


def extract_airframe_geometry(
    geometry_obj: Any,
    step_count: int = 20,
    default_mass_kg: float = 0.005,
    thickness_limit_ok: bool = True,
    flat_foldable_ok: bool = True,
) -> AirframeGeometry:
    """Extract physical dimensions, true silhouette planform, and penetration counts."""
    if geometry_obj is None:
        return AirframeGeometry(
            mass_kg=default_mass_kg,
            wing_area_m2=0.015,
            wingspan_m=0.18,
            chord_m=0.12,
            aspect_ratio=2.16,
            cg_m=(0.08, 0.0, 0.005),
            keel_height_m=0.0,
            keel_length_m=0.0,
            keel_layers=0,
            step_count=step_count,
            planform_area_m2=0.015,
            planform_aspect_ratio=2.16,
            penetrations=999,
            fold_valid=False,
            thickness_limit_ok=thickness_limit_ok,
            flat_foldable_ok=flat_foldable_ok,
            nose_tip_x_m=0.1485,
        )

    if hasattr(geometry_obj, "mass_kg"):
        mass = float(getattr(geometry_obj, "mass_kg", default_mass_kg))
        wing_area = float(getattr(geometry_obj, "wing_area_m2", 0.015))
        span = float(getattr(geometry_obj, "span_m", 0.18))
        chord = float(getattr(geometry_obj, "chord_m", 0.12))
        cg = getattr(geometry_obj, "cg", (0.08, 0.0, 0.005))
        cg_tuple = (float(cg[0]), float(cg[1]), float(cg[2]))
    elif isinstance(geometry_obj, dict):
        mass = float(geometry_obj.get("mass_kg", default_mass_kg))
        wing_area = float(geometry_obj.get("wing_area_m2", 0.015))
        span = float(geometry_obj.get("span_m", 0.18))
        chord = float(geometry_obj.get("chord_m", 0.12))
        cg = geometry_obj.get("cg", [0.08, 0.0, 0.005])
        cg_tuple = (float(cg[0]), float(cg[1]), float(cg[2]))
    else:
        raise ValueError(f"Unexpected geometry_obj type: {type(geometry_obj)}")

    nose_tip_x = 0.1485
    penetrations_count = 0
    planform_area = max(1.0e-5, float(getattr(geometry_obj, "planform_area_m2", 0.0)))
    fold_valid = True
    keel_height = 0.0
    keel_length = 0.0
    keel_layers = 0
    inertia_diag: Optional[Tuple[float, float, float]] = None
    inertia_products: Optional[Tuple[float, float, float]] = None

    if hasattr(geometry_obj, "faces") and hasattr(geometry_obj, "pattern"):
        faces = geometry_obj.faces
        if faces:
            nose_tip_x = max(float(pt[0]) for f in faces for pt in f.poly3d)
            planform_area = _compute_true_silhouette_area_m2(faces)
            wing_area = planform_area
            inertia_diag, inertia_products = _compute_mesh_inertia_tensor(faces, mass, cg_tuple)
            adj = adjacent_panel_pairs(geometry_obj.pattern)
            sep_polys = separated_polygons(geometry_obj, alpha=_TIER0_LAYER_ALPHA)
            strict_hits = detect_strict_self_intersections(faces, adjacency=adj, polygons=sep_polys)
            layers_info = getattr(geometry_obj, "layers", None)
            hinge_hits = detect_hinge_layer_penetrations(geometry_obj.pattern, faces, layers_info)
            if hinge_hits:
                strict_hits = list(strict_hits) + hinge_hits
                fold_valid = False
            penetrations_count = len(strict_hits)
            if layers_info is not None and bool(getattr(layers_info, "has_cycle", False)):
                fold_valid = False
            if not check_uncut_continuity(geometry_obj.pattern, adjacency=adj, allow_elevon_slit=False)[0]:
                fold_valid = False
            try:
                report = evaluate_grip(geometry_obj, penetrations=strict_hits)
                try:
                    setattr(geometry_obj, "_tier0_grip_report_cache", report)
                except Exception:
                    pass
                keel_height = float(report.grip_height_m)
                keel_length = float(report.grip_length_m)
                keel_layers = int(report.grip_layers)
            except Exception:
                keel_height = 0.0
                keel_length = 0.0
                keel_layers = 0
                fold_valid = False
        else:
            keel_height = 0.0
            keel_length = 0.0
            keel_layers = 0
            fold_valid = False

    if planform_area <= 1.0e-5:
        planform_area = max(1.0e-5, min(wing_area, span * chord * 0.65))
    planform_ar = (span * span) / planform_area
    aspect_ratio = planform_ar

    return AirframeGeometry(
        mass_kg=mass,
        wing_area_m2=wing_area,
        wingspan_m=span,
        chord_m=chord,
        aspect_ratio=aspect_ratio,
        cg_m=cg_tuple,
        keel_height_m=keel_height,
        keel_length_m=keel_length,
        keel_layers=keel_layers,
        step_count=step_count,
        planform_area_m2=planform_area,
        planform_aspect_ratio=planform_ar,
        penetrations=penetrations_count,
        fold_valid=fold_valid,
        thickness_limit_ok=thickness_limit_ok,
        flat_foldable_ok=flat_foldable_ok,
        nose_tip_x_m=nose_tip_x,
        inertia_kg_m2=inertia_diag,
        inertia_products_kg_m2=inertia_products,
    )



def _point_in_poly_2d(px: float, py: float, poly: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting 2D point-in-polygon test in the keel (x, y) longitudinal plane."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1.0e-30) + x1):
            inside = not inside
    return inside


def _count_vkeel_inner_overlap(faces: Sequence[FoldedFace]) -> int:
    """Count maximum simultaneously overlapping non-body keel faces at any (x, y) point."""
    polys: List[Tuple[float, float, float, float, float, float, List[Tuple[float, float]]]] = []
    for f in faces:
        if abs(f.normal[2]) <= 0.5 or abs(f.centroid3d[2]) > 0.015 or str(f.group).startswith("body"):
            continue
        pts = [(float(pt[0]), float(pt[1])) for pt in f.poly3d]
        if len(pts) < 3:
            continue
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        polys.append((min(xs), max(xs), min(ys), max(ys), sum(xs) / len(xs), sum(ys) / len(ys), pts))
    max_layers = 0
    for _x0, _x1, _y0, _y1, cx, cy, pts in polys:
        samples = [(cx, cy)] + [(vx + 0.05 * (cx - vx), vy + 0.05 * (cy - vy)) for vx, vy in pts]
        for px, py in samples:
            cnt = sum(1 for ax0, ax1, ay0, ay1, _, _, apts in polys if ax0 <= px <= ax1 and ay0 <= py <= ay1 and _point_in_poly_2d(px, py, apts))
            if cnt > max_layers:
                max_layers = cnt
    return max_layers


def check_vkeel_paper_stack_crush(
    config: ParametricOrigamiConfig,
    keel_height_m: float,
    faces: Sequence[FoldedFace],
) -> Tuple[bool, float, float, int, float]:
    """Check whether V-keel folded paper stack thickness exceeds wing-root opening width."""
    layout = compute_origami_layout_params(config)
    w_open_m = 2.0 * max(0.0, float(keel_height_m)) * math.sin(math.radians(layout.keel_beta * 0.5))
    n_keel_layers = _count_vkeel_inner_overlap(faces)
    stack_thickness_m = float(n_keel_layers) * paper_thickness_m(float(config.paper_gsm))
    ok = (n_keel_layers == 0) or (stack_thickness_m <= w_open_m)
    return ok, stack_thickness_m, w_open_m, n_keel_layers, float(layout.keel_beta)


def validate_tier0(
    candidate: AircraftCandidate,
    thresholds: Optional[GripThresholds] = None,
) -> Tuple[bool, List[str]]:
    """Validate aircraft candidate against strict Tier 0 geometric & physics filter."""
    reasons: List[str] = []
    if candidate.step_count < MIN_FOLD_STEPS:
        reasons.append(
            f"Step count {candidate.step_count} is below minimum requirement {MIN_FOLD_STEPS}"
        )
    if candidate.step_count > MAX_FOLD_STEPS:
        reasons.append(
            f"Step count {candidate.step_count} exceeds maximum allowable {MAX_FOLD_STEPS}"
        )

    cfg = getattr(candidate, "config", None)
    if cfg is None:
        reasons.append("Missing candidate.config")
    else:
        raw_gsm = getattr(cfg, "paper_gsm", None)
        if raw_gsm is None or isinstance(raw_gsm, bool):
            reasons.append(f"Invalid paper_gsm value: {raw_gsm!r}")
        else:
            try:
                gsm_f = float(raw_gsm)
            except (TypeError, ValueError):
                reasons.append(f"Invalid paper_gsm value: {raw_gsm!r}")
            else:
                if not math.isfinite(gsm_f) or not (75.0 <= gsm_f <= 85.0):
                    reasons.append(
                        f"paper_gsm={raw_gsm!r} violates standard A4 pure-paper range [75.0, 85.0] gsm"
                    )

        nose_cfg = getattr(cfg, "nose", None)
        raw_ballast = getattr(nose_cfg, "nose_ballast_g", 0.0) if nose_cfg is not None else 0.0
        if raw_ballast is None or isinstance(raw_ballast, bool):
            reasons.append(f"Invalid nose_ballast_g value: {raw_ballast!r}")
        else:
            try:
                ballast_f = float(raw_ballast)
            except (TypeError, ValueError):
                reasons.append(f"Invalid nose_ballast_g value: {raw_ballast!r}")
            else:
                if not math.isfinite(ballast_f) or abs(ballast_f) > 1.0e-9:
                    reasons.append(
                        f"External nose ballast is forbidden for pure A4 paper (nose_ballast_g={raw_ballast!r})"
                    )

        keel_cfg = getattr(cfg, "keel", None)
        wing_cfg = getattr(cfg, "wing", None)
        config_numerics = [
            ("grain_angle_deg", getattr(cfg, "grain_angle_deg", 0.0)),
            ("nose.fold_count", getattr(nose_cfg, "fold_count", 4) if nose_cfg is not None else 4),
            ("nose.taper_ratio", getattr(nose_cfg, "taper_ratio", 0.65) if nose_cfg is not None else 0.65),
            ("nose.nose_length_ratio", getattr(nose_cfg, "nose_length_ratio", 0.28) if nose_cfg is not None else 0.28),
            ("keel.keel_depth_ratio", getattr(keel_cfg, "keel_depth_ratio", 0.08) if keel_cfg is not None else 0.08),
            ("keel.keel_layers", getattr(keel_cfg, "keel_layers", 4) if keel_cfg is not None else 4),
            ("keel.crease_offset_u", getattr(keel_cfg, "crease_offset_u", 0.5) if keel_cfg is not None else 0.5),
            ("wing.wingspan_ratio", getattr(wing_cfg, "wingspan_ratio", 0.75) if wing_cfg is not None else 0.75),
            ("wing.dihedral_deg", getattr(wing_cfg, "dihedral_deg", 3.5) if wing_cfg is not None else 3.5),
            ("wing.elevon_left_deg", getattr(wing_cfg, "elevon_left_deg", 2.0) if wing_cfg is not None else 2.0),
            ("wing.elevon_right_deg", getattr(wing_cfg, "elevon_right_deg", 2.0) if wing_cfg is not None else 2.0),
            ("wing.winglet_angle_deg", getattr(wing_cfg, "winglet_angle_deg", 45.0) if wing_cfg is not None else 45.0),
        ]
        for cname, cval in config_numerics:
            if cval is None or isinstance(cval, bool):
                reasons.append(f"Invalid config.{cname} value: {cval!r}")
                continue
            try:
                cf = float(cval)
            except (TypeError, ValueError):
                reasons.append(f"Invalid config.{cname} value: {cval!r}")
                continue
            if not math.isfinite(cf):
                reasons.append(f"Non-finite config.{cname} value: {cval!r}")

    geom = candidate.geometry
    if geom is None:
        reasons.append("Airframe geometry has not been generated")
        return False, reasons

    if not geom.fold_valid:
        reasons.append("Folded solid marked invalid")

    active_thresh = thresholds or GripThresholds(
        min_grip_height_m=0.008,
        min_grip_length_m=0.030,
        min_grip_layers=2,
        max_penetrations=0,
    )

    def _invalid_nonneg(value: Any) -> bool:
        if value is None or isinstance(value, bool):
            return True
        try:
            f = float(value)
        except (TypeError, ValueError):
            return True
        if not math.isfinite(f) or f < 0.0:
            return True
        return False

    if _invalid_nonneg(geom.keel_height_m):
        reasons.append(
            f"Invalid keel height value: {geom.keel_height_m!r}"
        )
    if _invalid_nonneg(geom.keel_length_m):
        reasons.append(
            f"Invalid keel length value: {geom.keel_length_m!r}"
        )
    if _invalid_nonneg(geom.keel_layers):
        reasons.append(
            f"Invalid keel layers value: {geom.keel_layers!r}"
        )

    if not _invalid_nonneg(geom.keel_height_m) and geom.keel_height_m < active_thresh.min_grip_height_m:
        reasons.append(
            f"Keel height {geom.keel_height_m * 1000.0:.1f}mm < required {active_thresh.min_grip_height_m * 1000.0:.1f}mm"
        )
    if not _invalid_nonneg(geom.keel_length_m) and geom.keel_length_m < active_thresh.min_grip_length_m:
        reasons.append(
            f"Keel length {geom.keel_length_m * 1000.0:.1f}mm < required {active_thresh.min_grip_length_m * 1000.0:.1f}mm"
        )
    if not _invalid_nonneg(geom.keel_layers) and geom.keel_layers < active_thresh.min_grip_layers:
        reasons.append(
            f"Keel layers {geom.keel_layers} < required {active_thresh.min_grip_layers}"
        )
    pen_raw = getattr(geom, "penetrations", None)
    pen_count: Optional[int] = None
    pen_invalid = False
    if pen_raw is None or isinstance(pen_raw, bool):
        pen_invalid = True
    else:
        try:
            pen_f = float(pen_raw)
        except (TypeError, ValueError):
            pen_invalid = True
            pen_f = None
        if pen_f is not None:
            if not math.isfinite(pen_f) or pen_f < 0.0 or pen_f != int(pen_f):
                pen_invalid = True
            else:
                pen_count = int(pen_f)
    if pen_invalid:
        reasons.append(
            f"Invalid penetrations value: {pen_raw!r}"
        )
    elif pen_count is not None and pen_count > active_thresh.max_penetrations:
        reasons.append(
            f"Self-intersection detected: {pen_count} penetration(s) > max allowed {active_thresh.max_penetrations}"
        )
    if not bool(getattr(geom, "thickness_limit_ok", True)):
        reasons.append("Paper thickness bend-radius limit (Gallivan bound) exceeded")
    if not bool(getattr(geom, "flat_foldable_ok", True)):
        reasons.append("Flat-foldability theorem violation (Kawasaki/Maekawa)")

    try:
        dims = {
            "mass_kg": geom.mass_kg,
            "wing_area_m2": geom.wing_area_m2,
            "planform_area_m2": geom.planform_area_m2,
            "wingspan_m": geom.wingspan_m,
            "chord_m": geom.chord_m,
        }
        dims_ok = True
        for name, val in dims.items():
            if val is None or isinstance(val, bool):
                dims_ok = False
                reasons.append(f"Invalid {name} value: {val!r}")
                continue
            try:
                fv = float(val)
            except (TypeError, ValueError):
                dims_ok = False
                reasons.append(f"Invalid {name} value: {val!r}")
                continue
            if not math.isfinite(fv):
                dims_ok = False
                reasons.append(f"Non-finite {name} value: {val!r}")
        if dims_ok:
            mass_val = float(dims["mass_kg"])
            if not (mass_val > 0.0):
                reasons.append("Degenerate mass_kg (must be > 0)")
            elif not (0.0046 <= mass_val <= 0.0054):
                reasons.append(
                    f"Pure A4 mass violation: mass {mass_val * 1000.0:.3f} g outside [4.6, 5.4] g (75-85 gsm A4)"
                )
            if not (float(dims["wing_area_m2"]) > 0.0):
                reasons.append("Degenerate wing_area_m2 (must be > 0)")
            if not (float(dims["wingspan_m"]) > 0.0):
                reasons.append("Degenerate wingspan_m (must be > 0)")
            elif float(dims["wingspan_m"]) > 0.211:
                reasons.append(
                    f"Uncut A4 span violation: wingspan {float(dims['wingspan_m']) * 1000.0:.1f} mm exceeds 210 mm sheet width"
                )
            chord_val = float(dims["chord_m"])
            if not (chord_val > 0.0):
                reasons.append("Degenerate chord_m (must be > 0)")
            elif chord_val > 0.298:
                reasons.append(
                    f"Uncut A4 chord violation: chord {chord_val * 1000.0:.1f} mm exceeds 297 mm sheet length"
                )
            planform_val = float(dims["planform_area_m2"])
            if not (planform_val > 1.0e-5):
                reasons.append("Degenerate planform_area_m2 (must be > 1.0e-5)")
            elif planform_val > 0.06237 + 1.0e-4:
                reasons.append(
                    f"Uncut A4 planform area violation: {planform_val:.6f} m^2 exceeds A4 sheet area 0.06237 m^2"
                )
    except (TypeError, ValueError, AttributeError):
        reasons.append("Non-finite or degenerate physical geometry dimensions")

    # 4. Mesh penetration check (self-intersection)
    # Use the penetration count from the grip report or detect_penetrations if available
    if candidate.raw_genome is None:
        reasons.append("Missing raw_genome: ungrounded geometry cannot pass Tier 0")
    else:
        try:
            genome = candidate.raw_genome
            sheet_pts = getattr(genome, "sheet", None)
            if sheet_pts is not None:
                try:
                    pts_list = list(sheet_pts)
                except TypeError:
                    pts_list = []
                if len(pts_list) < 3:
                    reasons.append("Invalid raw_genome.sheet: fewer than 3 outline vertices")
                else:
                    us: List[float] = []
                    vs: List[float] = []
                    sheet_finite = True
                    for pt in pts_list:
                        try:
                            u_v, v_v = float(pt[0]), float(pt[1])
                        except (TypeError, ValueError, IndexError):
                            sheet_finite = False
                            break
                        if not (math.isfinite(u_v) and math.isfinite(v_v)):
                            sheet_finite = False
                            break
                        us.append(u_v)
                        vs.append(v_v)
                    if not sheet_finite:
                        reasons.append("Non-finite coordinates in raw_genome.sheet")
                    else:
                        u_min, u_max = min(us), max(us)
                        v_min, v_max = min(vs), max(vs)
                        tol = 1.0e-6
                        if u_min < -tol or u_max > 1.0 + tol or v_min < -tol or v_max > 1.0 + tol:
                            reasons.append(
                                f"Sheet outline bounding box [{u_min:.4f}, {u_max:.4f}] x "
                                f"[{v_min:.4f}, {v_max:.4f}] exceeds normalized A4 [0, 1] x [0, 1]"
                            )
            if hasattr(genome, "faces") and genome.faces is not None:
                if isinstance(getattr(getattr(genome, "pattern", None), "faces", None), (list, tuple)):
                    adj = adjacent_panel_pairs(genome.pattern)
                    sep = separated_polygons(genome, alpha=_TIER0_LAYER_ALPHA)
                    hits = detect_penetrations(genome.faces, adjacency=adj, polygons=sep)
                else:
                    hits = detect_penetrations(genome.faces)
                if len(hits) > 0:
                    reasons.append(
                        f"Mesh self-penetration detected: {len(hits)} face pairs intersect"
                    )
            else:
                cached_fold = getattr(candidate, "_folded_cache", None)
                if (
                    isinstance(cached_fold, tuple)
                    and len(cached_fold) == 2
                    and cached_fold[0] == candidate.config
                ):
                    geometry_obj = cached_fold[1]
                else:
                    geometry_obj = fold_genome(genome, paper_gsm=getattr(candidate.config, "paper_gsm", 80.0))
                    setattr(candidate, "_folded_cache", (candidate.config, geometry_obj))
                gc = getattr(candidate, "_tier0_grip_cache", None)
                if (
                    isinstance(gc, tuple)
                    and len(gc) == 5
                    and gc[0] == candidate.config
                    and gc[1] is candidate.raw_genome
                    and gc[2] is candidate.geometry
                    and candidate.geometry is not None
                    and int(candidate.geometry.penetrations) == gc[3]
                ):
                    p_raw = gc[4]
                else:
                    cached_rep = getattr(geometry_obj, "_tier0_grip_report_cache", None)
                    if cached_rep is not None:
                        report = cached_rep
                    elif hasattr(geometry_obj, "faces") and hasattr(geometry_obj, "pattern"):
                        adj_t0 = adjacent_panel_pairs(geometry_obj.pattern)
                        sep_t0 = separated_polygons(geometry_obj, alpha=_TIER0_LAYER_ALPHA)
                        hits_t0 = detect_strict_self_intersections(geometry_obj.faces, adjacency=adj_t0, polygons=sep_t0)
                        hits_t0.extend(
                            detect_hinge_layer_penetrations(
                                geometry_obj.pattern,
                                geometry_obj.faces,
                                getattr(geometry_obj, "layers", None),
                            )
                        )
                        report = evaluate_grip(geometry_obj, penetrations=hits_t0)
                    else:
                        report = evaluate_grip(geometry_obj)
                    p_raw = getattr(report, "penetrations", None)
                    if candidate.geometry is not None:
                        setattr(
                            candidate,
                            "_tier0_grip_cache",
                            (candidate.config, candidate.raw_genome, candidate.geometry, int(candidate.geometry.penetrations), p_raw),
                        )
                p_invalid = False
                p_count: Optional[int] = None
                if p_raw is None or isinstance(p_raw, bool):
                    p_invalid = True
                else:
                    try:
                        p_f = float(p_raw)
                    except (TypeError, ValueError):
                        p_invalid = True
                        p_f = None
                    if p_f is not None:
                        if not math.isfinite(p_f) or p_f < 0.0 or p_f != int(p_f):
                            p_invalid = True
                        else:
                            p_count = int(p_f)
                if p_invalid:
                    reasons.append(
                        f"Invalid penetrations from grip report: {p_raw!r}"
                    )
                elif p_count is not None and p_count > 0:
                    reasons.append(
                        f"Mesh self-penetration detected: {p_count} face pairs intersect"
                    )
        except Exception:
            reasons.append("Penetration re-validation failed during mesh evaluation")

    # 5. V-keel real paper-thickness stack crush check (n_keel_layers * t <= w_open)
    if cfg is not None and not _invalid_nonneg(geom.keel_height_m) and candidate.raw_genome is not None:
        keel_faces_seq = getattr(candidate.raw_genome, "faces", None)
        if keel_faces_seq is None:
            cached_vk = getattr(candidate, "_folded_cache", None)
            if isinstance(cached_vk, tuple) and len(cached_vk) == 2 and cached_vk[0] == candidate.config:
                keel_faces_seq = getattr(cached_vk[1], "faces", None)
        if keel_faces_seq:
            vk_ok, vk_stack_m, vk_open_m, vk_layers, vk_beta = check_vkeel_paper_stack_crush(
                cfg, float(geom.keel_height_m), keel_faces_seq
            )
            if not vk_ok:
                reasons.append(
                    f"V-keel paper stack crush: {vk_layers} layers ({vk_stack_m * 1000.0:.2f}mm) > "
                    f"V-keel opening {vk_open_m * 1000.0:.2f}mm (keel_beta={vk_beta:.2f} deg)"
                )

    # Post-ballast CG must remain physically inside the A4 nose envelope
    if not all(math.isfinite(float(v)) for v in geom.cg_m) or abs(float(geom.cg_m[0])) > 0.5 * 0.297:
        reasons.append(f"CG x={geom.cg_m[0]:.4f} m is non-finite or lies outside physical A4 sheet length")

    return (len(reasons) == 0), reasons


def _normalize_for_hash(obj: Any) -> Any:
    """Normalize -0.0 to 0.0 recursively for deterministic JSON serialization."""
    if isinstance(obj, float):
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {k: _normalize_for_hash(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_hash(v) for v in obj]
    return obj


def _deterministic_candidate_id(config: ParametricOrigamiConfig) -> str:
    """Compute a deterministic SHA-256 candidate ID from a ParametricOrigamiConfig."""
    payload = json.dumps(
        _normalize_for_hash(asdict(config)),
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"v3-cand-{digest}"


class OrigamiAdapter:
    """Bridges parametric configs to OrigamiGenome and strictly audited folded geometry."""

    def __init__(self, compiler: Optional[ParametricOrigamiCompiler] = None) -> None:
        self.compiler = compiler or ParametricOrigamiCompiler()

    def compile_candidate(
        self,
        config: ParametricOrigamiConfig,
        candidate_id: Optional[str] = None,
        raise_on_failure: bool = False,
        include_macro: bool = True,
        **kwargs: Any,
    ) -> AircraftCandidate:
        """Compile a parametric config into a strictly validated AircraftCandidate."""
        cid = candidate_id or _deterministic_candidate_id(config)
        steps = self.compiler.compile_steps(config)
        step_count = len(steps)
        genome = OrigamiGenome(
            steps=steps,
            key=cid,
            label=f"Parametric 20-step {cid}",
            strategy="v3_parametric",
        )

        raw_nose_fold_count = config.nose.fold_count
        try:
            _fc_f = float(raw_nose_fold_count)
        except (TypeError, ValueError):
            _fc_f = float("nan")
        if math.isfinite(_fc_f):
            clamped_nose_fold_count = int(max(3.0, min(6.0, _fc_f)))
        else:
            clamped_nose_fold_count = 6

        raw_nose_length_ratio = config.nose.nose_length_ratio
        try:
            _nlr_f = float(raw_nose_length_ratio)
        except (TypeError, ValueError):
            _nlr_f = float("nan")
        if math.isfinite(_nlr_f):
            clamped_nose_length_ratio = max(0.22, min(0.55, _nlr_f))
        else:
            clamped_nose_length_ratio = 0.22

        foldability = validate_crease_pattern_physics(
            steps=steps,
            paper_gsm=config.paper_gsm,
            nose_fold_count=clamped_nose_fold_count,
            nose_length_ratio=clamped_nose_length_ratio,
        )

        geometry: Optional[AirframeGeometry] = None
        geometry_obj: Any = None
        fold_failed = False
        fold_error = None

        try:
            geometry_obj = fold_genome(genome, paper_gsm=config.paper_gsm, compute_planform_area=False, compute_inertia=False)
            geometry = extract_airframe_geometry(
                geometry_obj,
                step_count=step_count,
                thickness_limit_ok=foldability.thickness_limit_ok,
                flat_foldable_ok=foldability.flat_foldable_ok,
            )
            raw_ballast = getattr(config.nose, "nose_ballast_g", 0.0)
            try:
                ballast_g = float(raw_ballast)
            except (TypeError, ValueError):
                ballast_g = float("nan")
            # No silent clamping: preserve exact finite positive ballast for offline replay/sensitivity
            # while validate_tier0 strictly rejects any non-zero or non-finite external ballast.
            if math.isfinite(ballast_g) and ballast_g > 0.0 and geometry is not None:
                m_paper = float(geometry.mass_kg)
                m_b = ballast_g * 1.0e-3
                m_tot = m_paper + m_b
                phys_nose_x = min(float(geometry.nose_tip_x_m), 0.5 * 0.297)
                x_b = max(float(geometry.cg_m[0]), phys_nose_x - 0.025)
                all_ys = [pt[1] for _f in geometry_obj.faces for pt in getattr(_f, "poly3d", ())]
                y_lo = min(all_ys) if all_ys else -0.02
                y_hi = max(all_ys) if all_ys else 0.0
                y_b_raw = y_lo + 0.5 * max(0.0, min(float(geometry.keel_height_m), 0.04))
                y_b = max(y_lo, min(y_hi, y_b_raw))
                keel_u = max(0.48, min(0.52, float(getattr(config.keel, "crease_offset_u", 0.5))))
                z_b = (keel_u - 0.5) * 0.210
                cgx = (m_paper * geometry.cg_m[0] + m_b * x_b) / m_tot
                cgy = (m_paper * geometry.cg_m[1] + m_b * y_b) / m_tot
                cgz = (m_paper * geometry.cg_m[2] + m_b * z_b) / m_tot
                new_inertia: Optional[Tuple[float, float, float]] = geometry.inertia_kg_m2
                new_products: Optional[Tuple[float, float, float]] = geometry.inertia_products_kg_m2
                if new_inertia is not None:
                    dx_p = geometry.cg_m[0] - cgx
                    dy_p = geometry.cg_m[1] - cgy
                    dz_p = geometry.cg_m[2] - cgz
                    dx_b = x_b - cgx
                    dy_b = y_b - cgy
                    dz_b = z_b - cgz
                    ixx_n = new_inertia[0] + m_paper * (dy_p * dy_p + dz_p * dz_p) + m_b * (dy_b * dy_b + dz_b * dz_b)
                    iyy_n = new_inertia[1] + m_paper * (dx_p * dx_p + dz_p * dz_p) + m_b * (dx_b * dx_b + dz_b * dz_b)
                    izz_n = new_inertia[2] + m_paper * (dx_p * dx_p + dy_p * dy_p) + m_b * (dx_b * dx_b + dy_b * dy_b)
                    new_inertia = (max(ixx_n, 1.0e-7), max(iyy_n, 1.0e-7), max(izz_n, 1.0e-7))
                    p_ixy, p_ixz, p_iyz = new_products if new_products is not None else (0.0, 0.0, 0.0)
                    ixy_n = p_ixy - m_paper * dx_p * dy_p - m_b * dx_b * dy_b
                    ixz_n = p_ixz - m_paper * dx_p * dz_p - m_b * dx_b * dz_b
                    iyz_n = p_iyz - m_paper * dy_p * dz_p - m_b * dy_b * dz_b
                    new_products = (float(ixy_n), float(ixz_n), float(iyz_n))
                geometry = AirframeGeometry(
                    mass_kg=m_tot, wing_area_m2=geometry.wing_area_m2, wingspan_m=geometry.wingspan_m,
                    chord_m=geometry.chord_m, aspect_ratio=geometry.aspect_ratio, cg_m=(cgx, cgy, cgz),
                    keel_height_m=geometry.keel_height_m, keel_length_m=geometry.keel_length_m,
                    keel_layers=geometry.keel_layers, step_count=geometry.step_count,
                    planform_area_m2=geometry.planform_area_m2, planform_aspect_ratio=geometry.planform_aspect_ratio,
                    penetrations=geometry.penetrations, fold_valid=geometry.fold_valid,
                    thickness_limit_ok=geometry.thickness_limit_ok, flat_foldable_ok=geometry.flat_foldable_ok,
                    nose_tip_x_m=geometry.nose_tip_x_m,
                    inertia_kg_m2=new_inertia,
                    inertia_products_kg_m2=new_products,
                )

        except Exception as e:
            if raise_on_failure:
                raise RuntimeError(f"Fold evaluation failed for {cid}: {e}") from e
            fold_failed = True
            fold_error = str(e)
            geometry = None

        candidate = AircraftCandidate(
            candidate_id=cid,
            config=config,
            step_count=step_count,
            raw_genome=genome,
            geometry=geometry,
        )
        if geometry_obj is not None:
            setattr(candidate, "_folded_cache", (config, geometry_obj))
            if geometry is not None and not fold_failed and hasattr(geometry_obj, "faces") and hasattr(geometry_obj, "pattern"):
                pen_i = int(geometry.penetrations)
                setattr(candidate, "_tier0_grip_cache", (config, genome, geometry, pen_i, pen_i))
        candidate.metadata["foldability_reasons"] = list(foldability.reasons)
        if fold_failed:
            candidate.metadata["fold_failed"] = True
            candidate.metadata["fold_error"] = fold_error

        valid, reasons = validate_tier0(candidate)
        if fold_failed:
            valid = False
            reasons.append(f"Fold engine failed for {cid}: {fold_error}")
        candidate.metadata["tier0_valid"] = valid
        candidate.metadata["tier0_reasons"] = reasons

        if include_macro:
            try:
                from .kernel_25d import compile_macro_origami
                macro_steps, _ = compile_macro_origami(config)
                candidate.metadata["macro_step_count"] = len(macro_steps)
                candidate.metadata["macro_steps"] = [
                    {
                        "step_index": s.step_index,
                        "name": s.name,
                        "fold_type": s.fold_type,
                        "angle_deg": s.angle_deg,
                        "mountain": s.mountain,
                        "desc": s.desc,
                    }
                    for s in macro_steps
                ]
            except Exception:
                pass

        return candidate

    def validate_tier0(
        self,
        candidate: AircraftCandidate,
        thresholds: Optional[GripThresholds] = None,
    ) -> Tuple[bool, List[str]]:
        """Validate candidate against Tier 0 filters."""
        return validate_tier0(candidate, thresholds=thresholds)
