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
    PURE_A4_GSM_MAX,
    PURE_A4_GSM_MIN,
    PURE_A4_SHEET_AREA_M2,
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
    validate_crease_pattern_physics,
)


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
    # Strict plane-crossing check (no 0.15mm deadband)
    stack_clear = max(eps, 1.0e-6)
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
    eps_box = max(float(tolerance), 1.0e-4)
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

            # O(1) signed-plane-distance culling: skip if all vertices of one polygon lie strictly on one side of the other's plane
            plane_tol = max(float(tolerance), 1.0e-6)
            if len(pi) >= 3 and len(pj) >= 3:
                nx_i, ny_i, nz_i = fi.normal
                ax0, ay0, az0 = pi[0]
                d_min_j = math.inf
                d_max_j = -math.inf
                for qx, qy, qz in pj:
                    dk = (qx - ax0) * nx_i + (qy - ay0) * ny_i + (qz - az0) * nz_i
                    if dk < d_min_j:
                        d_min_j = dk
                    if dk > d_max_j:
                        d_max_j = dk
                if d_min_j > plane_tol or d_max_j < -plane_tol:
                    continue
                nx_j, ny_j, nz_j = fj.normal
                bx0, by0, bz0 = pj[0]
                d_min_i = math.inf
                d_max_i = -math.inf
                for qx, qy, qz in pi:
                    dk = (qx - bx0) * nx_j + (qy - by0) * ny_j + (qz - bz0) * nz_j
                    if dk < d_min_i:
                        d_min_i = dk
                    if dk > d_max_i:
                        d_max_i = dk
                if d_min_i > plane_tol or d_max_i < -plane_tol:
                    continue

            from milcy.origami.geometry_utils import panels_intersect_3d

            pierced = False
            if abs(_dot3(fi.normal, fj.normal)) < 0.995 and len(pi) >= 3 and len(pj) >= 3:
                pierced = panels_intersect_3d(pi, fi.normal, pj, fj.normal, eps=max(tolerance, 1.0e-6))
            if not pierced:
                for k in range(len(pi)):
                    if _segment_pierces_polygon_3d(pi[k], pi[(k + 1) % len(pi)], pj, fj.normal, tolerance):
                        pierced = True
                        break
            if not pierced:
                for k in range(len(pj)):
                    if _segment_pierces_polygon_3d(pj[k], pj[(k + 1) % len(pj)], pi, fi.normal, tolerance):
                        pierced = True
                        break
            if not pierced:
                n_dot = abs(
                    fi.normal[0] * fj.normal[0]
                    + fi.normal[1] * fj.normal[1]
                    + fi.normal[2] * fj.normal[2]
                )
                if n_dot > 0.99:
                    edge_eps = max(float(tolerance), 1.0e-5)
                    # Reject only when all vertices of pj lie strictly on one side of pi's plane
                    nx_i, ny_i, nz_i = fi.normal
                    p0x, p0y, p0z = pi[0]
                    sep_thresh = edge_eps + 1.0e-5
                    d_min = math.inf
                    d_max = -math.inf
                    for qx, qy, qz in pj:
                        dk = (qx - p0x) * nx_i + (qy - p0y) * ny_i + (qz - p0z) * nz_i
                        if dk < d_min:
                            d_min = dk
                        if dk > d_max:
                            d_max = dk
                    if d_min > sep_thresh or d_max < -sep_thresh:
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
    coplanar_hinges: List[Tuple[int, int, int, int, Vec3, Vec3, Vec3, Vec3]] = []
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
            a_pt_chk, b_pt_chk = lk.a, lk.b
            if hi_l > lo_l and math.sqrt((b_pt_chk[0] - a_pt_chk[0]) ** 2 + (b_pt_chk[1] - a_pt_chk[1]) ** 2 + (b_pt_chk[2] - a_pt_chk[2]) ** 2) > 5.0e-4:
                coplanar_hinges.append(
                    (
                        int(fa.fid),
                        int(fb.fid),
                        int(lo_l),
                        int(hi_l),
                        fa.normal,
                        fa.centroid3d,
                        (a_pt_chk[0], a_pt_chk[1] + dy, a_pt_chk[2]),
                        (b_pt_chk[0], b_pt_chk[1] + dy, b_pt_chk[2]),
                    )
                )
            if hi_l - lo_l <= 1:
                continue
            a_pt, b_pt = lk.a, lk.b
            if math.sqrt((b_pt[0] - a_pt[0]) ** 2 + (b_pt[1] - a_pt[1]) ** 2 + (b_pt[2] - a_pt[2]) ** 2) <= 5.0e-4:
                continue
            # Sample 3 interior points t in {0.2, 0.5, 0.8} along the hinge segment so
            # asymmetric near-endpoint piercings missed by midpoint-only checks are caught.
            s_pts = [
                (
                    a_pt[0] + frac * (b_pt[0] - a_pt[0]),
                    a_pt[1] + frac * (b_pt[1] - a_pt[1]) + dy,
                    a_pt[2] + frac * (b_pt[2] - a_pt[2]),
                )
                for frac in (0.2, 0.5, 0.8)
            ]
            p_samples = _project_polygon(s_pts, ref_a)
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
                m_c = len(poly_c)
                pierced_c = False
                for mx, my in p_samples:
                    if mx < x0 - 1.0e-4 or mx > x1 + 1.0e-4 or my < y0 - 1.0e-4 or my > y1 + 1.0e-4:
                        continue
                    inside = False
                    on_edge = False
                    for k in range(m_c):
                        ax, ay = poly_c[k]
                        bx, by = poly_c[(k + 1) % m_c]
                        ex, ey = bx - ax, by - ay
                        l2 = ex * ex + ey * ey
                        if l2 > 1.0e-18:
                            t = max(0.0, min(1.0, ((mx - ax) * ex + (my - ay) * ey) / l2))
                            if math.hypot(mx - (ax + t * ex), my - (ay + t * ey)) < 1.0e-4:
                                on_edge = True
                                break
                        if (ay > my) != (by > my) and mx < ax + (my - ay) * (bx - ax) / (by - ay):
                            inside = not inside
                    if inside and not on_edge:
                        pierced_c = True
                        break
                if pierced_c:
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

    # Justin paired-hinge crossing condition: L(A) < L(C) < L(B) < L(D) on overlapping coplanar hinges
    n_h = len(coplanar_hinges)
    for i in range(n_h):
        fa1, fb1, lo1, hi1, n1, c1, p1a, p1b = coplanar_hinges[i]
        for j in range(i + 1, n_h):
            fa2, fb2, lo2, hi2, n2, c2, p2a, p2b = coplanar_hinges[j]
            if fa1 in (fa2, fb2) or fb1 in (fa2, fb2):
                continue
            if not ((lo1 < lo2 < hi1 < hi2) or (lo2 < lo1 < hi2 < hi1)):
                continue
            if abs(_dot3(n1, n2)) < 0.9999:
                continue
            if abs(_dot3(_sub3(c2, c1), n1)) > 1.0e-4:
                continue
            proj = _project_polygon([p1a, p1b, p2a, p2b], n1)
            q1a, q1b, q2a, q2b = proj[0], proj[1], proj[2], proj[3]
            crossed = segments_cross((q1a[0], q1a[1], 0.0), (q1b[0], q1b[1], 0.0), (q2a[0], q2a[1], 0.0), (q2b[0], q2b[1], 0.0), 1.0e-5)
            if not crossed:
                # Also detect overlapping collinear coplanar hinge segments
                d1x, d1y = q1b[0] - q1a[0], q1b[1] - q1a[1]
                l1 = math.hypot(d1x, d1y)
                if l1 > 1.0e-6:
                    ux, uy = d1x / l1, d1y / l1
                    if (
                        abs(ux * (q2a[1] - q1a[1]) - uy * (q2a[0] - q1a[0])) < 1.0e-4
                        and abs(ux * (q2b[1] - q1a[1]) - uy * (q2b[0] - q1a[0])) < 1.0e-4
                    ):
                        t0 = ux * (q2a[0] - q1a[0]) + uy * (q2a[1] - q1a[1])
                        t1 = ux * (q2b[0] - q1a[0]) + uy * (q2b[1] - q1a[1])
                        if min(l1, max(t0, t1)) - max(0.0, min(t0, t1)) > 5.0e-4:
                            crossed = True
            if crossed:
                hits.append(
                    {
                        "face_a": fa1,
                        "face_b": fb1,
                        "pierced_face": fa2,
                        "pierced_face_b": fb2,
                        "type": "justin_hinge_crossing",
                    }
                )
    return hits


_ELEVON_SLIT_PAIRS = frozenset({frozenset(("elevon_l", "body_l")), frozenset(("elevon_r", "body_r")), frozenset(("elevon_l", "winglet_l")), frozenset(("elevon_r", "winglet_r"))})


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
        if allow_elevon_slit and frozenset((gi, gj)) in _ELEVON_SLIT_PAIRS:
            continue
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
            if not check_uncut_continuity(geometry_obj.pattern, adjacency=adj)[0]:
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


def _parse_finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def validate_tier0(
    candidate: AircraftCandidate,
    thresholds: Optional[GripThresholds] = None,
    strict_pure_a4: bool = True,
) -> Tuple[bool, List[str]]:
    """Validate aircraft candidate against strict Tier 0 geometric & physics filter."""
    reasons: List[str] = []

    cfg = getattr(candidate, "config", None)
    parsed_gsm: Optional[float] = None
    if cfg is not None:
        raw_gsm = getattr(cfg, "paper_gsm", None)
        parsed_gsm = _parse_finite_float(raw_gsm)
        if parsed_gsm is None:
            reasons.append(f"Non-finite or invalid paper_gsm: {raw_gsm!r}")
        elif parsed_gsm < 20.0 or parsed_gsm > 400.0:
            reasons.append(
                f"Out-of-range paper_gsm: {parsed_gsm:.3f} g/m^2 (physical bounds [20.0, 400.0])"
            )
        elif strict_pure_a4 and not (PURE_A4_GSM_MIN <= parsed_gsm <= PURE_A4_GSM_MAX):
            reasons.append(
                f"Pure A4 paper_gsm violation: {parsed_gsm:.2f} g/m^2 outside [{PURE_A4_GSM_MIN:.1f}, {PURE_A4_GSM_MAX:.1f}]"
            )

        nose_cfg = getattr(cfg, "nose", None)
        if nose_cfg is not None:
            raw_fc = getattr(nose_cfg, "fold_count", None)
            fc_int: Optional[int] = None
            if not isinstance(raw_fc, bool):
                if isinstance(raw_fc, int):
                    fc_int = raw_fc
                elif isinstance(raw_fc, float) and math.isfinite(raw_fc) and raw_fc.is_integer():
                    fc_int = int(raw_fc)
                else:
                    import numbers

                    if isinstance(raw_fc, numbers.Integral):
                        fc_int = int(raw_fc)
            if fc_int is None:
                reasons.append(f"Invalid fold_count: {raw_fc!r} (must be integer in [3, 6])")
            elif fc_int < 3 or fc_int > 6:
                reasons.append(f"Out-of-range fold_count: {fc_int} (must be in [3, 6])")

        raw_ballast = getattr(nose_cfg, "nose_ballast_g", 0.0)
        parsed_ballast = _parse_finite_float(raw_ballast)
        if parsed_ballast is None:
            reasons.append(f"Non-finite or invalid nose_ballast_g: {raw_ballast!r}")
        elif parsed_ballast < 0.0 or parsed_ballast > 1.5:
            reasons.append(
                f"Out-of-range nose_ballast_g: {parsed_ballast:.4f} g (must be in [0.0, 1.5])"
            )
        elif strict_pure_a4 and abs(parsed_ballast) > 1.0e-9:
            reasons.append(
                f"Pure A4 zero-ballast violation: nose_ballast_g={parsed_ballast:.4f} g != 0.0"
            )

        raw_grain = getattr(cfg, "grain_angle_deg", 0.0)
        parsed_grain = _parse_finite_float(raw_grain)
        if parsed_grain is None:
            reasons.append(f"Non-finite or invalid grain_angle_deg: {raw_grain!r}")
        elif strict_pure_a4 and abs(parsed_grain) > 1.0e-9:
            reasons.append(
                f"Pure A4 long-grain violation: grain_angle_deg={parsed_grain:.2f} deg != 0.0"
            )

        wing_cfg = getattr(cfg, "wing", None)
        if wing_cfg is not None:
            for el_name in ("elevon_left_deg", "elevon_right_deg"):
                raw_el = getattr(wing_cfg, el_name, 0.0)
                parsed_el = _parse_finite_float(raw_el)
                if parsed_el is None:
                    reasons.append(f"Non-finite or invalid {el_name}: {raw_el!r}")
                elif parsed_el < -15.0 or parsed_el > 15.0:
                    reasons.append(
                        f"Out-of-range {el_name}: {parsed_el:.3f} deg (must be in [-15.0, 15.0])"
                    )
    if candidate.step_count < MIN_FOLD_STEPS:
        reasons.append(
            f"Step count {candidate.step_count} is below minimum requirement {MIN_FOLD_STEPS}"
        )
    if candidate.step_count > MAX_FOLD_STEPS:
        reasons.append(
            f"Step count {candidate.step_count} exceeds maximum allowable {MAX_FOLD_STEPS}"
        )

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
    if not _invalid_nonneg(geom.keel_layers):
        if geom.keel_layers < active_thresh.min_grip_layers:
            reasons.append(
                f"Keel layers {geom.keel_layers} < required {active_thresh.min_grip_layers}"
            )
        max_kl = int(getattr(active_thresh, "max_grip_layers", 24))
        if geom.keel_layers > max_kl:
            reasons.append(
                f"Keel layers {geom.keel_layers} > max physical limit {max_kl}"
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
            if not (float(dims["mass_kg"]) > 0.0):
                reasons.append("Degenerate mass_kg (must be > 0)")
            elif strict_pure_a4 and parsed_gsm is not None and (PURE_A4_GSM_MIN <= parsed_gsm <= PURE_A4_GSM_MAX):
                expected_mass_kg = PURE_A4_SHEET_AREA_M2 * parsed_gsm * 1.0e-3
                if abs(float(dims["mass_kg"]) - expected_mass_kg) > 1.0e-5:
                    reasons.append(
                        f"Pure A4 mass mismatch: mass_kg={float(dims['mass_kg']) * 1000.0:.4f}g "
                        f"!= expected {expected_mass_kg * 1000.0:.4f}g"
                    )
            if not (float(dims["wing_area_m2"]) > 0.0):
                reasons.append("Degenerate wing_area_m2 (must be > 0)")
            if not (float(dims["wingspan_m"]) > 0.0):
                reasons.append("Degenerate wingspan_m (must be > 0)")
            elif float(dims["wingspan_m"]) > 0.210 + 1.0e-6:
                reasons.append(
                    f"Uncut A4 span violation: wingspan {float(dims['wingspan_m']) * 1000.0:.1f} mm exceeds 210.0 mm sheet width"
                )
            if not (float(dims["chord_m"]) > 0.0):
                reasons.append("Degenerate chord_m (must be > 0)")
            elif float(dims["chord_m"]) > 0.297 + 1.0e-6:
                reasons.append(
                    f"Uncut A4 length violation: chord {float(dims['chord_m']) * 1000.0:.1f} mm exceeds 297.0 mm sheet length"
                )
            if not (float(dims["planform_area_m2"]) > 1.0e-5):
                reasons.append("Degenerate planform_area_m2 (must be > 1.0e-5)")
    except (TypeError, ValueError, AttributeError):
        reasons.append("Non-finite or degenerate physical geometry dimensions")

    # 4. Mesh penetration check (self-intersection)
    # Use the penetration count from the grip report or detect_penetrations if available
    if candidate.raw_genome is not None:
        try:
            genome = candidate.raw_genome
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
                    safe_fold_gsm = parsed_gsm if (parsed_gsm is not None and parsed_gsm > 0.0) else 80.0
                    geometry_obj = fold_genome(genome, paper_gsm=safe_fold_gsm)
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

    # Unfolded A4 sheet area conservation check (0.210 * 0.297 = 0.06237 m^2)
    cached_fold_a = getattr(candidate, "_folded_cache", None)
    folded_for_area = (
        cached_fold_a[1]
        if (isinstance(cached_fold_a, tuple) and len(cached_fold_a) == 2)
        else (candidate.raw_genome if hasattr(candidate.raw_genome, "total_area_m2") else None)
    )
    if folded_for_area is not None and hasattr(folded_for_area, "total_area_m2"):
        tot_area = _parse_finite_float(getattr(folded_for_area, "total_area_m2", None))
        if tot_area is None or abs(tot_area - PURE_A4_SHEET_AREA_M2) > 1.0e-4:
            reasons.append(
                f"Uncut A4 area conservation violation: total_area_m2={tot_area!r} != {PURE_A4_SHEET_AREA_M2:.5f}"
            )
        folded_pat = getattr(folded_for_area, "pattern", None)
        if folded_pat is not None and bool(getattr(folded_pat, "_gusset_out_of_bounds", False)):
            reasons.append(
                "4-valent elevon gusset crease extends out of winglet/body trailing-edge bounds"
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

    def __init__(
        self,
        compiler: Optional[ParametricOrigamiCompiler] = None,
        strict_pure_a4: bool = True,
    ) -> None:
        self.compiler = compiler or ParametricOrigamiCompiler()
        self.strict_pure_a4 = bool(strict_pure_a4)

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

        raw_gsm_val = _parse_finite_float(getattr(config, "paper_gsm", None))
        safe_gsm_val = raw_gsm_val if (raw_gsm_val is not None and raw_gsm_val >= 20.0) else 80.0
        foldability = validate_crease_pattern_physics(
            steps=steps,
            paper_gsm=safe_gsm_val,
            nose_fold_count=clamped_nose_fold_count,
            nose_length_ratio=clamped_nose_length_ratio,
        )

        geometry: Optional[AirframeGeometry] = None
        geometry_obj: Any = None
        fold_failed = False
        fold_error = None

        try:
            geometry_obj = fold_genome(genome, paper_gsm=safe_gsm_val)
            geometry = extract_airframe_geometry(
                geometry_obj,
                step_count=step_count,
                thickness_limit_ok=foldability.thickness_limit_ok,
                flat_foldable_ok=foldability.flat_foldable_ok,
            )
            raw_bal_val = _parse_finite_float(getattr(config.nose, "nose_ballast_g", 0.0))
            ballast_g = max(0.0, min(1.5, raw_bal_val)) if raw_bal_val is not None else 0.0
            if ballast_g > 0.0 and geometry is not None:
                m_paper = float(geometry.mass_kg)
                m_b = ballast_g * 1.0e-3
                m_tot = m_paper + m_b
                # Place ballast physically inside the folded A4 nose keel (25 mm aft of physical nose tip)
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

        valid, reasons = validate_tier0(candidate, strict_pure_a4=self.strict_pure_a4)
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
        strict_pure_a4: Optional[bool] = None,
    ) -> Tuple[bool, List[str]]:
        """Validate candidate against Tier 0 filters."""
        strict = self.strict_pure_a4 if strict_pure_a4 is None else bool(strict_pure_a4)
        return validate_tier0(candidate, thresholds=thresholds, strict_pure_a4=strict)
