"""OrigamiAdapter: Lossless conversion to OrigamiGenome and strict Tier 0 filter.
Navigation Guide:
  - Entry point: OrigamiAdapter.compile_candidate() -> AircraftCandidate (3D faces + AirframeGeometry)
  - Tier 0 gate: validate_tier0() (strict 3D self-intersection, grip clearance, foldability, silhouette area)
  - Mass/inertia: _compute_mesh_inertia_tensor() (full 3x3 inertia tensor + nose ballast)
  - Called by: milcy/origami/mcts.py, milcy/search/engine.py, milcy/trim/nelder_mead.py, milcy/cli.py, tools/*
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace
import math
import uuid
import numpy as np
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from milcy.interfaces import (
    MAX_FOLD_STEPS,
    MIN_FOLD_STEPS,
    AircraftCandidate,
    AirframeGeometry,
    ParametricOrigamiConfig,
)
from milcy.origami.domain import _dot3, _project_polygon, _sub3  # noqa: F401
from milcy.origami.domain import FoldedFace, Vec3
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
from milcy.origami.geometry_utils import planform_area_silhouette

# Physical hand-foldability floors for A4 80gsm paper (enforced under strict_v2=True).
MIN_HAND_FOLD_CREASE_LENGTH_MM = 7.0
MIN_HAND_FOLD_FACE_WIDTH_MM = 3.0
MIN_HOLDABLE_ELEVON_DEG = 2.0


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
    from milcy.origami.genome import _panels_intersect, _point_in_polygon3d_precomp, _project_2d_dom

    hits: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[int, int]] = set()
    adjacent = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in (adjacency or ())
    }

    count = len(faces)
    edge_eps = max(float(tolerance), 1.0e-5)
    polys: List[Sequence[Tuple[float, float, float]]] = [
        (polygons.get(f.fid, f.poly3d) if polygons is not None else f.poly3d) for f in faces
    ]
    eps_box, stack_clear = max(float(tolerance), 1.6e-3), max(float(tolerance), 0.15e-3)
    aabbs: List[Optional[Tuple[float, float, float, float, float, float]]] = [None] * count
    proj2d: List[Optional[Tuple[int, List[Tuple[float, float]]]]] = [None] * count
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
        proj2d[idx] = _project_2d_dom(pts, faces[idx].normal)

    for i in range(count):
        ai = aabbs[i]
        if ai is None:
            continue
        fi, pi, raw_pi = faces[i], polys[i], faces[i].poly3d
        for j in range(i + 1, count):
            aj = aabbs[j]
            if aj is None or ai[1] < aj[0] - edge_eps or aj[1] < ai[0] - edge_eps or ai[3] < aj[2] - edge_eps or aj[3] < ai[2] - edge_eps or ai[5] < aj[4] - edge_eps or aj[5] < ai[4] - edge_eps:
                continue
            fj = faces[j]
            fid_i, fid_j = int(fi.fid), int(fj.fid)
            pair_key = (min(fid_i, fid_j), max(fid_i, fid_j))
            if pair_key in adjacent or pair_key in seen_pairs:
                continue
            pj = polys[j]

            p2i, p2j, ni, nj, pi0, pj0, n_pi, n_pj = proj2d[i], proj2d[j], fi.normal, fj.normal, pi[0], pj[0], len(pi), len(pj)
            assert p2i is not None and p2j is not None
            di, dj = [(p[0] - pj0[0]) * nj[0] + (p[1] - pj0[1]) * nj[1] + (p[2] - pj0[2]) * nj[2] for p in pi], [(p[0] - pi0[0]) * ni[0] + (p[1] - pi0[1]) * ni[1] + (p[2] - pi0[2]) * ni[2] for p in pj]
            da_min, da_max, db_min, db_max = min(di), max(di), min(dj), max(dj)
            if da_min <= tolerance and da_max >= -tolerance and db_min <= tolerance and db_max >= -tolerance:
                if any(abs(di[k]) <= tolerance and _point_in_polygon3d_precomp(pi[k], p2j[0], p2j[1], tolerance) for k in range(n_pi)) or any(abs(dj[k]) <= tolerance and _point_in_polygon3d_precomp(pj[k], p2i[0], p2i[1], tolerance) for k in range(n_pj)):
                    if polygons is None or abs(_dot3(ni, nj)) >= 0.995 or _panels_intersect(fi, fj, raw_pi, fj.poly3d, tolerance):
                        hits.append({"face_a": fid_i, "face_b": fid_j, "group_a": fi.group, "group_b": fj.group})
                        continue
            pierced = False
            for pts_e, d_e, d_lo, d_hi, p2_o in ((pi, di, da_min, da_max, p2j), (pj, dj, db_min, db_max, p2i)):
                if pierced or not (d_lo < -stack_clear and d_hi > stack_clear):
                    continue
                n_e = len(pts_e)
                for k in range(n_e):
                    d0, d1 = d_e[k], d_e[(k + 1) % n_e]
                    if ((d0 < -stack_clear and d1 > stack_clear) or (d0 > stack_clear and d1 < -stack_clear)) and 1.0e-4 < (t := d0 / (d0 - d1)) < 1.0 - 1.0e-4:
                        p0, p1 = pts_e[k], pts_e[(k + 1) % n_e]
                        if _point_in_polygon3d_precomp((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2])), p2_o[0], p2_o[1], tolerance):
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
    cgx = float(cg_m[0])
    cgy = float(cg_m[1])
    cgz = float(cg_m[2])
    tri_areas: List[float] = []
    tri_m2: List[Tuple[float, float, float, float, float, float]] = []
    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        if len(poly[0]) != 3:
            continue
        p0 = poly[0]
        v0x = float(p0[0]) - cgx
        v0y = float(p0[1]) - cgy
        v0z = float(p0[2]) - cgz
        for k in range(1, len(poly) - 1):
            p1 = poly[k]
            p2 = poly[k + 1]
            v1x = float(p1[0]) - cgx
            v1y = float(p1[1]) - cgy
            v1z = float(p1[2]) - cgz
            v2x = float(p2[0]) - cgx
            v2y = float(p2[1]) - cgy
            v2z = float(p2[2]) - cgz
            e1x = v1x - v0x
            e1y = v1y - v0y
            e1z = v1z - v0z
            e2x = v2x - v0x
            e2y = v2y - v0y
            e2z = v2z - v0z
            cx = e1y * e2z - e1z * e2y
            cy = e1z * e2x - e1x * e2z
            cz = e1x * e2y - e1y * e2x
            area = 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
            if area <= 1.0e-12:
                continue
            # Exact second moments of a uniform triangle about cg
            xx = (v0x*v0x + v1x*v1x + v2x*v2x + v0x*v1x + v1x*v2x + v2x*v0x) / 6.0
            yy = (v0y*v0y + v1y*v1y + v2y*v2y + v0y*v1y + v1y*v2y + v2y*v0y) / 6.0
            zz = (v0z*v0z + v1z*v1z + v2z*v2z + v0z*v1z + v1z*v2z + v2z*v0z) / 6.0
            xy = (
                2.0 * (v0x*v0y + v1x*v1y + v2x*v2y)
                + v0x*v1y + v1x*v0y
                + v1x*v2y + v2x*v1y
                + v2x*v0y + v0x*v2y
            ) / 12.0
            xz = (
                2.0 * (v0x*v0z + v1x*v1z + v2x*v2z)
                + v0x*v1z + v1x*v0z
                + v1x*v2z + v2x*v1z
                + v2x*v0z + v0x*v2z
            ) / 12.0
            yz = (
                2.0 * (v0y*v0z + v1y*v1z + v2y*v2z)
                + v0y*v1z + v1y*v0z
                + v1y*v2z + v2y*v1z
                + v2y*v0z + v0y*v2z
            ) / 12.0
            tri_areas.append(area)
            tri_m2.append((xx, yy, zz, xy, xz, yz))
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
    proj_cache: Dict[Tuple[int, Tuple[float, float, float]], Tuple[List[Tuple[float, float, float, float, float]], float, float, float, float]] = {}

    def _get_proj(face: FoldedFace, ref: Tuple[float, float, float]) -> Tuple[List[Tuple[float, float, float, float, float]], float, float, float, float]:
        key = (face.fid, ref)
        cached = proj_cache.get(key)
        if cached is not None:
            return cached
        poly2 = _project_polygon(face.poly3d, ref)
        xs, ys, m_v = [p[0] for p in poly2], [p[1] for p in poly2], len(poly2)
        area2 = sum(poly2[k][0] * poly2[(k + 1) % m_v][1] - poly2[(k + 1) % m_v][0] * poly2[k][1] for k in range(m_v))
        orient = 1.0 if area2 > 0.0 else (-1.0 if area2 < -1.0e-12 else 0.0)
        edges = [(poly2[k][0], poly2[k][1], -(poly2[(k + 1) % m_v][1] - poly2[k][1]) * orient, (poly2[(k + 1) % m_v][0] - poly2[k][0]) * orient, 1.0e-4 * elen) for k in range(m_v) if orient != 0.0 and (elen := math.hypot(poly2[(k + 1) % m_v][0] - poly2[k][0], poly2[(k + 1) % m_v][1] - poly2[k][1])) > 1.0e-9] if abs(area2) > 1.0e-12 else []
        res = (edges, min(xs), max(xs), min(ys), max(ys))
        proj_cache[key] = res
        return res

    hits: List[Dict[str, Any]] = []
    seen_edges: set[Tuple[int, int, str]] = set()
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
            # Exact 2D Cyrus-Beck segment-vs-convex-polygon strict interior clipping (S ∩ int(C) != ∅)
            seg2 = _project_polygon([(a_pt[0], a_pt[1] + dy, a_pt[2]), (b_pt[0], b_pt[1] + dy, b_pt[2])], ref_a)
            (sx0, sy0), (sx1, sy1) = seg2[0], seg2[1]
            dx, dy2, seg_x_lo, seg_x_hi, seg_y_lo, seg_y_hi = sx1 - sx0, sy1 - sy0, min(sx0, sx1), max(sx0, sx1), min(sy0, sy1), max(sy0, sy1)
            for fc in faces:
                if fc.fid == fa.fid or fc.fid == fb.fid:
                    continue
                lc_idx = l_index.get(fc.fid)
                if lc_idx is None or not (lo_l < lc_idx < hi_l) or abs(_dot3(fc.normal, fa.normal)) < 0.9999 or abs(_dot3(_sub3(fc.centroid3d, fa.centroid3d), fa.normal)) > 1.0e-4:
                    continue
                edges_c, x0, x1, y0, y1 = _get_proj(fc, ref_a)
                if not edges_c or seg_x_hi < x0 - 1.0e-4 or seg_x_lo > x1 + 1.0e-4 or seg_y_hi < y0 - 1.0e-4 or seg_y_lo > y1 + 1.0e-4:
                    continue
                t_min, t_max = 0.0, 1.0
                for ax, ay, nx, ny, inset in edges_c:
                    num, den = (sx0 - ax) * nx + (sy0 - ay) * ny - inset, dx * nx + dy2 * ny
                    if abs(den) <= 1.0e-15:
                        if num < 0.0:
                            t_min = 2.0
                            break
                    else:
                        t_e = -num / den
                        if den > 0.0:
                            t_min = t_e if t_e > t_min else t_min
                        elif t_e < t_max:
                            t_max = t_e
                        if t_min >= t_max:
                            break
                pierced_c = (t_max - t_min) > 1.0e-4 and t_max > 1.0e-4 and t_min < 1.0 - 1.0e-4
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
    return hits


_ELEVON_SLIT_PAIRS = frozenset({frozenset(("elevon_l", "body_l")), frozenset(("elevon_r", "body_r")), frozenset(("elevon_l", "winglet_l")), frozenset(("elevon_r", "winglet_r"))})


def check_uncut_continuity(pattern: Any, adjacency: Optional[Sequence[Tuple[int, int]]] = None, max_gap_m: float = 1.0e-3, direct_link_max_gap_m: float = 2.0e-4, allow_elevon_slit: bool = False, max_elevon_slit_gap_m: float = 0.0) -> Tuple[bool, float, List[Tuple[str, str, float, float]]]:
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
        is_slit_pair = (not is_dir) and (frozenset((gi, gj)) in _ELEVON_SLIT_PAIRS)
        ri, ti, rj, tj = fi.rot, fi.trans, fj.rot, fj.trans
        thresh = (
            direct_link_max_gap_m
            if is_dir
            else (max_elevon_slit_gap_m if (allow_elevon_slit and is_slit_pair) else max_gap_m)
        )
        for a0x, a0z, _, _, dx, dz, la in face_edges[i]:
            for b0x, b0z, b1x, b1z, _, _, _ in face_edges[j]:
                if abs(dx*(b0z-a0z)-dz*(b0x-a0x)) > 1.0e-5 or abs(dx*(b1z-a0z)-dz*(b1x-a0x)) > 1.0e-5:
                    continue
                t0, t1 = dx*(b0x-a0x)+dz*(b0z-a0z), dx*(b1x-a0x)+dz*(b1z-a0z)
                lo, hi = max(0.0, min(t0, t1)), min(la, max(t0, t1))
                if hi - lo <= 5.0e-4:
                    continue
                pm = max(math.sqrt(sum(((ri[c][0]*(a0x+s*dx)+ri[c][2]*(a0z+s*dz)+ti[c])-(rj[c][0]*(a0x+s*dx)+rj[c][2]*(a0z+s*dz)+tj[c]))**2 for c in (0, 1, 2))) for s in (lo, hi))
                if not (allow_elevon_slit and is_slit_pair and pm <= thresh):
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
            # ISS-305 (Option A): reuse exact Shapely silhouette area (wing_area_m2) as SSOT
            planform_area = (
                wing_area
                if hasattr(geometry_obj, "wing_area_m2") and wing_area > 1.0e-5
                else planform_area_silhouette(faces)
            )
            inertia_diag, inertia_products = _compute_mesh_inertia_tensor(faces, mass, cg_tuple)
            adj = getattr(geometry_obj, "_cached_adj_pairs", None)
            if adj is None:
                adj = adjacent_panel_pairs(geometry_obj.pattern)
                setattr(geometry_obj, "_cached_adj_pairs", adj)
            sep_polys = separated_polygons(geometry_obj, alpha=_TIER0_LAYER_ALPHA)
            strict_hits = detect_strict_self_intersections(faces, adjacency=adj, polygons=sep_polys)
            penetrations_count = len(strict_hits)
            layers_info = getattr(geometry_obj, "layers", None)
            if layers_info is not None and (
                bool(getattr(layers_info, "has_cycle", False))
                or int(getattr(layers_info, "taco_tortilla_violations", 0)) > 0
            ):
                fold_valid = False
            if not check_uncut_continuity(geometry_obj.pattern, adjacency=adj, allow_elevon_slit=False)[0]:
                fold_valid = False
            try:
                report = evaluate_grip(geometry_obj, penetrations=strict_hits)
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


def validate_tier0(
    candidate: AircraftCandidate,
    thresholds: Optional[GripThresholds] = None,
    strict_v2: Optional[bool] = None,
    allow_4valent_gusset: Optional[bool] = None,
) -> Tuple[bool, List[str]]:
    """Validate aircraft candidate against strict Tier 0 geometric & physics filter."""
    reasons: List[str] = []
    cfg = getattr(candidate, "config", None)
    if cfg is not None:
        cfg_fields = [
            ("paper_gsm", getattr(cfg, "paper_gsm", None)),
            ("grain_angle_deg", getattr(cfg, "grain_angle_deg", None)),
        ]
        nose_cfg = getattr(cfg, "nose", None)
        if nose_cfg is not None:
            cfg_fields.extend([
                ("nose.fold_count", getattr(nose_cfg, "fold_count", None)),
                ("nose.nose_ballast_g", getattr(nose_cfg, "nose_ballast_g", None)),
                ("nose.nose_length_ratio", getattr(nose_cfg, "nose_length_ratio", None)),
                ("nose.taper_ratio", getattr(nose_cfg, "taper_ratio", None)),
            ])
        keel_cfg = getattr(cfg, "keel", None)
        if keel_cfg is not None:
            cfg_fields.extend([
                ("keel.keel_depth_ratio", getattr(keel_cfg, "keel_depth_ratio", None)),
                ("keel.crease_offset_u", getattr(keel_cfg, "crease_offset_u", None)),
            ])
        wing_cfg = getattr(cfg, "wing", None)
        if wing_cfg is not None:
            cfg_fields.extend([
                ("wing.wingspan_ratio", getattr(wing_cfg, "wingspan_ratio", None)),
                ("wing.dihedral_deg", getattr(wing_cfg, "dihedral_deg", None)),
                ("wing.elevon_left_deg", getattr(wing_cfg, "elevon_left_deg", None)),
                ("wing.elevon_right_deg", getattr(wing_cfg, "elevon_right_deg", None)),
                ("wing.winglet_angle_deg", getattr(wing_cfg, "winglet_angle_deg", None)),
            ])
        for fname, fval in cfg_fields:
            if fval is None or isinstance(fval, (bool, np.bool_)):
                reasons.append(f"Invalid config parameter {fname}: {fval!r}")
                continue
            try:
                fnum = float(fval)
            except (TypeError, ValueError):
                reasons.append(f"Invalid config parameter {fname}: {fval!r}")
                continue
            if not math.isfinite(fnum):
                reasons.append(f"Non-finite config parameter {fname}: {fval!r}")
                continue
            if fname == "paper_gsm" and not (79.0 <= fnum <= 81.0):
                reasons.append(f"paper_gsm {fnum:.2f} violates pure A4 80gsm standard [79.0, 81.0]")
            elif fname == "nose.nose_ballast_g" and abs(fnum) > 1.0e-9:
                reasons.append(f"nose_ballast_g {fnum:.3f} violates pure-paper zero-ballast policy (must be 0.0)")
            elif fname == "grain_angle_deg" and abs(fnum) > 1.0e-6:
                reasons.append(f"grain_angle_deg {fnum:.2f} violates standard A4 longitudinal grain policy (must be 0.0)")
            elif fname == "nose.fold_count" and fnum != int(fnum):
                reasons.append(f"nose.fold_count {fval!r} must be a finite integer")

        checked_names = {fname for fname, _ in cfg_fields}

        def _check_config_finite(obj: Any, prefix: str = "") -> None:
            if obj is None or isinstance(obj, (bool, np.bool_, str, bytes)):
                return
            if isinstance(obj, (int, float, np.integer, np.floating)):
                if prefix not in checked_names and not math.isfinite(float(obj)):
                    reasons.append(f"Non-finite config parameter {prefix}: {obj!r}")
                return
            if isinstance(obj, (tuple, list)):
                for idx, item in enumerate(obj):
                    _check_config_finite(item, f"{prefix}[{idx}]")
                return
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _check_config_finite(v, f"{prefix}.{k}" if prefix else str(k))
                return
            if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                for f in dataclasses.fields(obj):
                    _check_config_finite(getattr(obj, f.name), f"{prefix}.{f.name}" if prefix else f.name)
                return
            if hasattr(obj, "__dict__"):
                for k, v in vars(obj).items():
                    if not str(k).startswith("_"):
                        _check_config_finite(v, f"{prefix}.{k}" if prefix else str(k))

        _check_config_finite(cfg)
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
    if not _invalid_nonneg(geom.keel_layers) and geom.keel_layers < active_thresh.min_grip_layers:
        reasons.append(
            f"Keel layers {geom.keel_layers} < required {active_thresh.min_grip_layers}"
        )
    max_gl = int(getattr(active_thresh, "max_grip_layers", 20))
    if not _invalid_nonneg(geom.keel_layers) and geom.keel_layers > max_gl:
        reasons.append(
            f"Keel layers {geom.keel_layers} > max allowable {max_gl}"
        )
    use_v2 = bool(candidate.metadata.get("strict_v2", False)) if strict_v2 is None else bool(strict_v2)
    use_gusset = bool(candidate.metadata.get("allow_4valent_gusset", False)) if allow_4valent_gusset is None else bool(allow_4valent_gusset)
    max_stack_layers = candidate.metadata.get("max_layers")
    if use_v2 and isinstance(max_stack_layers, (int, float)) and not isinstance(max_stack_layers, bool) and int(max_stack_layers) > max_gl:
        reasons.append(f"Max stack layers {int(max_stack_layers)} > max allowable {max_gl}")
    pen_raw = getattr(geom, "penetrations", None)
    pen_count: Optional[int] = None
    pen_invalid = False
    if pen_raw is None or isinstance(pen_raw, (bool, np.bool_)):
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
            if val is None or isinstance(val, (bool, np.bool_)):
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
            if not (float(dims["wing_area_m2"]) > 0.0):
                reasons.append("Degenerate wing_area_m2 (must be > 0)")
            if not (float(dims["wingspan_m"]) > 0.0):
                reasons.append("Degenerate wingspan_m (must be > 0)")
            elif float(dims["wingspan_m"]) > 0.211:
                reasons.append(
                    f"Uncut A4 span violation: wingspan {float(dims['wingspan_m']) * 1000.0:.1f} mm exceeds 210 mm sheet width"
                )
            if not (float(dims["chord_m"]) > 0.0):
                reasons.append("Degenerate chord_m (must be > 0)")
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
                    adj = getattr(genome, "_cached_adj_pairs", None)
                    if adj is None:
                        adj = adjacent_panel_pairs(genome.pattern)
                        setattr(genome, "_cached_adj_pairs", adj)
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
                if isinstance(gc, tuple) and len(gc) == 5 and gc[0] == candidate.config and gc[1] is candidate.raw_genome and gc[2] is candidate.geometry and candidate.geometry is not None and int(candidate.geometry.penetrations) == gc[3]:
                    p_raw = gc[4]
                else:
                    cached_adj = getattr(geometry_obj, "_cached_adj_pairs", None)
                    if cached_adj is None:
                        cached_adj = adjacent_panel_pairs(geometry_obj.pattern)
                        setattr(geometry_obj, "_cached_adj_pairs", cached_adj)
                    p_hits = detect_penetrations(
                        geometry_obj.faces,
                        adjacency=cached_adj,
                        polygons=separated_polygons(geometry_obj, alpha=_TIER0_LAYER_ALPHA),
                    )
                    p_raw = len(p_hits)
                    if candidate.geometry is not None:
                        setattr(candidate, "_tier0_grip_cache", (candidate.config, candidate.raw_genome, candidate.geometry, int(candidate.geometry.penetrations), p_raw))
                p_invalid = False
                p_count: Optional[int] = None
                if p_raw is None or isinstance(p_raw, (bool, np.bool_)):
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

    # Post-ballast CG must remain physically inside the A4 nose envelope
    if not all(math.isfinite(float(v)) for v in geom.cg_m) or abs(float(geom.cg_m[0])) > 0.5 * 0.297:
        reasons.append(f"CG x={geom.cg_m[0]:.4f} m is non-finite or lies outside physical A4 sheet length")

    # 5. Physical hand-foldability gate (strict_v2 only: A4 210x297 mm, 80 gsm paper)
    if use_v2:
        if cfg is not None and getattr(cfg, "wing", None) is not None:
            for ename in ("elevon_left_deg", "elevon_right_deg"):
                eval_deg = getattr(cfg.wing, ename, 0.0)
                if isinstance(eval_deg, (int, float)) and not isinstance(eval_deg, bool) and math.isfinite(float(eval_deg)):
                    ae = abs(float(eval_deg))
                    if 1.0e-6 < ae < MIN_HOLDABLE_ELEVON_DEG:
                        reasons.append(
                            f"Hand-foldability violation: {ename}={float(eval_deg):.2f} deg is below paper springback floor ({MIN_HOLDABLE_ELEVON_DEG:.1f} deg; use 0.0 or >= {MIN_HOLDABLE_ELEVON_DEG:.1f} deg)"
                        )
        folded_v2 = None
        cached_fold = getattr(candidate, "_folded_cache", None)
        if isinstance(cached_fold, tuple) and len(cached_fold) == 2 and cached_fold[0] == candidate.config:
            folded_v2 = cached_fold[1]
        elif candidate.raw_genome is not None:
            if hasattr(candidate.raw_genome, "faces") and getattr(candidate.raw_genome, "pattern", None) is not None:
                folded_v2 = candidate.raw_genome
            else:
                try:
                    folded_v2 = fold_genome(candidate.raw_genome, paper_gsm=getattr(candidate.config, "paper_gsm", 80.0))
                    setattr(candidate, "_folded_cache", (candidate.config, folded_v2))
                except Exception:
                    folded_v2 = None
        if folded_v2 is not None:
            w_mm, h_mm = 210.0, 297.0
            creases = getattr(getattr(folded_v2, "pattern", None), "creases", ()) or ()
            min_crease_mm = None
            min_crease_key = ""
            has_active_gusset = False
            for st in getattr(candidate.raw_genome, "steps", ()) or ():
                st_lbl = str(getattr(st, "label", ""))
                st_ang = abs(float(getattr(st, "fold_angle_deg", 0.0)))
                if "gusset" in st_lbl.lower() and st_ang > 1.0e-3:
                    has_active_gusset = True
                    if not use_gusset:
                        reasons.append(
                            f"Hand-foldability violation: active 4-valent winglet-elevon gusset '{st_lbl}' ({st_ang:.1f} deg) is not hand-foldable on 80 gsm A4 paper"
                        )
            if has_active_gusset and use_gusset:
                from milcy.origami.layout import compute_origami_layout_params, validate_4valent_gusset_vertex
                lp = compute_origami_layout_params(candidate.config)
                audits = []
                for side_name, e_deg in (("left", lp.elevon_left), ("right", lp.elevon_right)):
                    if abs(e_deg) > 1.0e-3 and lp.has_winglet_eff:
                        w_u = lp.wing_u if side_name == "left" else (1.0 - lp.wing_r_nose)
                        k_lim = lp.keel_offset_u if side_name == "left" else (1.0 - lp.keel_offset_u)
                        if e_deg < -1.0e-6:
                            res_g = validate_4valent_gusset_vertex(
                                w_u, lp.elevon_v, lp.winglet_u, lp.wing_angle, e_deg, on_keel=True, u_limit=k_lim,
                            )
                        else:
                            res_g = validate_4valent_gusset_vertex(
                                lp.winglet_u, lp.elevon_v, w_u, lp.winglet_angle, e_deg,
                            )
                        audits.append({"side": side_name, **res_g})
                        if not res_g["valid"]:
                            g_rs = res_g.get("reasons")
                            if isinstance(g_rs, list):
                                reasons.extend(str(r) for r in g_rs)
                candidate.metadata["gusset_audit"] = audits
                pat_g = getattr(folded_v2, "pattern", None)
                pat_faces_g = getattr(pat_g, "faces", ()) or ()
                max_orth_g = 0.0
                max_det_g = 0.0
                for pf in pat_faces_g:
                    rot_m = np.asarray(pf.rot, dtype=float)
                    if rot_m.shape == (3, 3):
                        max_orth_g = max(max_orth_g, float(np.linalg.norm(rot_m.T @ rot_m - np.eye(3), ord="fro")))
                        max_det_g = max(max_det_g, abs(float(np.linalg.det(rot_m)) - 1.0))
                tot_area_g = sum(float(getattr(ff, "area_m2", 0.0)) for ff in (getattr(folded_v2, "faces", ()) or ()))
                a4_area_m2 = 0.210 * 0.297
                area_rel_err_g = abs(tot_area_g - a4_area_m2) / a4_area_m2
                slit_gap_g = float(candidate.metadata.get("elevon_slit_gap_mm", 0.0) or 0.0)
                iso_ok = (max_orth_g < 1.0e-6) and (max_det_g < 1.0e-6) and (area_rel_err_g < 1.0e-3) and (slit_gap_g <= 1.0e-3)
                candidate.metadata["gusset_isometry"] = {
                    "valid": iso_ok,
                    "max_orth_err": max_orth_g,
                    "max_det_err": max_det_g,
                    "area_rel_err": area_rel_err_g,
                    "elevon_slit_gap_mm": slit_gap_g,
                }
                if not iso_ok:
                    reasons.append(
                        f"4-valent gusset 3D isometry violation: orth={max_orth_g:.2e}, det={max_det_g:.2e}, area_rel={area_rel_err_g:.2e}, slit_mm={slit_gap_g:.3f}"
                    )
            for cr in creases:
                if abs(float(getattr(cr, "angle_deg", 0.0))) <= 1.0e-3:
                    continue
                L_mm = math.hypot((cr.p1[0] - cr.p0[0]) * w_mm, (cr.p1[1] - cr.p0[1]) * h_mm)
                if min_crease_mm is None or L_mm < min_crease_mm:
                    min_crease_mm, min_crease_key = L_mm, str(getattr(cr, "key", ""))
            if min_crease_mm is not None and min_crease_mm < MIN_HAND_FOLD_CREASE_LENGTH_MM:
                reasons.append(
                    f"Hand-foldability violation: crease {min_crease_key} length {min_crease_mm:.2f} mm < min {MIN_HAND_FOLD_CREASE_LENGTH_MM:.1f} mm"
                )
            min_face_w_mm = None
            for face in getattr(folded_v2, "faces", ()) or ():
                pts = np.asarray(face.poly3d, dtype=float) * 1000.0
                if pts.shape[0] < 3:
                    continue
                p0 = pts[0]
                area = sum(0.5 * float(np.linalg.norm(np.cross(pts[i] - p0, pts[i + 1] - p0))) for i in range(1, pts.shape[0] - 1))
                max_e = max(float(np.linalg.norm(pts[(i + 1) % pts.shape[0]] - pts[i])) for i in range(pts.shape[0]))
                if max_e > 1.0e-9:
                    w_eq = 2.0 * area / max_e
                    if min_face_w_mm is None or w_eq < min_face_w_mm:
                        min_face_w_mm = w_eq
            if min_face_w_mm is not None and min_face_w_mm < MIN_HAND_FOLD_FACE_WIDTH_MM:
                reasons.append(
                    f"Hand-foldability violation: minimum panel/gusset width {min_face_w_mm:.2f} mm < min {MIN_HAND_FOLD_FACE_WIDTH_MM:.1f} mm"
                )

    return (len(reasons) == 0), reasons


class OrigamiAdapter:
    """Bridges parametric configs to OrigamiGenome and strictly audited folded geometry."""

    _GENE_BOUNDS: Dict[str, Tuple[float, float]] = {
        "nose.fold_count": (3.0, 6.0),
        "nose.taper_ratio": (0.45, 0.85),
        "nose.nose_length_ratio": (0.22, 0.55),
        "keel.keel_depth_ratio": (0.06, 0.14),
        "wing.wingspan_ratio": (0.55, 0.88),
        "wing.dihedral_deg": (-5.0, 15.0),
        "paper_gsm": (50.0, 160.0),
    }

    def __init__(self, compiler: Optional[ParametricOrigamiCompiler] = None, *, strict_v2: bool = False, allow_4valent_gusset: bool = False, domain_policy: str = "legacy") -> None:
        if domain_policy not in ("legacy", "clamp", "strict"):
            raise ValueError(f"Unsupported domain_policy={domain_policy!r}; expected 'clamp' or 'strict'")
        self.compiler = compiler or ParametricOrigamiCompiler()
        self.strict_v2 = bool(strict_v2)
        self.allow_4valent_gusset = bool(allow_4valent_gusset)
        self.domain_policy = str(domain_policy)


    @classmethod
    def validate_config_domain(cls, config: ParametricOrigamiConfig, policy: str = "clamp") -> Tuple[ParametricOrigamiConfig, List[str]]:
        if policy not in ("legacy", "clamp", "strict"):
            raise ValueError(f"Unsupported domain_policy={policy!r}")
        if policy == "legacy":
            return config, []
        from dataclasses import replace as _dc_replace
        clamped: List[str] = []
        checks = [
            ("nose.fold_count", float(config.nose.fold_count), 3.0, 6.0),
            ("nose.taper_ratio", float(config.nose.taper_ratio), 0.45, 0.85),
            ("nose.nose_length_ratio", float(config.nose.nose_length_ratio), 0.22, 0.55),
            ("keel.keel_depth_ratio", float(config.keel.keel_depth_ratio), 0.06, 0.14),
            ("wing.wingspan_ratio", float(config.wing.wingspan_ratio), 0.55, 0.88),
            ("wing.dihedral_deg", float(config.wing.dihedral_deg), -5.0, 15.0),
            ("paper_gsm", float(config.paper_gsm), 50.0, 160.0),
        ]
        vals: Dict[str, float] = {}
        for name, val, lo, hi in checks:
            if not math.isfinite(val):
                if policy == "strict":
                    raise ValueError(f"Out-of-domain non-finite gene {name}={val}")
                vals[name] = val
            elif val < lo or val > hi:
                if policy == "strict":
                    raise ValueError(f"Out-of-domain gene {name}={val} outside [{lo}, {hi}]")
                clamped.append(name)
                vals[name] = min(hi, max(lo, val))
            else:
                vals[name] = val
        if not clamped:
            return config, []
        out_cfg = _dc_replace(
            config,
            nose=_dc_replace(config.nose, fold_count=int(round(vals["nose.fold_count"])), taper_ratio=vals["nose.taper_ratio"], nose_length_ratio=vals["nose.nose_length_ratio"]),
            keel=_dc_replace(config.keel, keel_depth_ratio=vals["keel.keel_depth_ratio"]),
            wing=_dc_replace(config.wing, wingspan_ratio=vals["wing.wingspan_ratio"], dihedral_deg=vals["wing.dihedral_deg"]),
            paper_gsm=vals["paper_gsm"],
        )
        return out_cfg, clamped

    def compile_candidate(
        self,
        config: ParametricOrigamiConfig,
        candidate_id: Optional[str] = None,
        raise_on_failure: bool = False,
        include_macro: bool = True,
        **kwargs: Any,
    ) -> AircraftCandidate:
        """Compile a parametric config into a strictly validated AircraftCandidate."""
        cid = candidate_id or f"v3-cand-{uuid.uuid4().hex[:8]}"
        _policy = str(kwargs.get("domain_policy", self.domain_policy))
        config, _clamped_genes = self.validate_config_domain(config, policy=_policy)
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

        from milcy.origami.domain import SHEET_LENGTH_M
        from milcy.origami.layout import compute_origami_layout_params

        _use_v2 = bool(kwargs.get("strict_v2", self.strict_v2))
        _layout_phys = compute_origami_layout_params(config)
        _full_nose_len_m = max(1.0e-4, (1.0 - float(_layout_phys.eff_nose_v)) * SHEET_LENGTH_M)
        _actual_nose_len_m = max(1.0e-4, _full_nose_len_m / max(1, clamped_nose_fold_count)) if _use_v2 else _full_nose_len_m
        foldability = validate_crease_pattern_physics(
            steps=steps,
            paper_gsm=config.paper_gsm,
            nose_fold_count=clamped_nose_fold_count,
            nose_length_ratio=clamped_nose_length_ratio,
            actual_nose_length_m=_actual_nose_len_m,
        )

        geometry: Optional[AirframeGeometry] = None
        geometry_obj: Any = None
        fold_failed = False
        fold_error = None

        try:
            geometry_obj = fold_genome(genome, paper_gsm=config.paper_gsm)
            geometry = extract_airframe_geometry(
                geometry_obj,
                step_count=step_count,
                thickness_limit_ok=foldability.thickness_limit_ok,
                flat_foldable_ok=foldability.flat_foldable_ok,
            )
            raw_ballast_g = float(getattr(config.nose, "nose_ballast_g", 0.0))
            ballast_g = max(0.0, min(1.5, raw_ballast_g)) if math.isfinite(raw_ballast_g) else 0.0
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
            if hasattr(geometry_obj, "pattern"):
                _, _strict_gap_m, _strict_viols = check_uncut_continuity(
                    geometry_obj.pattern,
                    adjacency=getattr(geometry_obj, "_cached_adj_pairs", None),
                    allow_elevon_slit=False,
                )
                _slit_mm = max(
                    (
                        v[3]
                        for v in _strict_viols
                        if frozenset((v[0], v[1])) in _ELEVON_SLIT_PAIRS
                    ),
                    default=0.0,
                )
                candidate.metadata["elevon_slit_gap_mm"] = round(float(_slit_mm), 4)
        candidate.metadata["strict_v2"] = _use_v2
        _use_gusset = bool(kwargs.get("allow_4valent_gusset", self.allow_4valent_gusset))
        candidate.metadata["allow_4valent_gusset"] = _use_gusset
        candidate.metadata["domain_policy"] = _policy
        candidate.metadata["clamped_genes"] = _clamped_genes
        candidate.metadata["gallivan_effective_length_m"] = float(_actual_nose_len_m)
        if geometry_obj is not None:
            _layers_obj = getattr(geometry_obj, "layers", None)
            if _layers_obj is not None:
                candidate.metadata["max_layers"] = int(getattr(_layers_obj, "max_layers", 0) or 0)
            if hasattr(geometry_obj, "pattern") and hasattr(geometry_obj, "faces"):
                _hinge_hits = detect_hinge_layer_penetrations(geometry_obj.pattern, geometry_obj.faces, _layers_obj)
                candidate.metadata["hinge_penetrations"] = len(_hinge_hits)
                if _hinge_hits and geometry is not None:
                    geometry = replace(geometry, penetrations=int(geometry.penetrations) + len(_hinge_hits))
                    candidate.geometry = geometry
        candidate.metadata["foldability_reasons"] = list(foldability.reasons)
        if fold_failed:
            candidate.metadata["fold_failed"] = True
            candidate.metadata["fold_error"] = fold_error

        valid, reasons = validate_tier0(candidate, strict_v2=_use_v2, allow_4valent_gusset=_use_gusset)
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
        strict_v2: Optional[bool] = None,
        allow_4valent_gusset: Optional[bool] = None,
    ) -> Tuple[bool, List[str]]:
        """Validate candidate against Tier 0 filters."""
        return validate_tier0(
            candidate,
            thresholds=thresholds,
            strict_v2=self.strict_v2 if strict_v2 is None else strict_v2,
            allow_4valent_gusset=self.allow_4valent_gusset if allow_4valent_gusset is None else allow_4valent_gusset,
        )
