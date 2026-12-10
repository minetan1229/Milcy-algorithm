"""3D origami geometric validation, layer depth, centroid, inertia, and silhouette helpers.

Provides:
  - Kawasaki/Maekawa flat-foldable vertex validation
  - 3D polygon-polygon intersection detection (cross-penetration and coplanar overlap)
  - Signed layer depth & area-weighted 3D centroid calculation
  - FRD coordinate system inertia tensor transformation
  - Projected XZ silhouette planform area (overlap-free)
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

HAS_SHAPELY = importlib.util.find_spec("shapely") is not None

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]


# ---------------------------------------------------------------------------
# 1. Kawasaki & Maekawa theorem validation (flat-foldable interior vertex)
# ---------------------------------------------------------------------------
def validate_flat_foldable_vertex(
    sector_angles_rad: Sequence[float],
    assignments: Sequence[int],  # +1: Mountain, -1: Valley
    tol_rad: float = 1.0e-3,
) -> Tuple[bool, List[str]]:
    """Validate flat-foldability of an interior vertex.

    Checks:
    - Developability: sum of sector angles = 2π
    - Kawasaki theorem: sum of even-indexed angles = sum of odd-indexed angles = π
    - Maekawa theorem: |M - V| = 2
    """
    errors: List[str] = []
    n = len(sector_angles_rad)
    if n < 4 or n % 2 != 0:
        errors.append(f"flat-foldable interior vertex requires even degree >= 4, got {n}")
        return False, errors
    if len(assignments) != n:
        errors.append("assignments length must match sector_angles_rad")
        return False, errors

    if not (math.isfinite(float(tol_rad)) and float(tol_rad) >= 0.0):
        errors.append(f"invalid tolerance tol_rad={tol_rad}")
        return False, errors

    angles = [float(a) for a in sector_angles_rad]
    if any(not math.isfinite(a) or a <= 0.0 for a in angles):
        errors.append("all sector angles must be finite and strictly positive")
        return False, errors

    total_angle = sum(angles)
    if not (abs(total_angle - 2.0 * math.pi) <= tol_rad):
        errors.append(f"non-developable vertex: sum(theta)={math.degrees(total_angle):.2f} deg != 360")

    # Kawasaki: sum of alternating angles = π (180 degrees)
    # For flat-foldable vertex with even number of creases:
    # sum(theta_0, theta_2, ...) = sum(theta_1, theta_3, ...) = π
    even_sum = sum(angles[i] for i in range(0, n, 2))
    odd_sum = sum(angles[i] for i in range(1, n, 2))
    if not (abs(even_sum - math.pi) <= tol_rad and abs(odd_sum - math.pi) <= tol_rad):
        errors.append(f"Kawasaki violation: even sum={math.degrees(even_sum):.2f}, odd sum={math.degrees(odd_sum):.2f}, expected 180 each")

    if any(isinstance(a, bool) or not math.isfinite(float(a)) or float(a) == 0.0 for a in assignments):
        errors.append("Maekawa violation: all fold assignments must be finite and non-zero (+1/-1)")
    else:
        mv_diff = abs(sum(1 if float(a) > 0.0 else -1 for a in assignments))
        if mv_diff != 2:
            errors.append(f"Maekawa violation: |M - V|={mv_diff} != 2")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# 2. Accurate 3D polygon-polygon intersection detection
# ---------------------------------------------------------------------------
def _triangulate_convex(poly: Sequence[Vec3]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Triangulate a convex polygon (fan triangulation from vertex 0)."""
    pts = [np.asarray(p, dtype=np.float64) for p in poly]
    return [(pts[0], pts[i], pts[i + 1]) for i in range(1, len(pts) - 1)]


def _segment_triangle_intersect(
    p0: np.ndarray, p1: np.ndarray,
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
    eps: float = 1.0e-8,
) -> bool:
    """Möller–Trumbore ray-triangle intersection for segment (p0,p1) vs triangle (v0,v1,v2).

    Returns True iff the segment strictly pierces the triangle interior
    (not at edges/vertices, which are legitimate crease contacts).
    """
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    det = float(np.dot(e1, h))
    if abs(det) <= eps:
        return False
    inv_det = 1.0 / det
    s = p0 - v0
    u = float(np.dot(s, h)) * inv_det
    if u < -eps or u > 1.0 + eps:
        return False
    q = np.cross(s, e1)
    v = float(np.dot(d, q)) * inv_det
    if v < -eps or u + v > 1.0 + eps:
        return False
    t = float(np.dot(e2, q)) * inv_det
    return eps < t < 1.0 - eps


def _coplanar_polys_strict_overlap(
    poly_a: Sequence[Vec3], poly_b: Sequence[Vec3], normal: np.ndarray, eps: float = 1.0e-7
) -> bool:
    """Check strict area overlap of two coplanar convex polygons (SAT).

    Edge contacts (shared crease) are excluded by requiring positive overlap
    on all separating axes with epsilon margin.
    """
    n = normal / max(float(np.linalg.norm(normal)), 1.0e-12)
    # Build orthonormal basis in the plane
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    a2 = np.array([[float(np.dot(p, e1)), float(np.dot(p, e2))] for p in poly_a])
    b2 = np.array([[float(np.dot(p, e1)), float(np.dot(p, e2))] for p in poly_b])
    for poly in (a2, b2):
        m = len(poly)
        for i in range(m):
            edge = poly[(i + 1) % m] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            norm = float(np.linalg.norm(axis))
            if norm <= 1.0e-12:
                continue
            axis /= norm
            pa = a2 @ axis
            pb = b2 @ axis
            if float(pa.max()) <= float(pb.min()) + eps or float(pb.max()) <= float(pa.min()) + eps:
                return False
    return True


def panels_intersect_3d(
    poly_a: Sequence[Vec3], normal_a: Vec3,
    poly_b: Sequence[Vec3], normal_b: Vec3,
    eps: float = 1.0e-6,
) -> bool:
    """Detect 3D penetration between two panels.

    Catches:
    - Non-coplanar cross-penetration (edge piercing triangle)
    - Coplanar strict area overlap (+ cross overlap, not just edge contact)
    """
    if len(poly_a) < 3 or len(poly_b) < 3:
        return False
    nax, nay, naz = float(normal_a[0]), float(normal_a[1]), float(normal_a[2])
    nbx, nby, nbz = float(normal_b[0]), float(normal_b[1]), float(normal_b[2])
    na_len, nb_len = math.sqrt(nax * nax + nay * nay + naz * naz), math.sqrt(nbx * nbx + nby * nby + nbz * nbz)
    if na_len <= 1.0e-12 or nb_len <= 1.0e-12:
        return False
    nax, nay, naz = nax / na_len, nay / na_len, naz / na_len
    nbx, nby, nbz = nbx / nb_len, nby / nb_len, nbz / nb_len

    # 1. Exact O(|V|) all-vertex signed-distance plane-side rejection & coplanar check
    a0x, a0y, a0z = float(poly_a[0][0]), float(poly_a[0][1]), float(poly_a[0][2])
    db = [(float(p[0]) - a0x) * nax + (float(p[1]) - a0y) * nay + (float(p[2]) - a0z) * naz for p in poly_b]
    db_min, db_max = min(db), max(db)
    if db_min > eps or db_max < -eps:
        return False
    if db_min >= -eps and db_max <= eps:
        return _coplanar_polys_strict_overlap(poly_a, poly_b, np.array([nax, nay, naz], dtype=np.float64), eps=eps)
    b0x, b0y, b0z = float(poly_b[0][0]), float(poly_b[0][1]), float(poly_b[0][2])
    da = [(float(p[0]) - b0x) * nbx + (float(p[1]) - b0y) * nby + (float(p[2]) - b0z) * nbz for p in poly_a]
    if min(da) > eps or max(da) < -eps:
        return False

    # 2. Non-coplanar 3D penetration: segment vs triangle (both directions)
    tris_a = _triangulate_convex(poly_a)
    tris_b = _triangulate_convex(poly_b)
    pts_a = [np.asarray(p, dtype=np.float64) for p in poly_a]
    pts_b = [np.asarray(p, dtype=np.float64) for p in poly_b]

    for i in range(len(pts_a)):
        p0, p1 = pts_a[i], pts_a[(i + 1) % len(pts_a)]
        if any(_segment_triangle_intersect(p0, p1, v0, v1, v2) for v0, v1, v2 in tris_b):
            return True
    for i in range(len(pts_b)):
        p0, p1 = pts_b[i], pts_b[(i + 1) % len(pts_b)]
        if any(_segment_triangle_intersect(p0, p1, v0, v1, v2) for v0, v1, v2 in tris_a):
            return True
    return False


# ---------------------------------------------------------------------------
# 3. Layer depth sign fix & area-weighted CG / FRD inertia transform
# ---------------------------------------------------------------------------
def cluster_signed_depth(centroid: Vec3, lead_centroid: Vec3, ref_normal: Vec3) -> float:
    """Correct signed depth for layer assignment (origami_domain.assign_layers).

    Does NOT flip sign based on face.normal dot ref_normal. The depth is the
    projection of (centroid - lead_centroid) onto the cluster reference normal.
    A face that has been folded 180° (normal = -ref) but sits physically
    above the reference face will have positive depth and be assigned to
    a higher layer index.
    """
    return (
        (centroid[0] - lead_centroid[0]) * ref_normal[0]
        + (centroid[1] - lead_centroid[1]) * ref_normal[1]
        + (centroid[2] - lead_centroid[2]) * ref_normal[2]
    )


def area_weighted_centroid_3d(poly: Sequence[Vec3]) -> Tuple[Vec3, float]:
    """Compute exact area-weighted 3D centroid and area of a polygon.

    Uses cyclic-invariant signed 2D-projected Green's theorem (exact on convex and
    concave simple planar polygons) and falls back to 3D triangle fan for non-planar
    warped or self-intersecting quads.
    """
    n = len(poly)
    if n < 3:
        return (0.0, 0.0, 0.0), 0.0
    p0 = poly[0]
    p0x = float(p0[0])
    p0y = float(p0[1])
    p0z = float(p0[2])
    if n >= 4:
        pts = [(float(pt[0]), float(pt[1]), float(pt[2])) for pt in poly]
        nx = ny = nz = 0.0
        for i in range(n):
            ax, ay, az = pts[i]
            bx, by, bz = pts[(i + 1) % n]
            nx += (ay - by) * (az + bz)
            ny += (az - bz) * (ax + bx)
            nz += (ax - bx) * (ay + by)
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nlen > 1.0e-15:
            ux, uy, uz = nx / nlen, ny / nlen, nz / nlen
            scale = max(1.0e-6, max(math.sqrt((x - p0x) ** 2 + (y - p0y) ** 2 + (z - p0z) ** 2) for x, y, z in pts))
            max_dev = max(abs((x - p0x) * ux + (y - p0y) * uy + (z - p0z) * uz) for x, y, z in pts)
            if max_dev <= 1.0e-6 * scale:
                # Orthonormal basis (b1, b2) in the polygon plane
                if abs(ux) < 0.9:
                    b1x, b1y, b1z = 0.0, -uz, uy
                else:
                    b1x, b1y, b1z = uz, 0.0, -ux
                b1l = math.sqrt(b1x * b1x + b1y * b1y + b1z * b1z)
                b1x, b1y, b1z = b1x / b1l, b1y / b1l, b1z / b1l
                b2x = uy * b1z - uz * b1y
                b2y = uz * b1x - ux * b1z
                b2z = ux * b1y - uy * b1x
                pts2d = [((x - p0x) * b1x + (y - p0y) * b1y + (z - p0z) * b1z, (x - p0x) * b2x + (y - p0y) * b2y + (z - p0z) * b2z) for x, y, z in pts]
                a2 = cx2 = cy2 = 0.0
                for i in range(n):
                    x0, y0 = pts2d[i]
                    x1, y1 = pts2d[(i + 1) % n]
                    cr = x0 * y1 - x1 * y0
                    a2 += cr
                    cx2 += (x0 + x1) * cr
                    cy2 += (y0 + y1) * cr
                if abs(a2) > 1.0e-15:
                    inv6a = 1.0 / (3.0 * a2)
                    cu, cv = cx2 * inv6a, cy2 * inv6a
                    return (p0x + cu * b1x + cv * b2x, p0y + cu * b1y + cv * b2y, p0z + cu * b1z + cv * b2z), 0.5 * abs(a2)
    total_a = 0.0
    mx = 0.0
    my = 0.0
    mz = 0.0
    inv3 = 1.0 / 3.0
    for k in range(1, len(poly) - 1):
        p1 = poly[k]
        p2 = poly[k + 1]
        p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
        p2x, p2y, p2z = float(p2[0]), float(p2[1]), float(p2[2])
        e1x, e1y, e1z = p1x - p0x, p1y - p0y, p1z - p0z
        e2x, e2y, e2z = p2x - p0x, p2y - p0y, p2z - p0z
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        area = 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
        if area > 1.0e-15:
            total_a += area
            w = area * inv3
            mx += w * (p0x + p1x + p2x)
            my += w * (p0y + p1y + p2y)
            mz += w * (p0z + p1z + p2z)
    if total_a <= 1.0e-15:
        return (0.0, 0.0, 0.0), 0.0
    inv_a = 1.0 / total_a
    return (mx * inv_a, my * inv_a, mz * inv_a), total_a


def origami_to_frd_inertia(tensor_orig: Sequence[Sequence[float]]) -> Dict[str, float]:
    """Transform inertia tensor from origami frame to FRD frame.

    Origami frame: x=forward (nose), y=up, z=span (right wing)
    FRD frame:     x=forward, y=right, z=down

    Rotation: R = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    I_frd = R @ I_orig @ R.T
    """
    I = np.asarray(tensor_orig, dtype=np.float64)
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    I_frd = R @ I @ R.T
    return {
        "roll_inertia_kgm2": max(float(I_frd[0, 0]), 1.0e-12),   # I_xx (unchanged)
        "pitch_inertia_kgm2": max(float(I_frd[1, 1]), 1.0e-12),  # I_yy = old I_zz
        "yaw_inertia_kgm2": max(float(I_frd[2, 2]), 1.0e-12),    # I_zz = old I_yy
        "inertia_xy_kgm2": float(I_frd[0, 1]),
        "inertia_xz_kgm2": float(I_frd[0, 2]),
        "inertia_yz_kgm2": float(I_frd[1, 2]),
    }



# ---------------------------------------------------------------------------
# 6. Planform area with overlap removal (silhouette projection)
# ---------------------------------------------------------------------------
def planform_area_silhouette(faces: Sequence[Any]) -> float:
    """Compute true silhouette (projected) planform area by union of XZ projections.

    Uses shapely if available for exact polygon union with scale-adaptive precision
    snapping (preventing GEOS floating-point topology drops on overlapping origami
    layers), otherwise falls back to a grid-based approximation.
    """
    if HAS_SHAPELY:
        import shapely
        from shapely.geometry import Polygon
        from shapely.ops import unary_union

        polys = []
        min_x = float("inf")
        max_x = float("-inf")
        min_z = float("inf")
        max_z = float("-inf")
        for face in faces:
            if len(face.poly3d) < 3:
                continue
            # Project to XZ plane
            coords = [(float(p[0]), float(p[2])) for p in face.poly3d]
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area <= 1.0e-12:
                continue
            polys.append(poly)
            bx0, bz0, bx1, bz1 = poly.bounds
            if bx0 < min_x:
                min_x = bx0
            if bx1 > max_x:
                max_x = bx1
            if bz0 < min_z:
                min_z = bz0
            if bz1 > max_z:
                max_z = bz1
        if not polys:
            return 1.0e-9
        char_len = math.hypot(max_x - min_x, max_z - min_z)
        grid_snap = max(char_len * 1.0e-6, 1.0e-9)
        if hasattr(shapely, "union_all"):
            union = shapely.union_all(polys, grid_size=grid_snap)
        else:
            union = unary_union(polys)
        return max(float(union.area), 1.0e-9)
    else:
        return _planform_area_exact(faces)


def _planform_area_exact(faces: Sequence[Any]) -> float:
    """Exact XZ-projected polygon union area via vertical-slab sweep (no-shapely fallback)."""
    poly_edges: List[List[Tuple[float, float, float, float]]] = []
    all_edges: List[Tuple[float, float, float, float]] = []
    xs: List[float] = []
    for face in faces:
        poly = getattr(face, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        pts = [(float(p[0]), float(p[2])) for p in poly]
        edges: List[Tuple[float, float, float, float]] = []
        for i, (x1, y1) in enumerate(pts):
            x2, y2 = pts[(i + 1) % len(pts)]
            if x1 == x2:
                continue
            e = (x1, y1, x2, y2) if x1 < x2 else (x2, y2, x1, y1)
            edges.append(e)
            all_edges.append(e)
            xs.extend((e[0], e[2]))
        if edges:
            poly_edges.append(edges)
    if not poly_edges:
        return 1.0e-9

    for i, (x1, y1, x2, y2) in enumerate(all_edges):
        dx1, dy1 = x2 - x1, y2 - y1
        scale1 = abs(dx1) + abs(dy1)
        for x3, y3, x4, y4 in all_edges[i + 1 :]:
            if x2 <= x3 or x4 <= x1:
                continue
            dx2, dy2 = x4 - x3, y4 - y3
            denom = dx1 * dy2 - dy1 * dx2
            if abs(denom) <= max(scale1 * (abs(dx2) + abs(dy2)) * 1.0e-12, 1.0e-24):
                continue
            t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
            u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
            if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                xs.append(x1 + t * dx1)

    xs.sort()
    span = xs[-1] - xs[0]
    if span <= 1.0e-15:
        return 1.0e-9
    eps = span * 1.0e-12
    uniq_x = [xs[0]]
    for x in xs[1:]:
        if x - uniq_x[-1] > eps:
            uniq_x.append(x)

    total_area = 0.0
    for xa, xb in zip(uniq_x, uniq_x[1:]):
        xm = 0.5 * (xa + xb)
        intervals: List[Tuple[float, float]] = []
        for edges in poly_edges:
            ys = sorted(y1 + (y2 - y1) * (xm - x1) / (x2 - x1) for x1, y1, x2, y2 in edges if x1 < xm < x2)
            intervals.extend((ys[idx], ys[idx + 1]) for idx in range(0, len(ys) - 1, 2))
        if not intervals:
            continue
        intervals.sort()
        cur_lo, cur_hi = intervals[0]
        slab_len = 0.0
        for lo, hi in intervals[1:]:
            if lo <= cur_hi:
                cur_hi = max(cur_hi, hi)
            else:
                slab_len += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        total_area += (xb - xa) * (slab_len + cur_hi - cur_lo)
    return max(total_area, 1.0e-9)


def _planform_area_grid(faces: Sequence[Any], grid_size: int = 600) -> float:
    """Vectorized NumPy grid-based silhouette area approximation (fallback without shapely)."""
    if not faces:
        return 1.0e-9
    polys = [
        np.asarray([(p[0], p[2]) for p in f.poly3d], dtype=np.float64)
        for f in faces
        if len(f.poly3d) >= 3
    ]
    if not polys:
        return 1.0e-9
    all_pts = np.vstack(polys)
    min_x = float(np.min(all_pts[:, 0]))
    max_x = float(np.max(all_pts[:, 0]))
    min_z = float(np.min(all_pts[:, 1]))
    max_z = float(np.max(all_pts[:, 1]))
    if max_x <= min_x or max_z <= min_z:
        return 1.0e-9
    dx = (max_x - min_x) / grid_size
    dz = (max_z - min_z) / grid_size
    xs = min_x + (np.arange(grid_size, dtype=np.float64) + 0.5) * dx
    zs = min_z + (np.arange(grid_size, dtype=np.float64) + 0.5) * dz
    covered = np.zeros((grid_size, grid_size), dtype=bool)
    for poly in polys:
        px_min, px_max = float(np.min(poly[:, 0])), float(np.max(poly[:, 0]))
        pz_min, pz_max = float(np.min(poly[:, 1])), float(np.max(poly[:, 1]))
        ix0 = max(0, int(math.floor((px_min - min_x) / dx)))
        ix1 = min(grid_size, int(math.ceil((px_max - min_x) / dx)))
        iz0 = max(0, int(math.floor((pz_min - min_z) / dz)))
        iz1 = min(grid_size, int(math.ceil((pz_max - min_z) / dz)))
        if ix0 >= ix1 or iz0 >= iz1:
            continue
        sub_cov = covered[iz0:iz1, ix0:ix1]
        if bool(np.all(sub_cov)):
            continue
        gx = xs[ix0:ix1][None, :]
        gz = zs[iz0:iz1][:, None]
        inside = np.zeros((iz1 - iz0, ix1 - ix0), dtype=bool)
        n = len(poly)
        for i in range(n):
            x1, y1 = float(poly[i, 0]), float(poly[i, 1])
            x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
            if y1 == y2:
                continue
            cond_y = (y1 > gz) != (y2 > gz)
            if not bool(np.any(cond_y)):
                continue
            x_int = (x2 - x1) * (gz - y1) / (y2 - y1) + x1
            inside ^= cond_y & (gx < x_int)
        sub_cov |= inside
    return float(np.count_nonzero(covered)) * dx * dz


def _point_in_polygon_2d(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> bool:
    """Even-odd rule point-in-polygon test."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside

