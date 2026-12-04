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

    total_angle = sum(sector_angles_rad)
    if abs(total_angle - 2.0 * math.pi) > tol_rad:
        errors.append(f"non-developable vertex: sum(theta)={math.degrees(total_angle):.2f} deg != 360")

    # Kawasaki: sum of alternating angles = π (180 degrees)
    # For flat-foldable vertex with even number of creases:
    # sum(theta_0, theta_2, ...) = sum(theta_1, theta_3, ...) = π
    even_sum = sum(sector_angles_rad[i] for i in range(0, n, 2))
    odd_sum = sum(sector_angles_rad[i] for i in range(1, n, 2))
    if abs(even_sum - math.pi) > tol_rad or abs(odd_sum - math.pi) > tol_rad:
        errors.append(f"Kawasaki violation: even sum={math.degrees(even_sum):.2f}, odd sum={math.degrees(odd_sum):.2f}, expected 180 each")

    if any(a not in (-1, 1) for a in assignments):
        errors.append("Invalid crease assignment: every crease must be +1 (Mountain) or -1 (Valley)")
        return False, errors

    mv_diff = abs(sum(int(a) for a in assignments))
    if mv_diff != 2:
        errors.append(f"Maekawa violation: |M - V|={mv_diff} != 2")

    # Justin / Hull Big-Little-Big iterative crimp reduction (necessary & sufficient for single-vertex flat-foldability)
    if not errors:
        rem_a = [float(x) for x in sector_angles_rad]
        rem_s = [int(a) for a in assignments]
        while len(rem_a) > 2:
            m_len = len(rem_a)
            crimped = False
            for idx in range(m_len):
                prev_i = (idx - 1) % m_len
                next_i = (idx + 1) % m_len
                if rem_a[idx] <= rem_a[prev_i] + tol_rad and rem_a[idx] <= rem_a[next_i] + tol_rad:
                    if rem_s[idx] != rem_s[next_i]:
                        merged_ang = rem_a[prev_i] - rem_a[idx] + rem_a[next_i]
                        # Remove sector idx and its two bounding creases (idx, next_i), merging prev_i & next_i
                        if prev_i < idx < next_i:
                            new_a = rem_a[:prev_i] + [merged_ang] + rem_a[next_i + 1 :]
                            new_s = rem_s[:idx] + rem_s[next_i + 1 :]
                        elif idx == 0:
                            # prev_i = m_len - 1, next_i = 1
                            new_a = [merged_ang] + rem_a[2 : m_len - 1]
                            new_s = rem_s[2:]
                        else:
                            # idx == m_len - 1, prev_i = m_len - 2, next_i = 0
                            new_a = rem_a[1:prev_i] + [merged_ang]
                            new_s = rem_s[1:idx]
                        rem_a, rem_s = new_a, new_s
                        crimped = True
                        break
            if not crimped:
                errors.append("Big-Little-Big violation: local minimum sector bounded by same-sign creases causes self-intersection")
                break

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
    na = np.asarray(normal_a, dtype=np.float64)
    nb = np.asarray(normal_b, dtype=np.float64)

    # 1. Coplanar check
    if abs(float(np.dot(na, nb))) > 0.9999:
        plane_dist = abs(float(np.dot(np.asarray(poly_b[0]) - np.asarray(poly_a[0]), na)))
        if plane_dist <= eps:
            return _coplanar_polys_strict_overlap(poly_a, poly_b, na, eps=eps)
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
    """Compute exact area-weighted 3D centroid and area of a planar polygon.

    Uses triangle fan from vertex 0, weighting each triangle's centroid by its area.
    """
    if len(poly) < 3:
        return (0.0, 0.0, 0.0), 0.0
    p0 = np.asarray(poly[0], dtype=np.float64)
    total_a = 0.0
    moment = np.zeros(3, dtype=np.float64)
    for k in range(1, len(poly) - 1):
        p1 = np.asarray(poly[k], dtype=np.float64)
        p2 = np.asarray(poly[k + 1], dtype=np.float64)
        cross = np.cross(p1 - p0, p2 - p0)
        area = 0.5 * float(np.linalg.norm(cross))
        if area > 1.0e-15:
            total_a += area
            moment += area * ((p0 + p1 + p2) / 3.0)
    if total_a <= 1.0e-15:
        return (0.0, 0.0, 0.0), 0.0
    c = moment / total_a
    return (float(c[0]), float(c[1]), float(c[2])), total_a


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

    Uses shapely if available for exact polygon union, otherwise falls back to
    a grid-based approximation. This avoids double-counting overlapping layers.
    """
    if HAS_SHAPELY:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        polys = []
        for face in faces:
            if len(face.poly3d) < 3:
                continue
            # Project to XZ plane
            coords = [(p[0], p[2]) for p in face.poly3d]
            poly = Polygon(coords)
            if poly.is_valid and poly.area > 1.0e-12:
                polys.append(poly)
        if not polys:
            return 1.0e-9
        union = unary_union(polys)
        return max(float(union.area), 1.0e-9)
    else:
        return _planform_area_grid(faces)


def _planform_area_grid(faces: Sequence[Any], grid_size: int = 400) -> float:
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

