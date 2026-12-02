"""Corrected geometric validation functions for the origami pipeline.

This module provides fixed implementations for:
1. Kawasaki/Maekawa theorem validation for flat-foldable vertices
2. Accurate 3D polygon-polygon intersection detection (including cross-penetration and coplanar overlap)
3. Correct layer depth calculation (fixing 180-degree flip sign bug)
4. Area-weighted 3D centroid calculation
5. FRD coordinate system inertia tensor transformation
6. Orthotropic stiffness using Classical Lamination Theory (4th-order compliance tensor)
7. Inextensible elastica cantilever tip deflection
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

    mv_diff = abs(sum(1 if a > 0 else -1 for a in assignments))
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
    if u <= eps or u >= 1.0 - eps:
        return False
    q = np.cross(s, e1)
    v = float(np.dot(d, q)) * inv_det
    if v <= eps or u + v >= 1.0 - eps:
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

    # 3. Plane-plane intersection line clipping catches full-width orthogonal crossings
    # where boundary edges coincide without any vertex strictly inside the other polygon.
    line_dir = np.cross(na, nb)
    dir_len = float(np.linalg.norm(line_dir))
    if dir_len > 1.0e-7:
        ld = line_dir / dir_len
        da = float(np.dot(na, pts_a[0]))
        db = float(np.dot(nb, pts_b[0]))
        p_line = np.cross(da * nb - db * na, line_dir) / (dir_len * dir_len)

        def _clip_interval(pts: list, n_other: np.ndarray, d_other: float):
            ts = []
            m = len(pts)
            for idx in range(m):
                u = pts[idx]
                v = pts[(idx + 1) % m]
                su = float(np.dot(n_other, u)) - d_other
                sv = float(np.dot(n_other, v)) - d_other
                if abs(su) <= eps:
                    ts.append(float(np.dot(u - p_line, ld)))
                if (su > eps and sv < -eps) or (su < -eps and sv > eps):
                    frac = su / (su - sv)
                    hit = u + (v - u) * frac
                    ts.append(float(np.dot(hit - p_line, ld)))
            if len(ts) < 2:
                return None
            return (min(ts), max(ts))

        int_a = _clip_interval(pts_a, nb, db)
        int_b = _clip_interval(pts_b, na, da)
        if int_a is not None and int_b is not None:
            lo = max(int_a[0], int_b[0])
            hi = min(int_a[1], int_b[1])
            if hi - lo > max(eps * 10.0, 1.0e-4):
                mid_pt = p_line + ld * (0.5 * (lo + hi))
                def _on_boundary(pt: np.ndarray, pts: list) -> bool:
                    for idx in range(len(pts)):
                        u = pts[idx]
                        v = pts[(idx + 1) % len(pts)]
                        uv = v - u
                        l2 = float(np.dot(uv, uv))
                        if l2 <= 1.0e-18:
                            continue
                        proj = max(0.0, min(1.0, float(np.dot(pt - u, uv)) / l2))
                        if float(np.linalg.norm(pt - (u + uv * proj))) <= max(eps * 5.0, 5.0e-4):
                            return True
                    return False
                if not (_on_boundary(mid_pt, pts_a) and _on_boundary(mid_pt, pts_b)):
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
# 4. Orthotropic stiffness via Classical Lamination Theory (4th-order)
# ---------------------------------------------------------------------------
def orthotropic_spanwise_modulus(
    e_md_pa: float,
    anisotropy_ratio: float,
    grain_angle_deg: float,
    nu_md_cd: float = 0.25,
) -> float:
    """Compute effective Young's modulus in the wing spanwise direction.

    Uses the full 4th-order compliance tensor transformation for orthotropic
    materials (Classical Lamination Theory):
        1/E(φ) = cos⁴φ/E_MD + (1/G_12 - 2ν_12/E_MD) sin²φ cos²φ + sin⁴φ/E_CD

    Args:
        e_md_pa: Young's modulus in machine direction (MD) [Pa]
        anisotropy_ratio: E_MD / E_CD (typically 1.5–2.2)
        grain_angle_deg: Angle of MD relative to aircraft x-axis (forward).
                         0° = MD along fuselage, 90° = MD along span.
        nu_md_cd: Poisson's ratio ν_MD,CD (typical ~0.25)

    Returns:
        Effective Young's modulus in the spanwise (bending) direction [Pa].

    Note: Wing bending stress acts along the span (z-axis in origami frame).
          The angle φ in the formula is the angle between the span direction
          and the material MD direction. If grain_angle_deg=0 (MD along x),
          then φ = 90° for spanwise bending.
    """
    e_cd = e_md_pa / max(anisotropy_ratio, 1.0)
    # Poisson's ratio in the transverse direction
    nu_cd_md = nu_md_cd * (e_cd / e_md_pa)
    # In-plane shear modulus approximation (Campbell)
    g_12 = math.sqrt(e_md_pa * e_cd) / (2.0 * (1.0 + math.sqrt(max(nu_md_cd * nu_cd_md, 0.0))))

    # Spanwise direction is +90° from fuselage forward (x-axis)
    phi = math.radians(grain_angle_deg + 90.0)
    c, s = math.cos(phi), math.sin(phi)
    inv_e = (c**4) / e_md_pa + (1.0 / g_12 - 2.0 * nu_md_cd / e_md_pa) * (s**2) * (c**2) + (s**4) / e_cd
    return 1.0 / max(inv_e, 1.0e-30)


# ---------------------------------------------------------------------------
# 5. Inextensible elastica cantilever tip deflection
# ---------------------------------------------------------------------------
def elastica_cantilever_tip(
    semispan_m: float,
    uniform_line_load_npm: float,
    ei_nm2: float,
    n_steps: int = 80,
    follower_load: bool = False,
) -> Tuple[float, float, float]:
    """Compute tip deflection of an inextensible elastica cantilever.

    Boundary conditions:
    - Root (s=0): θ=0 (clamped)
    - Tip (s=L): M(L)=0, N_x(L)=0 (free end, no axial force)

    The elastica equations ensure inextensibility: sqrt(z_tip² + y_tip²) ≤ L

    Args:
        semispan_m: Half-span length L [m]
        uniform_line_load_npm: Distributed load w [N/m] (lift per unit span)
        ei_nm2: Bending stiffness EI [N·m²]
        n_steps: Integration steps (default 80)

    Returns:
        (z_tip, y_tip, theta_tip_rad) where z is along the original span axis
        and y is the out-of-plane deflection. z_tip < L due to foreshortening.
    """
    L = max(float(semispan_m), 1.0e-6)
    ei = max(float(ei_nm2), 1.0e-15)
    w = float(uniform_line_load_npm)
    n = max(8, int(n_steps))
    if abs(w) < 1.0e-15:
        return L, 0.0, 0.0

    ds = L / n
    # Solve the true nonlinear inextensible elastica BVP:
    #   d(theta)/ds = M(s) / EI,  dM/ds = -w * (L - s) * cos(theta(s))
    #   (equivalently M(s) = integral_s^L w * (z(xi) - z(s)) dxi)
    #   theta(0) = 0, M(L) = 0, dz/ds = cos(theta), dy/ds = sin(theta)
    # via under-relaxed fixed-point iteration on theta(s).
    theta = np.zeros(n + 1, dtype=np.float64)
    z = np.linspace(0.0, L, n + 1, dtype=np.float64)
    y = np.zeros(n + 1, dtype=np.float64)
    max_theta = math.pi * 0.499

    for _ in range(60):
        z_mid = 0.5 * (z[:-1] + z[1:])
        if follower_load:
            # Normal follower aerodynamic lift f_n(xi) = w * (-sin(theta(xi)), cos(theta(xi)))
            # Exact moment M(s_i) = sum_{j>=i} [(z_j - z_i) * w*cos(th_j) + (y_j - y_i) * w*sin(th_j)] * ds
            y_mid = 0.5 * (y[:-1] + y[1:])
            th_m = 0.5 * (theta[:-1] + theta[1:])
            fy = w * ds * np.cos(th_m)
            fz = -w * ds * np.sin(th_m)
            fy_tail = np.cumsum(fy[::-1])[::-1]
            fz_tail = np.cumsum(fz[::-1])[::-1]
            z_fy_tail = np.cumsum((z_mid * fy)[::-1])[::-1]
            y_fz_tail = np.cumsum((y_mid * fz)[::-1])[::-1]
            moment = (z_fy_tail - z[:-1] * fy_tail) - (y_fz_tail - y[:-1] * fz_tail)
        else:
            # Dead vertical load: M(s_i) = sum_{j>=i} w * (z_mid_j - z_i) * ds
            load_tail = w * ds * np.arange(n, 0, -1, dtype=np.float64)
            z_load_tail = np.cumsum((w * ds * z_mid)[::-1])[::-1]
            moment = z_load_tail - z[:-1] * load_tail
        moment_end = np.append(moment, 0.0)
        kappa_mid = 0.5 * (moment_end[:-1] + moment_end[1:]) / ei

        theta_new = np.zeros(n + 1, dtype=np.float64)
        theta_new[1:] = np.clip(np.cumsum(kappa_mid * ds), -max_theta, max_theta)

        diff = float(np.max(np.abs(theta_new - theta)))
        # Adaptive under-relaxation for large-deflection stability
        omega = 0.45 if diff > 0.1 else 0.65
        theta = (1.0 - omega) * theta + omega * theta_new

        theta_mid = 0.5 * (theta[:-1] + theta[1:])
        z[0] = 0.0
        y[0] = 0.0
        z[1:] = np.cumsum(np.cos(theta_mid) * ds)
        y[1:] = np.cumsum(np.sin(theta_mid) * ds)
        if diff < 1.0e-7:
            break

    return float(z[-1]), float(y[-1]), float(theta[-1])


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
    """Grid-based silhouette area approximation (fallback without shapely)."""
    if not faces:
        return 1.0e-9
    # Find bounds
    min_x = min(p[0] for f in faces for p in f.poly3d)
    max_x = max(p[0] for f in faces for p in f.poly3d)
    min_z = min(p[2] for f in faces for p in f.poly3d)
    max_z = max(p[2] for f in faces for p in f.poly3d)
    if max_x <= min_x or max_z <= min_z:
        return 1.0e-9
    dx = (max_x - min_x) / grid_size
    dz = (max_z - min_z) / grid_size
    # Track covered cells to avoid double-counting overlapping layers
    covered = [[False] * grid_size for _ in range(grid_size)]
    count = 0
    for face in faces:
        if len(face.poly3d) < 3:
            continue
        poly_2d = [(p[0], p[2]) for p in face.poly3d]
        for ix in range(grid_size):
            x = min_x + (ix + 0.5) * dx
            for iz in range(grid_size):
                if covered[iz][ix]:
                    continue
                z = min_z + (iz + 0.5) * dz
                if _point_in_polygon_2d(x, z, poly_2d):
                    covered[iz][ix] = True
                    count += 1
    return count * dx * dz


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

