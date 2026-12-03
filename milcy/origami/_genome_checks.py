"""Origami 3D self-penetration detection and hand-grip feasibility filter."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from milcy.origami._genome_models import (
    GenomeGeometry,
    GripReport,
    GripThresholds,
)
from milcy.origami.domain import (
    LAYER_PITCH_M,
    CreasePattern,
    FoldedFace,
    Vec3,
)

# --------------------------------------------------------------------------
# Self intersection
# --------------------------------------------------------------------------
def _segment_distance(p: Vec3, q: Vec3) -> float:
    dx = q[0] - p[0]
    dy = q[1] - p[1]
    dz = q[2] - p[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _point_in_polygon3d(point: Vec3, polygon: Sequence[Vec3], normal: Vec3, eps: float) -> bool:
    """Is ``point`` *strictly* inside the planar polygon ``polygon``?

    A point that sits on the boundary does not count: two panels that share a
    crease touch along their common edge, and that is not a penetration.
    """
    if len(polygon) < 3:
        return False
    distance = abs(
        normal[0] * (point[0] - polygon[0][0])
        + normal[1] * (point[1] - polygon[0][1])
        + normal[2] * (point[2] - polygon[0][2])
    )
    if distance > eps:
        return False
    # Project onto the plane of the polygon and use the even-odd rule.
    axis = _dominant_axis(normal)
    if axis == 0:
        px, py = point[1], point[2]
        coords = [(vertex[1], vertex[2]) for vertex in polygon]
    elif axis == 1:
        px, py = point[0], point[2]
        coords = [(vertex[0], vertex[2]) for vertex in polygon]
    else:
        px, py = point[0], point[1]
        coords = [(vertex[0], vertex[1]) for vertex in polygon]
    for index in range(len(coords)):
        ax, ay = coords[index]
        bx, by = coords[(index + 1) % len(coords)]
        if _point_segment_distance_2d(px, py, ax, ay, bx, by) <= eps:
            return False
    inside = False
    count = len(coords)
    for index in range(count):
        ax, ay = coords[index]
        bx, by = coords[(index + 1) % count]
        if (ay > py) != (by > py):
            t = (py - ay) / (by - ay) if abs(by - ay) > 1.0e-18 else 0.0
            if px < ax + t * (bx - ax):
                inside = not inside
    return inside


def _point_segment_distance_2d(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    """Distance from a point to a segment in the plane."""
    dx = bx - ax
    dy = by - ay
    length2 = dx * dx + dy * dy
    if length2 < 1.0e-24:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / length2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _dominant_axis(normal: Vec3) -> int:
    ax, ay, az = abs(normal[0]), abs(normal[1]), abs(normal[2])
    if ax >= ay and ax >= az:
        return 0
    if ay >= az:
        return 1
    return 2


def _segments_cross(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3, eps: float) -> bool:
    """Do the two segments cross *through* each other?

    Collinear (overlapping) segments do **not** count: two panels that share
    a crease meet exactly along their common edge, and that is a legitimate
    touch, not a penetration.  Only a proper crossing - the segments meet in
    the interior of both - is a penetration.
    """
    d1 = (q1[0] - p1[0], q1[1] - p1[1], q1[2] - p1[2])
    d2 = (q2[0] - p2[0], q2[1] - p2[1], q2[2] - p2[2])
    r = (p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2])
    a = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]
    b = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]
    c = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2]
    d = d1[0] * r[0] + d1[1] * r[1] + d1[2] * r[2]
    e = d2[0] * r[0] + d2[1] * r[1] + d2[2] * r[2]
    denom = a * c - b * b
    if abs(denom) <= 1.0e-18:
        # Parallel or collinear: a shared crease edge, not a crossing.
        return False
    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    margin = 1.0e-9
    if not (margin <= s <= 1.0 - margin and margin <= t <= 1.0 - margin):
        return False
    # The closest approach has to be a *common* point.  Two skew segments
    # that merely pass near each other have closest-approach parameters in
    # the interior of both segments without ever meeting.
    cx = (p1[0] + s * d1[0]) - (p2[0] + t * d2[0])
    cy = (p1[1] + s * d1[1]) - (p2[1] + t * d2[1])
    cz = (p1[2] + s * d1[2]) - (p2[2] + t * d2[2])
    return math.sqrt(cx * cx + cy * cy + cz * cz) <= eps


def _separated_polygons(
    geometry: GenomeGeometry,
    alpha: float = 1.0,
) -> Dict[int, List[Vec3]]:
    """The panel polygons with the layer stack separated.

    In the raw folded geometry the layers of a stack are exactly coplanar -
    the paper is infinitely thin there.  The solid separates them by the
    layer pitch, so the self-intersection test has to run on the separated
    polygons, otherwise every legitimate stack would be reported as the
    paper passing through itself.
    """
    separation = LAYER_PITCH_M * max(alpha, 0.0)
    polygons: Dict[int, List[Vec3]] = {}
    for face in geometry.faces:
        reference = geometry.layers.reference.get(face.fid, (0.0, 0.0, 1.0))
        amount = geometry.layers.index.get(face.fid, 0) * separation
        dx = reference[0] * amount
        dy = reference[1] * amount
        dz = reference[2] * amount
        polygons[face.fid] = [
            (p[0] + dx, p[1] + dy, p[2] + dz) for p in face.poly3d
        ]
    return polygons


def detect_penetrations(
    faces: Sequence[FoldedFace],
    adjacency: Optional[Iterable[Tuple[int, int]]] = None,
    tolerance: float = 1.0e-6,
    polygons: Optional[Dict[int, List[Vec3]]] = None,
) -> List[Dict[str, Any]]:
    """Find the panels that pass through each other.

    Two panels that share a crease legitimately touch, so they are skipped.
    Everything else is tested for a real intersection: an edge crossing an
    edge, or one panel's corner inside the other.  A folded sheet that
    intersects itself cannot be produced by a pair of hands, so it is an
    invalid geometry.
    """
    adjacent: set = set()
    for pair in adjacency or ():
        adjacent.add((min(int(pair[0]), int(pair[1])), max(int(pair[0]), int(pair[1]))))

    def outline(face: FoldedFace) -> List[Vec3]:
        if polygons is not None:
            return polygons.get(face.fid, list(face.poly3d))
        return list(face.poly3d)

    count = len(faces)
    radius = [0.0] * count
    centers: List[Vec3] = [(0.0, 0.0, 0.0)] * count
    for index, face in enumerate(faces):
        points = outline(face)
        if not points:
            radius[index] = 0.0
            continue
        cx = sum(point[0] for point in points) / len(points)
        cy = sum(point[1] for point in points) / len(points)
        cz = sum(point[2] for point in points) / len(points)
        centers[index] = (cx, cy, cz)
        radius[index] = max(
            math.sqrt(
                (point[0] - cx) ** 2 + (point[1] - cy) ** 2 + (point[2] - cz) ** 2
            )
            for point in points
        )

    hits: List[Dict[str, Any]] = []
    for i in range(count):
        face_i = faces[i]
        poly_i = outline(face_i)
        if len(poly_i) < 3:
            continue
        ci = centers[i]
        for j in range(i + 1, count):
            face_j = faces[j]
            poly_j = outline(face_j)
            if len(poly_j) < 3:
                continue
            fid_pair = (min(int(face_i.fid), int(face_j.fid)), max(int(face_i.fid), int(face_j.fid)))
            if fid_pair in adjacent:
                continue
            # Cheap rejection on the bounding spheres using active (possibly separated) outlines.
            cj = centers[j]
            distance = math.sqrt(
                (ci[0] - cj[0]) ** 2
                + (ci[1] - cj[1]) ** 2
                + (ci[2] - cj[2]) ** 2
            )
            if distance > radius[i] + radius[j] + tolerance:
                continue
            if _panels_intersect(face_i, face_j, poly_i, poly_j, tolerance):
                hits.append(
                    {
                        "face_a": int(face_i.fid),
                        "face_b": int(face_j.fid),
                        "group_a": face_i.group,
                        "group_b": face_j.group,
                    }
                )
    return hits


def _segment_pierces_polygon(
    p1: Vec3,
    p2: Vec3,
    poly: Sequence[Vec3],
    normal: Vec3,
    tolerance: float,
) -> bool:
    """Test whether segment (p1, p2) pierces strictly through the interior of poly."""
    if len(poly) < 3:
        return False
    v0 = poly[0]
    d1 = normal[0] * (p1[0] - v0[0]) + normal[1] * (p1[1] - v0[1]) + normal[2] * (p1[2] - v0[2])
    d2 = normal[0] * (p2[0] - v0[0]) + normal[1] * (p2[1] - v0[1]) + normal[2] * (p2[2] - v0[2])
    if (d1 > tolerance and d2 < -tolerance) or (d1 < -tolerance and d2 > tolerance):
        denom = d1 - d2
        if abs(denom) > 1.0e-12:
            t = d1 / denom
            if 1.0e-5 < t < 1.0 - 1.0e-5:
                pierce_pt: Vec3 = (
                    p1[0] + t * (p2[0] - p1[0]),
                    p1[1] + t * (p2[1] - p1[1]),
                    p1[2] + t * (p2[2] - p1[2]),
                )
                return _point_in_polygon3d(pierce_pt, poly, normal, tolerance)
    return False


def _panels_intersect(
    face_a: FoldedFace,
    face_b: FoldedFace,
    poly_a: Sequence[Vec3],
    poly_b: Sequence[Vec3],
    tolerance: float,
) -> bool:
    """Does one panel pass through the other?

    The unambiguous test is **containment**: a corner of one panel that lies
    strictly inside the other panel means the paper of the first one is
    inside the second one, which no pair of hands can produce.
    """
    for point in poly_a:
        if _point_in_polygon3d(point, poly_b, face_b.normal, tolerance):
            return True
    for point in poly_b:
        if _point_in_polygon3d(point, poly_a, face_a.normal, tolerance):
            return True
    # Test proper 3D edge-through-polygon piercing for non-parallel faces (catches X-crossings
    # missed by vertex-containment alone while avoiding false positives on flat-stacked parallel plies).
    n_a, n_b = len(poly_a), len(poly_b)
    ndot = abs(
        face_a.normal[0] * face_b.normal[0]
        + face_a.normal[1] * face_b.normal[1]
        + face_a.normal[2] * face_b.normal[2]
    )
    if ndot < 0.995:
        pierce_tol = max(tolerance, 1.6e-3)
        for i in range(n_a):
            if _segment_pierces_polygon(poly_a[i], poly_a[(i + 1) % n_a], poly_b, face_b.normal, pierce_tol):
                return True
        for j in range(n_b):
            if _segment_pierces_polygon(poly_b[j], poly_b[(j + 1) % n_b], poly_a, face_a.normal, pierce_tol):
                return True
    return False


def _centroid(points: Sequence[Vec3]) -> Vec3:
    count = len(points)
    return (
        sum(point[0] for point in points) / count,
        sum(point[1] for point in points) / count,
        sum(point[2] for point in points) / count,
    )


# --------------------------------------------------------------------------
# The grip filter
# --------------------------------------------------------------------------
def adjacent_panel_pairs(pattern: CreasePattern | Sequence[FoldedFace]) -> List[Tuple[int, int]]:
    """The panel pairs that share a crease and therefore touch legitimately.

    Also detects flat-sheet shared collinear edge segments (T-junctions,
    split faces, symmetric creases) across all face pairs in pattern.faces.
    """
    faces = list(pattern.faces) if hasattr(pattern, 'faces') else list(pattern)
    pairs: set = set()
    for face in faces:
        for link in getattr(face, "links", ()):
            if link.neighbour_fid >= 0:
                pairs.add(
                    (min(face.fid, link.neighbour_fid), max(face.fid, link.neighbour_fid))
                )

    n = len(faces)
    if n < 2:
        return sorted(pairs)

    tol = 1.0e-6
    tol_edge = 1.0e-9
    tol_seg = 1.0e-6

    flat_coords: List[List[Tuple[float, float]]] = []
    aabbs = []
    for face in faces:
        poly = face.poly3d
        if len(poly) < 2:
            flat_coords.append([])
            aabbs.append((math.inf, math.inf, -math.inf, -math.inf))
            continue
        r = getattr(face, "rot", None)
        t = getattr(face, "trans", None)
        if r is None or t is None:
            flat_coords.append([])
            aabbs.append((math.inf, math.inf, -math.inf, -math.inf))
            continue
        r00, r10, r20 = r[0][0], r[1][0], r[2][0]
        r02, r12, r22 = r[0][2], r[1][2], r[2][2]
        t0, t1, t2 = t[0], t[1], t[2]
        pts2d = []
        min_x = math.inf
        min_z = math.inf
        max_x = -math.inf
        max_z = -math.inf
        for pt in poly:
            dx = pt[0] - t0
            dy = pt[1] - t1
            dz = pt[2] - t2
            lx = r00 * dx + r10 * dy + r20 * dz
            lz = r02 * dx + r12 * dy + r22 * dz
            pts2d.append((lx, lz))
            if lx < min_x:
                min_x = lx
            if lx > max_x:
                max_x = lx
            if lz < min_z:
                min_z = lz
            if lz > max_z:
                max_z = lz
        flat_coords.append(pts2d)
        aabbs.append((min_x, min_z, max_x, max_z))

    for i in range(n):
        fi = faces[i]
        poly_i = flat_coords[i]
        if len(poly_i) < 2:
            continue
        min_x_i, min_z_i, max_x_i, max_z_i = aabbs[i]
        for j in range(i + 1, n):
            fj = faces[j]
            fid_pair = (min(fi.fid, fj.fid), max(fi.fid, fj.fid))
            if fid_pair in pairs:
                continue
            min_x_j, min_z_j, max_x_j, max_z_j = aabbs[j]
            if (max_x_i + tol < min_x_j or max_x_j + tol < min_x_i or
                max_z_i + tol < min_z_j or max_z_j + tol < min_z_i):
                continue
            poly_j = flat_coords[j]
            if len(poly_j) < 2:
                continue
            found = False
            for a_idx in range(len(poly_i)):
                a0 = poly_i[a_idx]
                a1 = poly_i[(a_idx + 1) % len(poly_i)]
                ux = a1[0] - a0[0]
                uz = a1[1] - a0[1]
                len_a = math.hypot(ux, uz)
                if len_a <= tol_edge:
                    continue
                dx = ux / len_a
                dz = uz / len_a
                for b_idx in range(len(poly_j)):
                    b0 = poly_j[b_idx]
                    b1 = poly_j[(b_idx + 1) % len(poly_j)]
                    if abs(dx * (b0[1] - a0[1]) - dz * (b0[0] - a0[0])) > tol:
                        continue
                    if abs(dx * (b1[1] - a0[1]) - dz * (b1[0] - a0[0])) > tol:
                        continue
                    t0 = dx * (b0[0] - a0[0]) + dz * (b0[1] - a0[1])
                    t1 = dx * (b1[0] - a0[0]) + dz * (b1[1] - a0[1])
                    overlap = min(len_a, max(t0, t1)) - max(0.0, min(t0, t1))
                    if overlap > tol_seg:
                        pairs.add(fid_pair)
                        found = True
                        break
                if found:
                    break
    return sorted(pairs)


def evaluate_grip(
    geometry: GenomeGeometry,
    thresholds: Optional[GripThresholds] = None,
    penetrations: Optional[Sequence[Dict[str, Any]]] = None,
) -> GripReport:
    """Decide whether the folded sheet can actually be thrown by hand.

    The grip is not a single point but a **section** of the body: a finger
    pinches the paper where it is doubled, under the centre line.  The
    central slab of the folded sheet is therefore cut into longitudinal
    stations, and a station belongs to the grip when at least
    ``min_grip_layers`` layers of paper cover it.

    Three conditions have to hold:

    1. a **grip** exists: the grip stations are deep enough to pinch
       (the vertical extent of the layers), long enough to hold and thick
       enough to push against,
    2. the **centre of gravity** lies inside the fore/aft range of that
       grip, so the aeroplane balances on the hand instead of tipping over,
    3. the paper does **not** pass through itself.

    A failure is not fatal, it is a penalty: the report carries a numeric
    penalty and a bounded fitness so a genetic algorithm can still climb
    towards a valid geometry.
    """
    limits = thresholds or GripThresholds()
    faces = geometry.faces
    hits = (
        list(penetrations)
        if penetrations is not None
        else detect_penetrations(
            faces,
            adjacent_panel_pairs(geometry.pattern),
            polygons=_separated_polygons(geometry),
        )
    )

    reasons: List[str] = []
    penalty = 0.0

    half_width = max(limits.grip_half_width_m, 1.0e-6)
    central = [face for face in faces if abs(face.centroid3d[2]) <= half_width]
    outer = [face for face in faces if abs(face.centroid3d[2]) > half_width]

    # The stations of the central slab: the fore/aft extent of every panel.
    edges: set = set()
    spans: List[Tuple[float, float, FoldedFace]] = []
    for face in central:
        if not face.poly3d:
            continue
        xs = [point[0] for point in face.poly3d]
        low, high = min(xs), max(xs)
        if high - low <= 1.0e-9:
            continue
        spans.append((low, high, face))
        edges.add(low)
        edges.add(high)

    stations = sorted(edges)
    grip_intervals: List[Tuple[float, float]] = []
    grip_height = 0.0
    grip_layers = 0
    for index in range(len(stations) - 1):
        start, end = stations[index], stations[index + 1]
        middle = 0.5 * (start + end)
        covering = [
            face
            for low, high, face in spans
            if low - 1.0e-9 <= middle <= high + 1.0e-9
        ]
        if not covering:
            continue
        layers = len(covering)
        # Measure actual cross-section height at x = middle (not distant polygon vertices)
        ys: List[float] = []
        for face in covering:
            pts = face.poly3d
            n_pts = len(pts)
            for k in range(n_pts):
                pa = pts[k]
                pb = pts[(k + 1) % n_pts]
                if abs(pa[0] - middle) <= 1.0e-9:
                    ys.append(pa[1])
                if (pa[0] < middle < pb[0]) or (pb[0] < middle < pa[0]):
                    t = (middle - pa[0]) / (pb[0] - pa[0])
                    ys.append(pa[1] + t * (pb[1] - pa[1]))
        if not ys:
            ys = [point[1] for face in covering for point in face.poly3d]
        height = max(ys) - min(ys)
        if layers >= limits.min_grip_layers:
            grip_intervals.append((start, end))
            grip_height = max(grip_height, height)
            grip_layers = max(grip_layers, layers)

    if grip_intervals:
        grip_x_min = min(interval[0] for interval in grip_intervals)
        grip_x_max = max(interval[1] for interval in grip_intervals)
        grip_length = sum(interval[1] - interval[0] for interval in grip_intervals)
    else:
        grip_x_min = 0.0
        grip_x_max = 0.0
        grip_length = 0.0

    if not central:
        reasons.append("no-central-section")
        penalty += 100.0
    elif not outer:
        reasons.append("no-wing")
        penalty += 50.0
    if not grip_intervals:
        reasons.append("no-grip")
        penalty += 100.0
    else:
        if grip_height < limits.min_grip_height_m:
            reasons.append("grip-too-shallow")
            penalty += 100.0 * (1.0 - grip_height / max(limits.min_grip_height_m, 1.0e-9))
        if grip_length < limits.min_grip_length_m:
            reasons.append("grip-too-short")
            penalty += 100.0 * (1.0 - grip_length / max(limits.min_grip_length_m, 1.0e-9))
        if grip_layers < limits.min_grip_layers:
            reasons.append("grip-too-thin")
            penalty += 100.0 * (limits.min_grip_layers - grip_layers)

    cg_x = geometry.cg[0]
    if grip_intervals:
        centre = 0.5 * (grip_x_min + grip_x_max)
        offset = abs(cg_x - centre)
        tolerance = max(limits.cg_tolerance_m, 0.0)
        if cg_x < grip_x_min - tolerance or cg_x > grip_x_max + tolerance:
            reasons.append("cg-outside-grip")
            penalty += 100.0 * (offset / max(tolerance + 1.0e-9, 1.0e-9) - 1.0)
    else:
        offset = 0.0
        centre = 0.0

    if len(hits) > limits.max_penetrations:
        reasons.append("self-intersection")
        penalty += 1000.0 * (len(hits) - limits.max_penetrations)

    valid = not reasons
    fitness = 1.0 / (1.0 + max(penalty, 0.0))
    return GripReport(
        valid=valid,
        reasons=reasons,
        penalty=float(penalty),
        fitness=float(fitness),
        grip_height_m=float(grip_height),
        grip_length_m=float(grip_length),
        grip_layers=int(grip_layers),
        grip_x_range_m=(float(grip_x_min), float(grip_x_max)),
        cg=geometry.cg,
        cg_offset_m=float(offset),
        penetrations=len(hits),
        wing_area_m2=float(geometry.wing_area_m2),
        span_m=float(geometry.span_m),
    )
