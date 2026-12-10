"""Procedural origami crease-pattern folding engine.

This module turns a single sheet of paper (A4, 1:sqrt(2)) into a folded
paper-airplane mesh by *actually* simulating the fold programme:

* the sheet is cut into convex faces along the crease pattern,
* every crease becomes a node of a hinge tree,
* the hinge tree is evaluated as a chain of rigid transforms
  ``T_child = T_parent * Rot(crease_line, phi)``,
* multi-layer stacks (the folded nose) are separated along the local normal
  by an explicit *layer pitch* so coplanar layers can never z-fight,
* every face is emitted as a solid slab (top skin, bottom skin and an edge
  strip) so the paper cross section has a real, visible thickness,
* creases are closed by a rolled-fold arc, which gives the crease line its
  normal gradient (highlight + cavity shading).

The module is pure geometry: it never imports the flight dynamics, so the
existing 6DoF / aero-elastic behaviour is untouched.

Coordinate conventions
----------------------
Sheet space is the normalised unit square ``(u, v)`` with ``u`` across the
short edge and ``v`` along the long edge (the nose sits at ``v = 1``).
Sheet space maps into three-space as::

    x = (v - 0.5) * SHEET_LENGTH_M   (fore/aft, +x is the nose)
    y = 0                            (up)
    z = (u - 0.5) * SHEET_WIDTH_M    (spanwise, +z is the right wing)

so the sheet starts out lying flat in the horizontal plane and every fold is
a rotation about an axis that lies in that plane.  The frame is right handed
and therefore *not* the NED simulator frame; the renderer applies the
``Rx(+90 deg)`` mapping documented in ``static/js/viewport.js``.

Navigation Guide (AI / Developer Map):
  - Physical/visual constants & 2D/3D vector helpers: top section
  - Core active pipeline (used by compiler.py / adapter.py / genome.py):
      Crease, Face, CreasePattern, FoldedFace, assign_layers, compile_creases, build_pattern_mesh
  - Legacy / standalone archetype & aero-parameter helpers (not used in Stage 1-4 CLI):
      _archetype_creases, archetype_catalog, apply_aeroelastic, extract_aero_parameters, apply_aero_parameters
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from milcy.origami.geometry_utils import cluster_signed_depth
logger = logging.getLogger(__name__)

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]

# --------------------------------------------------------------------------
# Physical / visual constants
# --------------------------------------------------------------------------

#: Real thickness of a sheet of office paper (metres).
PAPER_THICKNESS_M: float = 1.0e-4

#: Thickness used for the rendered solid.  Real paper is invisible at the
#: working camera distance, so the solid is amplified by a constant factor
#: that keeps it inside the 0.1 mm .. 0.3 mm band required by the spec.
VISUAL_THICKNESS_M: float = 3.0e-4

#: Air gap kept between two stacked sheets of paper.
LAYER_AIR_GAP_M: float = 1.2e-4

#: Centre-to-centre distance of two consecutive layers of a stack.
LAYER_PITCH_M: float = VISUAL_THICKNESS_M + LAYER_AIR_GAP_M

#: Half angle of the residual V shaped gap between the two keel walls.
KEEL_V_GAP_DEG: float = 3.0

#: Residual crease angle kept by a centre reference crease that was folded
#: and opened again (paper never lies perfectly flat afterwards).
RESIDUAL_CREASE_DEG: float = 0.6

#: Physical A4 sheet size (metres).
SHEET_WIDTH_M: float = 0.210
SHEET_LENGTH_M: float = 0.297

#: Number of segments used to tessellate a rolled crease fold.
ROLL_SAMPLES: int = 5

#: Angle between the two panel directions of a crease below which the rolled
#: crease is declared degenerate.
#:
#: A rolled crease is closed by the cubic Bezier that leaves the parent panel
#: tangentially and enters the child panel tangentially.  Its two inner
#: control points sit on the intersection ``v`` of the two panel directions,
#: so ``v`` must stay finite and close to the crease.  When the two panels
#: are nearly parallel the intersection runs off to an undefined distance and
#: the Bezier degenerates into a spike that reaches metres in front of the
#: nose.  The rolled crease first diverges at an angle of 1e-8 rad, so the
#: degeneracy test has to reject *at least* that angle; the threshold below
#: is 1e-3 rad (0.057 deg), five orders of magnitude coarser and still far
#: below the angle of any crease that carries paper.
CREASE_DEGENERATE_ANGLE_RAD: float = 1.0e-3

#: Degeneracy threshold of the crease intersection, expressed the way
#: :func:`_line_intersection_3d` measures it: ``denom = |d1 x d2|^2`` is the
#: square of the sine of the angle between the two panel directions, so
#: ``denom = 1e-6`` corresponds to the 1e-3 rad of
#: :data:`CREASE_DEGENERATE_ANGLE_RAD`.
CREASE_DEGENERATE_DENOM: float = 1.0e-6

#: Amplitude of the bulge a folded paper packet develops between its creases.
#: A stack of folded sheets is never flat: the layers bow apart towards the
#: middle of the panel, which is what gives a folded nose its soft pocket.
PACKET_CAMBER_M: float = 2.0e-4

#: Distance over which the packet grows from the crease line to full camber.
CAMBER_SPAN_M: float = 0.012

#: Parallelism tolerance used when deciding that two faces are coplanar.
PARALLEL_EPS: float = 0.995

#: Depth tolerance (metres) used when ordering two stacked faces.
DEPTH_EPS: float = 2.0e-6

#: Maximum geometric clearance (metres) along normal between faces that can be
#: part of the same physical layer stack. Faces further apart cannot fight for
#: depth buffer and belong to different structural features (e.g. left vs right winglets).
MAX_LAYER_STACK_GAP_M: float = 0.015

#: Archetype identifiers.
ARCHETYPE_DART = "classic_dart"
ARCHETYPE_NAKAMURA = "nakamura_lock"
ARCHETYPE_SKY_KING = "sky_king"

ARCHETYPE_LABELS: Dict[str, str] = {
    ARCHETYPE_DART: "Classic Dart / やり飛行機",
    ARCHETYPE_NAKAMURA: "Nakamura Lock / へそ飛行機",
    ARCHETYPE_SKY_KING: "Sky King / 競技用グライダー",
}

#: Mapping from the legacy ``shape_flag`` to an origami archetype.
SHAPE_FLAG_ARCHETYPE: Dict[int, str] = {
    0: ARCHETYPE_DART,
    1: ARCHETYPE_NAKAMURA,
    2: ARCHETYPE_SKY_KING,
}

#: Reverse mapping of :data:`SHAPE_FLAG_ARCHETYPE`, so the catalogue does not
#: have to search the mapping at every call (§P3-11).
ARCHETYPE_SHAPE_FLAG: Dict[str, int] = {
    archetype: flag for flag, archetype in SHAPE_FLAG_ARCHETYPE.items()
}

ARCHETYPES: Tuple[str, ...] = (ARCHETYPE_DART, ARCHETYPE_NAKAMURA, ARCHETYPE_SKY_KING)


# --------------------------------------------------------------------------
# Small vector helpers
# --------------------------------------------------------------------------


def _sub2(a: Vec2, b: Vec2) -> Vec2:
    return (a[0] - b[0], a[1] - b[1])


def _cross2(a: Vec2, b: Vec2) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _len2(a: Vec2) -> float:
    return math.hypot(a[0], a[1])


def _unit2(a: Vec2) -> Vec2:
    n = _len2(a)
    if n <= 1e-12:
        return (0.0, 0.0)
    return (a[0] / n, a[1] / n)


def _add3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale3(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _len3(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _unit3(v: Vec3) -> Vec3:
    n = _len3(v)
    if n <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _finite3(v: Vec3) -> bool:
    """True when every component of ``v`` is a finite number."""
    return math.isfinite(v[0]) and math.isfinite(v[1]) and math.isfinite(v[2])


def _mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ),
        (
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ),
    )


def _mat_apply(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat_identity() -> Mat3:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _rot_axis_angle(axis: Vec3, angle: float) -> Mat3:
    """Rodrigues rotation matrix about a unit ``axis``."""
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return (
        (t * x * x + c, t * x * y - s * z, t * x * z + s * y),
        (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
        (t * x * z - s * y, t * y * z + s * x, t * z * z + c),
    )


def _sheet_to_3d(u: float, v: float) -> Vec3:
    return ((v - 0.5) * SHEET_LENGTH_M, 0.0, (u - 0.5) * SHEET_WIDTH_M)


def _polygon_area(poly: Sequence[Vec2]) -> float:
    total = 0.0
    count = len(poly)
    for i in range(count):
        a = poly[i]
        b = poly[(i + 1) % count]
        total += _cross2(a, b)
    return 0.5 * total


def _clip_halfplane(
    poly: Sequence[Vec2], p0: Vec2, p1: Vec2, keep_positive: bool
) -> List[Vec2]:
    """Clip a convex polygon against the infinite line ``p0 -> p1``."""
    if not poly:
        return []
    direction = _sub2(p1, p0)
    out: List[Vec2] = []
    count = len(poly)
    for i in range(count):
        a = poly[i]
        b = poly[(i + 1) % count]
        da = _cross2(direction, _sub2(a, p0))
        db = _cross2(direction, _sub2(b, p0))
        in_a = da >= 0.0 if keep_positive else da <= 0.0
        in_b = db >= 0.0 if keep_positive else db <= 0.0
        if in_a:
            out.append(a)
        if in_a != in_b:
            denom = da - db
            if abs(denom) > 1e-15:
                t = da / denom
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def _dot2(a: Vec2, b: Vec2) -> float:
    return a[0] * b[0] + a[1] * b[1]


@dataclass
class Crease:
    """A single crease line of the flat pattern.

    ``side`` selects which half plane moves:

    * ``+1`` the left half plane (``cross2(dir, p - p0) > 0``) moves,
    * ``-1`` the right half plane moves,
    * ``0``  the crease is symmetric: both halves move by half the angle
      (this is how the centre keel fold keeps a natural V shaped gap).

    ``up`` states whether the moving half is rotated towards ``+y`` (the
    "valley" direction for a sheet lying flat on the table).
    """

    key: str
    p0: Vec2
    p1: Vec2
    angle_deg: float
    side: int = 1
    up: bool = True
    level: int = 0
    groups: Optional[Tuple[str, ...]] = None
    set_group: Optional[str] = None
    set_group_pair: Optional[Tuple[str, str]] = None
    residual_deg: float = 0.0


@dataclass
class CreaseLink:
    """A shared edge between two faces, produced by cutting along a crease."""

    key: str
    a: Vec3
    b: Vec3
    neighbour_fid: int = -1


@dataclass
class Face:
    """A convex piece of the sheet in its current three-space shape.

    ``rot`` / ``trans`` hold the placement of the piece.  The fold programme
    is evaluated sequentially in three-space: every crease cuts the pieces it
    crosses along the *current* position of its crease line and rotates the
    moving half about that line.  Because the line is shared by all crossed
    layers, a folded stack creases as one straight line.
    """

    fid: int
    poly3d: List[Vec3]
    rot: Mat3 = field(default_factory=_mat_identity)
    trans: Vec3 = (0.0, 0.0, 0.0)
    parent: Optional[int] = None
    group: str = "base"
    level: int = 0
    role: str = "panel"
    depth: int = 0
    links: List[CreaseLink] = field(default_factory=list)


@dataclass
class HingeNode:
    """A node of the hinge tree produced by the crease pattern compiler."""

    nid: int
    parent: Optional[int]
    p0: Vec2
    p1: Vec2
    phi_deg: float
    level: int
    name: str


@dataclass
class CreasePattern:
    """A compiled flat pattern: convex faces plus the hinge tree."""

    key: str
    label: str
    faces: List[Face]
    nodes: List[HingeNode]
    creases: List[Crease]

    def face_by_id(self, fid: int) -> Optional[Face]:
        for face in self.faces:
            if face.fid == fid:
                return face
        return None


# --------------------------------------------------------------------------
# Pattern compiler
# --------------------------------------------------------------------------


def _crease_frame(face: Face, crease: Crease) -> Tuple[Vec3, Vec3, Vec3]:
    """Current origin, axis and side normal of a crease line.

    The side normal points towards the flat "left" half plane of the crease
    (``cross2(dir, p - p0) > 0``) expressed in the current three-space.
    """
    origin = _map_flat(face, crease.p0[0], crease.p0[1])
    other = _map_flat(face, crease.p1[0], crease.p1[1])
    axis = _unit3((other[0] - origin[0], other[1] - origin[1], other[2] - origin[2]))
    du = crease.p1[0] - crease.p0[0]
    dv = crease.p1[1] - crease.p0[1]
    norm = math.hypot(du, dv)
    if norm <= 1e-12:
        du, dv, norm = 0.0, 1.0, 1.0
    du /= norm
    dv /= norm
    # The sheet is not square, so the flat (u, v) normal is *not* orthogonal
    # to the crease in three-space.  The side normal is therefore rebuilt in
    # the plane of the sheet and only its sign is taken from the flat
    # pattern.
    plane_normal = _unit3(_mat_apply(face.rot, (0.0, 1.0, 0.0)))
    side = _unit3(_cross3(plane_normal, axis))
    flat_left = _mat_apply(face.rot, (du * SHEET_LENGTH_M, 0.0, -dv * SHEET_WIDTH_M))
    if _dot3(side, flat_left) < 0.0:
        side = _scale3(side, -1.0)
    return origin, axis, side


def _rotate_polygon(
    origin: Vec3, axis: Vec3, phi_deg: float, poly: Sequence[Vec3]
) -> List[Vec3]:
    """Rotate a world space polygon about a line."""
    rot = _rot_axis_angle(axis, math.radians(phi_deg))
    out: List[Vec3] = []
    for p in poly:
        d = (p[0] - origin[0], p[1] - origin[1], p[2] - origin[2])
        r = _mat_apply(rot, d)
        out.append((origin[0] + r[0], origin[1] + r[1], origin[2] + r[2]))
    return out


def _apply_fold(
    face: Face, origin: Vec3, axis: Vec3, phi_deg: float
) -> Tuple[Mat3, Vec3]:
    """Rotate ``face`` about a crease line given in world space."""
    rot = _rot_axis_angle(axis, math.radians(phi_deg))
    trans = (
        origin[0] - rot[0][0] * origin[0] - rot[0][1] * origin[1] - rot[0][2] * origin[2],
        origin[1] - rot[1][0] * origin[0] - rot[1][1] * origin[1] - rot[1][2] * origin[2],
        origin[2] - rot[2][0] * origin[0] - rot[2][1] * origin[1] - rot[2][2] * origin[2],
    )
    world_rot = _mat_mul(rot, face.rot)
    world_trans = (
        rot[0][0] * face.trans[0] + rot[0][1] * face.trans[1] + rot[0][2] * face.trans[2] + trans[0],
        rot[1][0] * face.trans[0] + rot[1][1] * face.trans[1] + rot[1][2] * face.trans[2] + trans[1],
        rot[2][0] * face.trans[0] + rot[2][1] * face.trans[1] + rot[2][2] * face.trans[2] + trans[2],
    )
    return world_rot, world_trans


def _map_flat(face: Face, u: float, v: float) -> Vec3:
    """Map a flat pattern point into the current three-space of a face."""
    local = _sheet_to_3d(u, v)
    r = _mat_apply(face.rot, local)
    return (r[0] + face.trans[0], r[1] + face.trans[1], r[2] + face.trans[2])


def _split_polygon_3d(
    poly: Sequence[Vec3], origin: Vec3, axis: Vec3, side: Vec3
) -> Tuple[List[Vec3], List[Vec3], Optional[Tuple[Vec3, Vec3]]]:
    """Cut a planar polygon with a world space line.

    Returns the two half polygons (the ``side`` positive one first) and the
    shared edge, or empty lists when the line does not cut the polygon.
    """
    if len(poly) < 3:
        return [], [], None
    e1 = _unit3(_cross3(axis, side))
    e2 = _unit3(_cross3(e1, axis))
    points = [_dot3(_sub3(p, origin), e2) for p in poly]
    if all(value > 1e-12 for value in points) or all(value < -1e-12 for value in points):
        return [], [], None
    plus: List[Vec3] = []
    minus: List[Vec3] = []
    count = len(poly)
    crossings: List[Tuple[float, Vec3]] = []
    eps_on = 1e-12
    for i in range(count):
        a = poly[i]
        b = poly[(i + 1) % count]
        da = points[i]
        db = points[(i + 1) % count]
        if da >= -eps_on:
            plus.append(a)
        if da <= eps_on:
            minus.append(a)
        if abs(da) <= eps_on:
            crossings.append((_dot3(_sub3(a, origin), axis), a))
        if (da > eps_on and db < -eps_on) or (da < -eps_on and db > eps_on):
            t = da / (da - db)
            point = (
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            )
            plus.append(point)
            minus.append(point)
            crossings.append((_dot3(_sub3(point, origin), axis), point))
    if len(plus) < 3 or len(minus) < 3:
        return [], [], None
    if len(crossings) < 2:
        return [], [], None
    crossings.sort(key=lambda item: item[0])
    shared = (crossings[0][1], crossings[-1][1])
    return plus, minus, shared


def _clip_segment_3d_halfspace(
    p0: Vec3, p1: Vec3, origin: Vec3, side: Vec3, keep_plus: bool
) -> Optional[Tuple[Vec3, Vec3]]:
    """Clip 3D segment (p0, p1) to the positive or negative half-space of (origin, side)."""
    d0 = _dot3(_sub3(p0, origin), side)
    d1 = _dot3(_sub3(p1, origin), side)
    if not keep_plus:
        d0, d1 = -d0, -d1
    eps = 1.0e-9
    if d0 < -eps and d1 < -eps:
        return None
    q0, q1 = p0, p1
    if d0 < -eps and d1 >= -eps:
        t = d0 / (d0 - d1)
        q0 = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2]))
    elif d1 < -eps and d0 >= -eps:
        t = d0 / (d0 - d1)
        q1 = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2]))
    if _len3(_sub3(q1, q0)) <= 1.0e-6:
        return None
    return (q0, q1)


def _clip_segment_to_poly_edges_3d(
    p0: Vec3, p1: Vec3, poly: Sequence[Vec3]
) -> Optional[Tuple[Vec3, Vec3]]:
    """Return the sub-segment of (p0, p1) lying collinearly on any edge of ``poly``."""
    seg = _sub3(p1, p0)
    seg_len = _len3(seg)
    if seg_len <= 1.0e-6 or len(poly) < 2:
        return None
    # Epsilon-padded 3D AABB quick-reject before per-edge collinearity projection
    eps = 2.0e-4
    sx0 = (p0[0] if p0[0] < p1[0] else p1[0]) - eps
    sx1 = (p0[0] if p0[0] > p1[0] else p1[0]) + eps
    sy0 = (p0[1] if p0[1] < p1[1] else p1[1]) - eps
    sy1 = (p0[1] if p0[1] > p1[1] else p1[1]) + eps
    sz0 = (p0[2] if p0[2] < p1[2] else p1[2]) - eps
    sz1 = (p0[2] if p0[2] > p1[2] else p1[2]) + eps
    u = _scale3(seg, 1.0 / seg_len)
    best: Optional[Tuple[Vec3, Vec3]] = None
    best_len = 1.0e-6
    n = len(poly)
    for i in range(n):
        e0, e1 = poly[i], poly[(i + 1) % n]
        if (e0[0] > sx1 and e1[0] > sx1) or (e0[0] < sx0 and e1[0] < sx0):
            continue
        if (e0[1] > sy1 and e1[1] > sy1) or (e0[1] < sy0 and e1[1] < sy0):
            continue
        if (e0[2] > sz1 and e1[2] > sz1) or (e0[2] < sz0 and e1[2] < sz0):
            continue
        ed = _sub3(e1, e0)
        el = _len3(ed)
        if el <= 1.0e-6:
            continue
        eu = _scale3(ed, 1.0 / el)
        if abs(_dot3(u, eu)) < 0.9999:
            continue
        rel0 = _sub3(e0, p0)
        t0 = _dot3(rel0, u)
        perp0 = _sub3(rel0, _scale3(u, t0))
        rel1 = _sub3(e1, p0)
        t1_chk = _dot3(rel1, u)
        perp1 = _sub3(rel1, _scale3(u, t1_chk))
        if _len3(perp0) > 1.0e-4 or _len3(perp1) > 1.0e-4:
            continue
        t1 = _dot3(_sub3(e1, p0), u)
        lo = max(0.0, min(t0, t1))
        hi = min(seg_len, max(t0, t1))
        if hi - lo > best_len:
            best_len = hi - lo
            best = (_add3(p0, _scale3(u, lo)), _add3(p0, _scale3(u, hi)))
    return best


def _rotate_link_endpoints(
    origin: Vec3, axis: Vec3, phi_deg: float, p0: Vec3, p1: Vec3
) -> Tuple[Vec3, Vec3]:
    pts = _rotate_polygon(origin, axis, phi_deg, (p0, p1))
    return pts[0], pts[1]


def _compile_pattern(
    key: str,
    label: str,
    sheet: List[Vec2],
    creases: List[Crease],
    alpha: float = 1.0,
) -> CreasePattern:
    """Cut the sheet along every crease and evaluate the fold programme.

    The creases are listed in the order in which they are physically folded.
    Every crease cuts the pieces it crosses along the current position of its
    crease line and rotates the moving half about that line, so the compiled
    pattern is a faithful simulation of the folding sequence.
    """
    sheet3d = [_sheet_to_3d(u, v) for u, v in sheet]
    faces: List[Face] = [
        Face(fid=0, poly3d=list(sheet3d), parent=None, group="base", level=0, role="sheet")
    ]
    nodes: List[HingeNode] = []
    next_fid = 1
    next_nid = 0

    for crease in creases:
        # The reference piece owns the crease: it is the least folded piece
        # that is really cut by the crease line.  Its copy of the line is the
        # physical fold line that every crossed layer creases along.
        reference: Optional[Face] = None
        reference_key: Tuple[int, float] = (0, 0.0)
        for face in faces:
            if crease.groups is not None and face.group not in crease.groups:
                continue
            own_origin, own_axis, own_side = _crease_frame(face, crease)
            own_plus, own_minus, own_shared = _split_polygon_3d(
                face.poly3d, own_origin, own_axis, own_side
            )
            if not own_plus or not own_minus or own_shared is None:
                continue
            rank = (face.depth, -_poly3d_area(face.poly3d))
            if reference is None or rank < reference_key:
                reference_key = rank
                reference = face
        if reference is None:
            continue
        origin, axis, side = _crease_frame(reference, crease)

        produced: List[Face] = []
        split_children: Dict[int, List[Face]] = {}
        for face in faces:
            if crease.groups is not None and face.group not in crease.groups:
                produced.append(face)
                continue
            plus, minus, shared = _split_polygon_3d(face.poly3d, origin, axis, side)
            if not plus or not minus or shared is None:
                produced.append(face)
                continue
            moved_group = crease.set_group or face.group
            if crease.side == 0:
                # Symmetric crease: both halves move, each by half the angle.
                sym_children: List[Face] = []
                for part, is_plus in ((plus, True), (minus, False)):
                    if crease.set_group_pair is not None:
                        moved_group = crease.set_group_pair[0 if is_plus else 1]
                    phi = _symmetric_phi(crease, is_plus) * alpha
                    rot, trans = _apply_fold(face, origin, axis, phi)
                    node = HingeNode(
                        nid=next_nid,
                        parent=face.parent,
                        p0=crease.p0,
                        p1=crease.p1,
                        phi_deg=phi,
                        level=crease.level,
                        name=crease.key,
                    )
                    next_nid += 1
                    nodes.append(node)
                    inherited_links: List[CreaseLink] = []
                    for lk in face.links:
                        clipped = _clip_segment_3d_halfspace(lk.a, lk.b, origin, side, is_plus)
                        if clipped is not None:
                            rp0, rp1 = _rotate_link_endpoints(origin, axis, phi, clipped[0], clipped[1])
                            inherited_links.append(CreaseLink(lk.key, rp0, rp1, lk.neighbour_fid))
                    child_face = Face(
                        fid=next_fid,
                        poly3d=_rotate_polygon(origin, axis, phi, part),
                        rot=rot,
                        trans=trans,
                        parent=node.nid,
                        group=moved_group,
                        level=max(face.level, crease.level),
                        role=crease.key,
                        depth=face.depth + 1,
                        links=inherited_links,
                    )
                    sym_children.append(child_face)
                    produced.append(child_face)
                    next_fid += 1
                if shared is not None and len(sym_children) == 2:
                    c_plus, c_minus = sym_children
                    c_plus.links.append(CreaseLink(crease.key, shared[0], shared[1], c_minus.fid))
                    c_minus.links.append(CreaseLink(crease.key, shared[0], shared[1], c_plus.fid))
                    split_children[face.fid] = [c_plus, c_minus]
            else:
                moving_is_plus = crease.side > 0
                moving = plus if moving_is_plus else minus
                static = minus if moving_is_plus else plus
                phi = _signed_phi(crease) * alpha
                rot, trans = _apply_fold(face, origin, axis, phi)
                node = HingeNode(
                    nid=next_nid,
                    parent=face.parent,
                    p0=crease.p0,
                    p1=crease.p1,
                    phi_deg=phi,
                    level=crease.level,
                    name=crease.key,
                )
                next_nid += 1
                nodes.append(node)
                child_links: List[CreaseLink] = []
                parent_links: List[CreaseLink] = []
                for lk in face.links:
                    c_mov = _clip_segment_3d_halfspace(lk.a, lk.b, origin, side, moving_is_plus)
                    if c_mov is not None:
                        rp0, rp1 = _rotate_link_endpoints(origin, axis, phi, c_mov[0], c_mov[1])
                        child_links.append(CreaseLink(lk.key, rp0, rp1, lk.neighbour_fid))
                    c_sta = _clip_segment_3d_halfspace(lk.a, lk.b, origin, side, not moving_is_plus)
                    if c_sta is not None:
                        parent_links.append(CreaseLink(lk.key, c_sta[0], c_sta[1], lk.neighbour_fid))
                child = Face(
                    fid=next_fid,
                    poly3d=_rotate_polygon(origin, axis, phi, moving),
                    rot=rot,
                    trans=trans,
                    parent=node.nid,
                    group=moved_group,
                    level=max(face.level, crease.level),
                    role=crease.key,
                    depth=face.depth + 1,
                    links=child_links,
                )
                next_fid += 1
                produced.append(child)
                parent = Face(
                    fid=next_fid,
                    poly3d=list(static),
                    rot=face.rot,
                    trans=face.trans,
                    parent=face.parent,
                    group=face.group,
                    level=face.level,
                    role=face.role,
                    depth=face.depth,
                    links=parent_links,
                )
                next_fid += 1
                produced.append(parent)
                # Record the shared edge on both halves so the mesh builder can
                # close the crease with a rolled fold.
                child.links.append(CreaseLink(crease.key, shared[0], shared[1], parent.fid))
                parent.links.append(CreaseLink(crease.key, shared[0], shared[1], child.fid))
                split_children[face.fid] = [child, parent]
        if split_children:
            for f_cur in produced:
                if not f_cur.links:
                    continue
                remapped: List[CreaseLink] = []
                for lk in f_cur.links:
                    if lk.neighbour_fid not in split_children:
                        remapped.append(lk)
                        continue
                    matched = False
                    for nbr_child in split_children[lk.neighbour_fid]:
                        sub_seg = _clip_segment_to_poly_edges_3d(lk.a, lk.b, nbr_child.poly3d)
                        if sub_seg is not None:
                            remapped.append(CreaseLink(lk.key, sub_seg[0], sub_seg[1], nbr_child.fid))
                            matched = True
                    _ = matched
                f_cur.links = remapped
            by_fid = {f_cur.fid: f_cur for f_cur in produced}
            touched_fids = {ch.fid for chs in split_children.values() for ch in chs}
            for f_cur in produced:
                if not f_cur.links:
                    continue
                f_touched = f_cur.fid in touched_fids
                valid_lks: List[CreaseLink] = []
                for lk in f_cur.links:
                    nbr_f = by_fid.get(lk.neighbour_fid)
                    if nbr_f is None:
                        continue
                    if not f_touched and lk.neighbour_fid not in touched_fids:
                        valid_lks.append(lk)
                        continue
                    if _clip_segment_to_poly_edges_3d(lk.a, lk.b, nbr_f.poly3d) is not None:
                        valid_lks.append(lk)
                f_cur.links = valid_lks
            for f_cur in produced:
                for lk in list(f_cur.links):
                    nbr_f = by_fid.get(lk.neighbour_fid)
                    if nbr_f is not None and not any(nl.neighbour_fid == f_cur.fid for nl in nbr_f.links):
                        nbr_f.links.append(CreaseLink(lk.key, lk.a, lk.b, f_cur.fid))
        faces = produced

    return CreasePattern(key=key, label=label, faces=faces, nodes=nodes, creases=creases)


def fold_sequence(pattern: CreasePattern) -> List[Dict[str, Any]]:
    """Return the ordered fold programme (the hinge tree) of a pattern.

    Every hinge the pattern compiler created is reported in the order it was
    folded: the crease it belongs to, the signed rotation it applied at the
    given fold progression and its depth in the hinge tree.  This is the
    hinge-tree algorithm the pattern docstring refers to; it makes the
    compiled programme observable instead of leaving it unread (§P3-11).
    """
    return [
        {
            "nid": node.nid,
            "parent": node.parent,
            "crease": node.name,
            "phi_deg": node.phi_deg,
            "level": node.level,
        }
        for node in pattern.nodes
    ]


def _signed_phi(crease: Crease) -> float:
    """Signed rotation angle (degrees) applied to the moving half plane."""
    magnitude = crease.angle_deg
    if crease.side > 0:
        return magnitude if crease.up else -magnitude
    return -magnitude if crease.up else magnitude


def _symmetric_phi(crease: Crease, is_left: bool) -> float:
    """Signed rotation of one half of a symmetric crease."""
    half = crease.angle_deg * 0.5
    if is_left:
        return half if crease.up else -half
    return -half if crease.up else half


# --------------------------------------------------------------------------
# Folding
# --------------------------------------------------------------------------


@dataclass
class FoldedFace:
    """A face of the sheet after the hinge tree has been evaluated."""

    fid: int
    poly3d: List[Vec3]
    normal: Vec3
    front: Vec3
    level: int
    group: str
    role: str
    parent: Optional[int]
    centroid3d: Vec3
    area_m2: float
    links: Tuple[CreaseLink, ...] = ()


def _fold_faces(pattern: CreasePattern) -> List[FoldedFace]:
    """Describe every compiled face for the layer assignment."""
    folded: List[FoldedFace] = []
    for face in pattern.faces:
        normal = _face_normal(face.poly3d)
        front = _unit3(_mat_apply(face.rot, (0.0, 1.0, 0.0)))
        folded.append(
            FoldedFace(
                fid=face.fid,
                poly3d=list(face.poly3d),
                normal=normal,
                front=front,
                level=face.level,
                group=face.group,
                role=face.role,
                parent=face.parent,
                centroid3d=_poly3d_centroid(face.poly3d),
                area_m2=_poly3d_area(face.poly3d),
                links=tuple(face.links),
            )
        )
    return folded


def _poly3d_centroid(poly: Sequence[Vec3]) -> Vec3:
    """Area-weighted centroid of a planar polygon."""
    from milcy.origami.geometry_utils import area_weighted_centroid_3d
    c, _ = area_weighted_centroid_3d(poly)
    return c


def _poly3d_area(poly: Sequence[Vec3]) -> float:
    """Area of a planar polygon (Newell)."""
    nx = 0.0
    ny = 0.0
    nz = 0.0
    count = len(poly)
    for i in range(count):
        a = poly[i]
        b = poly[(i + 1) % count]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    return 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)


def _face_normal(poly: Sequence[Vec3]) -> Vec3:
    """Newell normal of a planar polygon (right-hand winding)."""
    nx = 0.0
    ny = 0.0
    nz = 0.0
    count = len(poly)
    for i in range(count):
        a = poly[i]
        b = poly[(i + 1) % count]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    return _unit3((nx, ny, nz))


# --------------------------------------------------------------------------
# Layer assignment (the Z-fighting proof lives here)
# --------------------------------------------------------------------------


def _project_polygon(
    poly: Sequence[Vec3], normal: Vec3, flip: bool = False
) -> List[Vec2]:
    """Project a planar polygon onto the plane perpendicular to ``normal``."""
    n = _unit3(normal)
    helper = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
    e1 = _unit3(_cross3(n, helper))
    e2 = _cross3(n, e1)
    sign = -1.0 if flip else 1.0
    return [(_dot3(p, e1), sign * _dot3(p, e2)) for p in poly]


def _convex_overlap(a: Sequence[Vec2], b: Sequence[Vec2]) -> bool:
    """Separating-axis overlap test for two convex polygons."""
    if len(a) < 3 or len(b) < 3:
        return False
    # Fast AABB rejection test: if bounding boxes do not overlap, polygons cannot overlap
    min_ax = max_ax = a[0][0]
    min_ay = max_ay = a[0][1]
    for px, py in a[1:]:
        min_ax, max_ax = (px if px < min_ax else min_ax), (px if px > max_ax else max_ax)
        min_ay, max_ay = (py if py < min_ay else min_ay), (py if py > max_ay else max_ay)
    min_bx = max_bx = b[0][0]
    min_by = max_by = b[0][1]
    for px, py in b[1:]:
        min_bx, max_bx = (px if px < min_bx else min_bx), (px if px > max_bx else max_bx)
        min_by, max_by = (py if py < min_by else min_by), (py if py > max_by else max_by)
    if max_ax < min_bx - 1e-9 or max_bx < min_ax - 1e-9 or max_ay < min_by - 1e-9 or max_by < min_ay - 1e-9:
        return False
    return _convex_overlap_sat(a, b)


def _convex_overlap_sat(a: Sequence[Vec2], b: Sequence[Vec2]) -> bool:
    """SAT core for convex overlap after 2D AABB rejection (shared by _convex_overlap and assign_layers)."""
    na, nb = len(a), len(b)
    for poly, count in ((a, na), (b, nb)):
        p0 = poly[-1]
        for i in range(count):
            p0 = poly[i]
            p1 = poly[(i + 1) % count]
            dx = -(p1[1] - p0[1])
            dy = p1[0] - p0[0]
            norm = math.hypot(dx, dy)
            if norm <= 1e-12:
                continue
            ax0 = dx / norm
            ax1 = dy / norm
            a_lo = a_hi = a[0][0] * ax0 + a[0][1] * ax1
            for px, py in a[1:]:
                v = px * ax0 + py * ax1
                a_lo, a_hi = (v if v < a_lo else a_lo), (v if v > a_hi else a_hi)
            b_lo = b_hi = b[0][0] * ax0 + b[0][1] * ax1
            for px, py in b[1:]:
                v = px * ax0 + py * ax1
                b_lo, b_hi = (v if v < b_lo else b_lo), (v if v > b_hi else b_hi)
            if a_hi < b_lo - 1e-9 or b_hi < a_lo - 1e-9:
                return False
    return True


@dataclass
class LayerAssignment:
    """Stack index of every folded face plus the reference normals."""

    index: Dict[int, int]
    reference: Dict[int, Vec3]
    max_layers: int
    has_cycle: bool = False
    cycle_face_count: int = 0
    taco_tortilla_violations: int = 0


def assign_layers(
    faces: Sequence[FoldedFace],
    group_order: Optional[Dict[str, int]] = None,
) -> LayerAssignment:
    """Order the folded faces into a stack and derive their layer index.

    Two faces can only fight for the depth buffer when they are parallel and
    overlap in projection.  Those faces form a *cluster*.  Inside a cluster
    the faces are ordered by their signed depth along the cluster reference
    normal; the layer index is the length of the longest path in the
    resulting DAG, which guarantees that any two overlapping faces are
    separated by at least one full layer pitch.

    ``group_order`` is an optional hint: the panels of a group with a higher
    rank are stacked *below* the panels of a group with a lower rank when
    they are coplanar.  It is how a fold programme that says "fold this
    panel on top" overrides the default tie break without breaking the
    separation guarantee.
    """
    count = len(faces)
    index: Dict[int, int] = {face.fid: 0 for face in faces}
    reference: Dict[int, Vec3] = {face.fid: face.normal for face in faces}
    if count == 0:
        return LayerAssignment(index=index, reference=reference, max_layers=0)
    has_cycle = False
    cycle_face_count = 0
    taco_tortilla_violations = 0

    def _seg_strictly_hits_convex_2d(p0: Vec2, p1: Vec2, poly: Sequence[Vec2], eps: float = 1.0e-4) -> bool:
        n_v = len(poly)
        if n_v < 3:
            return False
        area2 = 0.0
        for idx_v in range(n_v):
            a_v, b_v = poly[idx_v], poly[(idx_v + 1) % n_v]
            area2 += a_v[0] * b_v[1] - b_v[0] * a_v[1]
        if abs(area2) <= 1.0e-12:
            return False
        orient = 1.0 if area2 > 0.0 else -1.0
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        t_lo, t_hi = 0.0, 1.0
        for idx_v in range(n_v):
            a_v, b_v = poly[idx_v], poly[(idx_v + 1) % n_v]
            ex, ey = b_v[0] - a_v[0], b_v[1] - a_v[1]
            elen = math.hypot(ex, ey)
            if elen <= 1.0e-12:
                continue
            # Unit inward normal
            nx, ny = (-ey / elen) * orient, (ex / elen) * orient
            num = (p0[0] - a_v[0]) * nx + (p0[1] - a_v[1]) * ny - eps
            den = dx * nx + dy * ny
            if abs(den) <= 1.0e-12:
                if num <= 0.0:
                    return False
            elif den > 0.0:
                t_lo = max(t_lo, -num / den)
            else:
                t_hi = min(t_hi, -num / den)
            if t_lo >= t_hi - 1.0e-9:
                return False
        return t_hi > t_lo + 1.0e-9

    def rank(face: FoldedFace) -> int:
        if not group_order:
            return 0
        return int(group_order.get(face.group, 0))

    # 1. cluster the parallel, overlapping faces.
    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(count):
        for j in range(i + 1, count):
            fi = faces[i]
            fj = faces[j]
            if abs(_dot3(fi.normal, fj.normal)) < PARALLEL_EPS:
                continue
            # Parallel faces separated by large distance (e.g. left and right winglets)
            # cannot fight for the depth buffer and belong to independent features.
            normal_dist = abs(
                _dot3(
                    (
                        fj.centroid3d[0] - fi.centroid3d[0],
                        fj.centroid3d[1] - fi.centroid3d[1],
                        fj.centroid3d[2] - fi.centroid3d[2],
                    ),
                    fi.normal,
                )
            )
            if normal_dist > MAX_LAYER_STACK_GAP_M:
                continue
            union(i, j)

    clusters: Dict[int, List[int]] = {}
    for i in range(count):
        clusters.setdefault(find(i), []).append(i)

    # 2. inside each cluster pick a reference normal and order the faces.
    for members in clusters.values():
        if len(members) == 1:
            i = members[0]
            reference[faces[i].fid] = faces[i].normal
            continue
        lead = max(members, key=lambda i: faces[i].area_m2)
        ref = faces[lead].normal
        for i in members:
            reference[faces[i].fid] = ref
        projections: Dict[int, List[Vec2]] = {}
        proj_aabbs: Dict[int, Optional[Tuple[float, float, float, float]]] = {}
        for i in members:
            proj = _project_polygon(faces[i].poly3d, ref)
            projections[i] = proj
            if len(proj) >= 3:
                min_x = max_x = proj[0][0]
                min_y = max_y = proj[0][1]
                for px, py in proj[1:]:
                    if px < min_x:
                        min_x = px
                    elif px > max_x:
                        max_x = px
                    if py < min_y:
                        min_y = py
                    elif py > max_y:
                        max_y = py
                proj_aabbs[i] = (min_x, max_x, min_y, max_y)
            else:
                proj_aabbs[i] = None
        depths: Dict[int, float] = {}
        for i in members:
            face = faces[i]
            # Use corrected depth calculation that doesn't flip sign based on face normal
            # This fixes the 180-degree fold layer ordering bug
            depths[i] = cluster_signed_depth(face.centroid3d, faces[lead].centroid3d, ref)

        # 3. build the "A is below B" DAG (symmetric upper-triangular overlap with AABB prefilter).
        overlaps: Dict[Tuple[int, int], bool] = {}
        n_members = len(members)
        for ia in range(n_members):
            a = members[ia]
            box_a = proj_aabbs[a]
            proj_a = projections[a]
            for ib in range(ia + 1, n_members):
                b = members[ib]
                box_b = proj_aabbs[b]
                if box_a is None or box_b is None:
                    hit = False
                elif (
                    box_a[1] < box_b[0] - 1e-9
                    or box_b[1] < box_a[0] - 1e-9
                    or box_a[3] < box_b[2] - 1e-9
                    or box_b[3] < box_a[2] - 1e-9
                ):
                    hit = False
                else:
                    hit = _convex_overlap_sat(proj_a, projections[b])
                overlaps[(a, b)] = hit
                overlaps[(b, a)] = hit
        edges: Dict[int, List[int]] = {i: [] for i in members}
        indegree: Dict[int, int] = {i: 0 for i in members}
        for a in members:
            for b in members:
                if a == b:
                    continue
                da = depths[a]
                db = depths[b]
                below = False
                if not overlaps.get((a, b), False):
                    continue
                if db > da + DEPTH_EPS:
                    below = True
                elif abs(db - da) <= DEPTH_EPS:
                    # Coplanar layers (a flat fold): rank (group_order) is the
                    # primary stacking hint. If ranks differ, lower rank is below
                    # higher rank. If ranks are equal, break the tie with the fold
                    # level and the face id so the order is deterministic and acyclic.
                    fa, fb = faces[a], faces[b]
                    ra, rb = rank(fa), rank(fb)
                    if ra != rb:
                        below = ra < rb
                    elif fa.level != fb.level:
                        below = fa.level < fb.level
                    else:
                        below = fa.fid < fb.fid
                if below:
                    edges[a].append(b)
                    indegree[b] += 1

        # 4. longest path -> layer index.
        queue = [i for i in members if indegree[i] == 0]
        order: List[int] = []
        while queue:
            node = queue.pop()
            order.append(node)
            for nxt in edges[node]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(members):
            # Record topological cycle explicitly while keeping deterministic rendering fallback.
            has_cycle = True
            cycle_face_count += len(members) - len(order)
            order = sorted(members, key=lambda i: (depths[i], faces[i].level, faces[i].fid))

        # 4b. Taco-Tortilla non-interleaving solver for 180-deg hinges in this cluster.
        fid_to_member = {faces[i].fid: i for i in members}
        hinges_180: Dict[Tuple[int, int], Tuple[Vec3, Vec3]] = {}
        for a in members:
            fa = faces[a]
            for lk in getattr(fa, "links", ()):
                b_idx = fid_to_member.get(lk.neighbour_fid)
                if b_idx is None or b_idx == a:
                    continue
                if _dot3(fa.front, faces[b_idx].front) >= -0.999 or abs(_dot3(fa.normal, faces[b_idx].normal)) < 0.9999:
                    continue
                pair = (a, b_idx) if a < b_idx else (b_idx, a)
                if pair not in hinges_180:
                    hinges_180[pair] = (lk.a, lk.b)

        tt_triples: List[Tuple[int, int, int]] = []
        if hinges_180:
            for (a, b), (h0, h1) in hinges_180.items():
                hp = _project_polygon((h0, h1), ref)
                hp0, hp1 = hp[0], hp[1]
                for c in members:
                    if c == a or c == b:
                        continue
                    if _seg_strictly_hits_convex_2d(hp0, hp1, projections[c]):
                        tt_triples.append((a, b, c))

        if tt_triples and not has_cycle:
            def _is_coplanar_pair(u: int, v: int) -> bool:
                fu, fv = faces[u], faces[v]
                if abs(_dot3(fu.normal, fv.normal)) < 0.9999:
                    return False
                return abs(_dot3(_sub3(fv.centroid3d, fu.centroid3d), fu.normal)) <= 1.0e-4

            hard_lt = {
                (u, v)
                for u in members
                for v in members
                if u != v
                and overlaps.get((u, v), False)
                and not _is_coplanar_pair(u, v)
                and depths[v] > depths[u] + 1.0e-4
            }

            def _respects_hard(seq: Sequence[int]) -> bool:
                pos = {node: idx_p for idx_p, node in enumerate(seq)}
                return all(pos[u] < pos[v] for u, v in hard_lt)

            def _violated_triples(seq: Sequence[int]) -> List[Tuple[int, int, int]]:
                pos = {node: idx_p for idx_p, node in enumerate(seq)}
                out_v: List[Tuple[int, int, int]] = []
                for a_t, b_t, c_t in tt_triples:
                    pa, pb, pc = pos[a_t], pos[b_t], pos[c_t]
                    if (pa < pc < pb) or (pb < pc < pa):
                        out_v.append((a_t, b_t, c_t))
                return out_v

            cur_seq = list(order)
            base_pos = {node: idx_p for idx_p, node in enumerate(cur_seq)}
            cur_viols = _violated_triples(cur_seq)
            if cur_viols:
                max_iters = max(16, len(members) * len(members))
                for _ in range(max_iters):
                    if not cur_viols:
                        break
                    a_t, b_t, c_t = cur_viols[0]
                    candidates: List[List[int]] = []
                    for mover in (a_t, b_t, c_t):
                        without = [x for x in cur_seq if x != mover]
                        for ins_adj in range(len(without) + 1):
                            cand_seq = without[:ins_adj] + [mover] + without[ins_adj:]
                            if _respects_hard(cand_seq):
                                candidates.append(cand_seq)
                    # Also try relocating (a_t, b_t) together as an adjacent hinge block
                    without_ab = [x for x in cur_seq if x != a_t and x != b_t]
                    for ins_adj in range(len(without_ab) + 1):
                        for blk in ([a_t, b_t], [b_t, a_t]):
                            cand_seq = without_ab[:ins_adj] + blk + without_ab[ins_adj:]
                            if _respects_hard(cand_seq):
                                candidates.append(cand_seq)
                    best_seq: Optional[List[int]] = None
                    best_key: Tuple[int, int] = (len(cur_viols), 10**9)
                    for cand_seq in candidates:
                        v_cnt = len(_violated_triples(cand_seq))
                        if v_cnt < best_key[0]:
                            disp = sum(abs(idx_p - base_pos[n_id]) for idx_p, n_id in enumerate(cand_seq))
                            best_key = (v_cnt, disp)
                            best_seq = cand_seq
                        elif v_cnt == best_key[0] and best_seq is not None:
                            disp = sum(abs(idx_p - base_pos[n_id]) for idx_p, n_id in enumerate(cand_seq))
                            if disp < best_key[1]:
                                best_key = (v_cnt, disp)
                                best_seq = cand_seq
                    if best_seq is None:
                        # Deterministic beam search to escape 1-step swap plateaus (e.g. nested accordion hinges)
                        beam: List[Tuple[int, int, List[int]]] = [(len(cur_viols), 0, list(cur_seq))]
                        visited_seqs = {tuple(cur_seq)}
                        for _step_b in range(24):
                            next_beam: List[Tuple[int, int, List[int]]] = []
                            solved_seq: Optional[List[int]] = None
                            for _, _, b_seq in beam:
                                b_viols = _violated_triples(b_seq)
                                if not b_viols:
                                    solved_seq = b_seq
                                    break
                                ba, bb, bc = b_viols[0]
                                cands_b: List[List[int]] = []
                                for mv in (ba, bb, bc):
                                    w_mv = [x for x in b_seq if x != mv]
                                    for ins_b in range(len(w_mv) + 1):
                                        cs = w_mv[:ins_b] + [mv] + w_mv[ins_b:]
                                        if _respects_hard(cs):
                                            cands_b.append(cs)
                                w_ab = [x for x in b_seq if x != ba and x != bb]
                                for ins_b in range(len(w_ab) + 1):
                                    for blk in ([ba, bb], [bb, ba]):
                                        cs = w_ab[:ins_b] + blk + w_ab[ins_b:]
                                        if _respects_hard(cs):
                                            cands_b.append(cs)
                                for cs in cands_b:
                                    key_cs = tuple(cs)
                                    if key_cs in visited_seqs:
                                        continue
                                    visited_seqs.add(key_cs)
                                    vc = len(_violated_triples(cs))
                                    dp = sum(abs(ip - base_pos[nid]) for ip, nid in enumerate(cs))
                                    if vc == 0:
                                        solved_seq = cs
                                        break
                                    next_beam.append((vc, dp, cs))
                                if solved_seq is not None:
                                    break
                            if solved_seq is not None:
                                cur_seq = solved_seq
                                cur_viols = []
                                break
                            if not next_beam:
                                break
                            next_beam.sort(key=lambda item: (item[0], item[1]))
                            beam = next_beam[:6]
                            if beam[0][0] < len(cur_viols):
                                cur_seq = beam[0][2]
                                cur_viols = _violated_triples(cur_seq)
                        break
                    cur_seq = best_seq
                    cur_viols = _violated_triples(cur_seq)

                order = cur_seq
                pos_final = {node: idx_p for idx_p, node in enumerate(order)}
                edges = {i: [] for i in members}
                for a_e in members:
                    for b_e in members:
                        if a_e != b_e and overlaps.get((a_e, b_e), False) and pos_final[a_e] < pos_final[b_e]:
                            edges[a_e].append(b_e)

        longest: Dict[int, int] = {}
        for node in order:
            value = 0
            for prev in members:
                if node in edges[prev]:
                    value = max(value, longest.get(prev, 0) + 1)
            longest[node] = value
            index[faces[node].fid] = value

        for a_t, b_t, c_t in tt_triples:
            za, zb, zc = index[faces[a_t].fid], index[faces[b_t].fid], index[faces[c_t].fid]
            if (za < zc < zb) or (zb < zc < za):
                taco_tortilla_violations += 1

    max_layers = max(index.values()) + 1 if index else 0
    return LayerAssignment(
        index=index,
        reference=reference,
        max_layers=max_layers,
        has_cycle=has_cycle,
        cycle_face_count=cycle_face_count,
        taco_tortilla_violations=taco_tortilla_violations,
    )


# --------------------------------------------------------------------------
# Mesh construction
# --------------------------------------------------------------------------


@dataclass
class OrigamiMesh:
    """A renderable origami mesh with per-vertex shading data.

    The mesh is a **double-sided sheet of finite thickness**: every folded
    face contributes an upper and a lower skin, the creases are closed by
    rolled strips and the cut edges by rectangular walls.  It is therefore
    not a single closed 2-manifold -- the walls are not vertex welded to the
    skins -- but every triangle is wound consistently with the surface it
    belongs to, so the shading never turns inside out (§P2-18).
    """

    archetype: str
    alpha: float
    positions: List[Vec3] = field(default_factory=list)
    normals: List[Vec3] = field(default_factory=list)
    uvs: List[Vec2] = field(default_factory=list)
    indices: List[Tuple[int, int, int]] = field(default_factory=list)
    layer_counts: List[float] = field(default_factory=list)
    crease_weights: List[float] = field(default_factory=list)
    elastic_weights: List[float] = field(default_factory=list)
    twist_weights: List[float] = field(default_factory=list)
    paper_sides: List[float] = field(default_factory=list)
    face_ids: List[int] = field(default_factory=list)
    #: The ordered fold programme (the hinge tree) of this mesh: one entry
    #: per hinge, in the order the creases were folded (§P3-11).
    folds: List[Dict[str, Any]] = field(default_factory=list)
    layer_pitch_m: float = LAYER_PITCH_M
    paper_thickness_m: float = VISUAL_THICKNESS_M
    max_layers: int = 1
    scale: float = 1.0

    @property
    def vertex_count(self) -> int:
        return len(self.positions)

    @property
    def triangle_count(self) -> int:
        return len(self.indices)

    def bounds(self) -> Tuple[Vec3, Vec3]:
        if not self.positions:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        lo = list(self.positions[0])
        hi = list(self.positions[0])
        for p in self.positions:
            for axis in range(3):
                if p[axis] < lo[axis]:
                    lo[axis] = p[axis]
                if p[axis] > hi[axis]:
                    hi[axis] = p[axis]
        return (tuple(lo), tuple(hi))  # type: ignore[return-value]

    def surface_area(self) -> float:
        total = 0.0
        for a, b, c in self.indices:
            p0 = self.positions[a]
            p1 = self.positions[b]
            p2 = self.positions[c]
            e1 = _sub3(p1, p0)
            e2 = _sub3(p2, p0)
            total += 0.5 * _len3(_cross3(e1, e2))
        return total


class _MeshBuilder:
    """Accumulates vertices / normals / uv / indices for the origami mesh."""

    def __init__(self) -> None:
        self.positions: List[Vec3] = []
        self.normals: List[Vec3] = []
        self.uvs: List[Vec2] = []
        self.indices: List[Tuple[int, int, int]] = []
        self.layer_counts: List[float] = []
        self.crease_weights: List[float] = []
        self.elastic_weights: List[float] = []
        self.twist_weights: List[float] = []
        self.paper_sides: List[float] = []
        self.face_ids: List[int] = []

    def vertex(
        self,
        position: Vec3,
        normal: Vec3,
        uv: Vec2,
        layer: float,
        crease: float,
        elastic: float,
        twist: float,
        side: float,
        face_id: int,
    ) -> int:
        index = len(self.positions)
        self.positions.append(position)
        self.normals.append(normal)
        self.uvs.append(uv)
        self.layer_counts.append(layer)
        self.crease_weights.append(crease)
        self.elastic_weights.append(elastic)
        self.twist_weights.append(twist)
        self.paper_sides.append(side)
        self.face_ids.append(face_id)
        return index

    def triangle(self, a: int, b: int, c: int) -> None:
        n_pos = len(self.positions)
        if not (0 <= a < n_pos and 0 <= b < n_pos and 0 <= c < n_pos):
            return
        if a == b or b == c or a == c:
            return
        pa = self.positions[a]
        pb = self.positions[b]
        pc = self.positions[c]
        if _same_point3(pa, pb, 1e-12) or _same_point3(pb, pc, 1e-12) or _same_point3(pa, pc, 1e-12):
            return
        # Reject collinear degenerate triangle (zero or near-zero cross-product area)
        cross = _cross3(_sub3(pb, pa), _sub3(pc, pa))
        if _len3(cross) <= 1e-12:
            return
        self.indices.append((a, b, c))

    def oriented_triangle(self, a: int, b: int, c: int, outward: Vec3) -> None:
        """Emit a triangle whose winding agrees with ``outward``.

        The skins, the crease rolls and the cut walls are stitched from
        independently computed directions, so a triangle can end up wound
        against the surface it belongs to.  Such a triangle shades as if it
        were seen from the back, which is what made a large part of the
        folded sheet render inside out (§P2-18).  Flipping the winding keeps
        the geometry untouched and the shading consistent.
        """
        if a == b or b == c or a == c:
            return
        normal = _cross3(
            _sub3(self.positions[b], self.positions[a]),
            _sub3(self.positions[c], self.positions[a]),
        )
        if _dot3(normal, outward) < 0.0:
            b, c = c, b
        self.triangle(a, b, c)


@dataclass
class _RollSample:
    """One sample of a rolled crease fold."""

    parent_point: Vec3
    child_point: Vec3
    mid: Vec3
    normal: Vec3
    plus: Vec3
    minus: Vec3


def _cubic_bezier(p0: Vec3, q1: Vec3, q2: Vec3, p3: Vec3, t: float) -> Vec3:
    u = 1.0 - t
    a = u * u * u
    b = 3.0 * u * u * t
    c = 3.0 * u * t * t
    d = t * t * t
    return (
        a * p0[0] + b * q1[0] + c * q2[0] + d * p3[0],
        a * p0[1] + b * q1[1] + c * q2[1] + d * p3[1],
        a * p0[2] + b * q1[2] + c * q2[2] + d * p3[2],
    )


def _cubic_bezier_tangent(p0: Vec3, q1: Vec3, q2: Vec3, p3: Vec3, t: float) -> Vec3:
    u = 1.0 - t
    a = 3.0 * u * u
    b = 6.0 * u * t
    c = 3.0 * t * t
    return (
        a * (q1[0] - p0[0]) + b * (q2[0] - q1[0]) + c * (p3[0] - q2[0]),
        a * (q1[1] - p0[1]) + b * (q2[1] - q1[1]) + c * (p3[1] - q2[1]),
        a * (q1[2] - p0[2]) + b * (q2[2] - q1[2]) + c * (p3[2] - q2[2]),
    )


def _line_intersection_3d(
    p: Vec3, d1: Vec3, q: Vec3, d2: Vec3
) -> Optional[Vec3]:
    """Intersection of the line ``p + s*d1`` with the line ``q + u*d2``.

    ``None`` is returned when the two lines are parallel within
    :data:`CREASE_DEGENERATE_DENOM` -- their intersection is then undefined
    and the rolled crease would spike -- and whenever the arithmetic does not
    produce a finite point.  A non-finite intersection is never handed back
    to the caller, so the crease can only fall back on the bounded control
    polygon of :func:`_roll_samples`.
    """
    cross = _cross3(d1, d2)
    denom = _dot3(cross, cross)
    if not math.isfinite(denom) or denom <= CREASE_DEGENERATE_DENOM:
        return None
    delta = _sub3(q, p)
    s = _dot3(_cross3(delta, d2), cross) / denom
    if not math.isfinite(s):
        return None
    point = (p[0] + s * d1[0], p[1] + s * d1[1], p[2] + s * d1[2])
    if not _finite3(point):
        return None
    return point


def _roll_samples(
    parent_pts: Sequence[Vec3],
    child_pts: Sequence[Vec3],
    parent_normal: Vec3,
    child_normal: Vec3,
    crease_dir: Vec3,
    thickness: float,
) -> List[_RollSample]:
    """Build the samples of a rolled crease fold.

    The mid curve is a cubic Bezier that leaves the parent panel and enters
    the child panel tangentially, so the fold is G1 continuous.  The two
    boundary curves are the mid curve offset by +/- half the paper thickness.
    """
    samples: List[_RollSample] = []
    count = len(parent_pts)
    for i in range(count):
        # Evaluate the rolled cross-section midpoint at every longitudinal station along the crease
        t = 0.5
        p = parent_pts[i]
        c = child_pts[i]
        chord = _sub3(c, p)
        length = _len3(chord)
        if length <= 1e-9:
            mid = p
            normal = parent_normal
            samples.append(_RollSample(p, c, mid, normal, p, p))
            continue
        # Directions of the two panels inside the cross-section plane.
        d1 = _unit3(_cross3(crease_dir, parent_normal))
        d2 = _unit3(_cross3(crease_dir, child_normal))
        v = _line_intersection_3d(p, d1, c, d2)
        # The intersection is only a usable control point when it stays close
        # to the crease: the rolled arc is a few paper thicknesses wide, so a
        # control point further away than three of those widths would pull the
        # curve out of the paper.  Such an intersection is dropped and the
        # curve falls back on the chord between the two panels.
        if v is not None and (
            _len3(_sub3(v, p)) > 3.0 * length or _len3(_sub3(v, c)) > 3.0 * length
        ):
            v = None
        if v is not None:
            q1 = _add3(p, _scale3(_sub3(v, p), 1.0 / 3.0))
            q2 = _add3(c, _scale3(_sub3(v, c), 1.0 / 3.0))
        else:
            # Control polygon of the straight crease: the Bezier then follows
            # the chord between the two panels exactly, which is the finite
            # and physically bounded limit of a degenerate rolled crease.
            q1 = _add3(p, _scale3(chord, 1.0 / 3.0))
            q2 = _add3(p, _scale3(chord, 2.0 / 3.0))
        mid = _cubic_bezier(p, q1, q2, c, t)
        tangent = _cubic_bezier_tangent(p, q1, q2, c, t)
        normal = _cross3(crease_dir, tangent)
        if not (_finite3(mid) and _finite3(tangent) and _finite3(normal)):
            # A rolled crease must never inject a non-finite vertex into the
            # mesh: fall back on the straight crease between the two panels.
            mid = _add3(p, _scale3(chord, t))
            normal = parent_normal
        if _len3(normal) <= 1e-12:
            normal = parent_normal
        else:
            normal = _unit3(normal)
            if _dot3(normal, parent_normal) < 0.0:
                normal = _scale3(normal, -1.0)
        plus = _add3(mid, _scale3(normal, 0.5 * thickness))
        minus = _sub3(mid, _scale3(normal, 0.5 * thickness))
        samples.append(_RollSample(p, c, mid, normal, plus, minus))
    return samples


def build_mesh(
    archetype: str,
    alpha: float = 1.0,
    params: Optional[Dict[str, float]] = None,
    scale: float = 1.0,
    span_m: Optional[float] = None,
) -> OrigamiMesh:
    """Build the folded origami mesh of one archetype.

    ``alpha`` is the folding progression: ``0`` is the flat sheet, ``1`` the
    fully folded aeroplane.  ``scale`` multiplies the whole model, ``span_m``
    scales it so that the *wing span of the folded model* matches the given
    value exactly (the folded span is narrower than the sheet it was cut
    from, so scaling by the sheet width would undersize the aeroplane).
    """
    alpha = max(0.0, min(1.0, float(alpha)))
    pattern = build_pattern(archetype, params, alpha)
    return build_pattern_mesh(pattern, alpha, scale, archetype, span_m)


def compile_creases(
    creases: Sequence[Crease],
    sheet: Optional[Sequence[Vec2]] = None,
    alpha: float = 1.0,
    key: str = "program",
    label: str = "program",
) -> CreasePattern:
    """Compile an arbitrary fold programme into a folded crease pattern.

    This is the public entry point of the folding engine: the creases are
    listed in the order in which they are physically folded, and every crease
    cuts the pieces it crosses along the *current* position of its crease
    line.  A genome of the procedural engine is therefore nothing but an
    ordered list of creases.

    ``sheet`` defaults to the unit square in sheet space.
    """
    alpha = max(0.0, min(1.0, float(alpha)))
    outline = list(sheet) if sheet else [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    return _compile_pattern(key, label, outline, list(creases), alpha)


def build_pattern_mesh(
    pattern: CreasePattern,
    alpha: float = 1.0,
    scale: float = 1.0,
    archetype: str = "program",
    span_m: Optional[float] = None,
    group_order: Optional[Dict[str, int]] = None,
) -> OrigamiMesh:
    """Build the renderable mesh of an already compiled fold programme."""
    alpha = max(0.0, min(1.0, float(alpha)))
    faces = _fold_faces(pattern)
    layers = assign_layers(faces, group_order=group_order)

    thickness = VISUAL_THICKNESS_M
    pitch = LAYER_PITCH_M
    # The stack only separates while the paper is being folded, so the layer
    # offset is scaled with the fold progression.
    separation = pitch * alpha

    face_by_id = {face.fid: face for face in faces}
    offset: Dict[int, Vec3] = {}
    for face in faces:
        ref = layers.reference[face.fid]
        amount = layers.index[face.fid] * separation
        offset[face.fid] = _scale3(ref, amount)

    # Group the crease links by the unordered pair of faces they connect.
    pairs: Dict[Tuple[int, int], Tuple[Vec3, Vec3]] = {}
    for pattern_face in pattern.faces:
        for link in pattern_face.links:
            pair = (
                min(pattern_face.fid, link.neighbour_fid),
                max(pattern_face.fid, link.neighbour_fid),
            )
            pairs.setdefault(pair, (link.a, link.b))

    builder = _MeshBuilder()

    # Pre-compute the rolled crease samples for every crease pair.
    roll_samples: Dict[Tuple[int, int], List[_RollSample]] = {}
    for key, edge in pairs.items():
        fid_a, fid_b = key
        face_a = face_by_id.get(fid_a)
        face_b = face_by_id.get(fid_b)
        if face_a is None or face_b is None:
            continue
        parent_pts: List[Vec3] = []
        child_pts: List[Vec3] = []
        for i in range(ROLL_SAMPLES):
            t = i / (ROLL_SAMPLES - 1)
            base = (
                edge[0][0] + (edge[1][0] - edge[0][0]) * t,
                edge[0][1] + (edge[1][1] - edge[0][1]) * t,
                edge[0][2] + (edge[1][2] - edge[0][2]) * t,
            )
            parent_pts.append(_add3(base, offset[fid_a]))
            child_pts.append(_add3(base, offset[fid_b]))
        crease_dir = _unit3(_sub3(edge[1], edge[0]))
        roll_samples[key] = _roll_samples(
            parent_pts,
            child_pts,
            face_a.normal,
            face_b.normal,
            crease_dir,
            thickness,
        )

    # Build the skin of every face and close the sheet with the crease rolls.
    for face in faces:
        ref = layers.reference[face.fid]
        layer = float(layers.index[face.fid])
        sigma = 1.0 if _dot3(face.normal, ref) >= 0.0 else -1.0
        side = 1.0 if _dot3(face.front, ref) >= 0.0 else -1.0
        skin = _build_face_skin(
            face,
            pattern,
            ref,
            layer,
            side,
            sigma,
            offset,
            roll_samples,
            alpha,
            builder,
            thickness,
        )
        if len(skin.top) < 3:
            continue
        top_center = builder.vertex(
            _poly3d_centroid([builder.positions[i] for i in skin.top]),
            ref,
            _uv_of(face.centroid3d),
            layer + 1.0,
            0.0,
            0.0,
            0.0,
            side,
            face.fid,
        )
        bottom_center = builder.vertex(
            _poly3d_centroid([builder.positions[i] for i in skin.bottom]),
            _scale3(ref, -1.0),
            _uv_of(face.centroid3d),
            layer + 1.0,
            0.0,
            0.0,
            0.0,
            -side,
            face.fid,
        )
        for i in range(len(skin.top)):
            j = (i + 1) % len(skin.top)
            if _same_point3(
                builder.positions[skin.top[i]], builder.positions[skin.top[j]], 1e-9
            ):
                continue
            builder.oriented_triangle(top_center, skin.top[i], skin.top[j], ref)
            builder.oriented_triangle(
                bottom_center, skin.bottom[j], skin.bottom[i], _scale3(ref, -1.0)
            )
        for ta, tb, bb, ba in skin.cut_edges:
            if _same_point3(
                builder.positions[ta], builder.positions[tb], 1e-9
            ) or _same_point3(builder.positions[ta], builder.positions[ba], 1e-9):
                continue
            cut_dir = _unit3(_sub3(builder.positions[tb], builder.positions[ta]))
            outward = _unit3(_cross3(cut_dir, ref))
            if _dot3(outward, _sub3(builder.positions[ta], face.centroid3d)) < 0.0:
                outward = _scale3(outward, -1.0)
            # Emit dedicated side-wall vertices so top/bottom skin vertex normals remain intact
            side_layer = float(layers.index[face.fid]) + 1.0
            s_ta = builder.vertex(
                builder.positions[ta], outward, builder.uvs[ta], side_layer,
                builder.crease_weights[ta], 0.0, 0.0, 0.0, face.fid,
            )
            s_tb = builder.vertex(
                builder.positions[tb], outward, builder.uvs[tb], side_layer,
                builder.crease_weights[tb], 0.0, 0.0, 0.0, face.fid,
            )
            s_bb = builder.vertex(
                builder.positions[bb], outward, builder.uvs[bb], side_layer,
                builder.crease_weights[bb], 0.0, 0.0, 0.0, face.fid,
            )
            s_ba = builder.vertex(
                builder.positions[ba], outward, builder.uvs[ba], side_layer,
                builder.crease_weights[ba], 0.0, 0.0, 0.0, face.fid,
            )
            builder.oriented_triangle(s_ta, s_tb, s_bb, outward)
            builder.oriented_triangle(s_ta, s_bb, s_ba, outward)

    # Emit the rolled crease strips (they close the surface between skins).
    for key, samples in roll_samples.items():
        fid_a, fid_b = key
        face_a = face_by_id[fid_a]
        face_b = face_by_id[fid_b]
        ref_a = layers.reference[fid_a]
        side_a = 1.0 if _dot3(face_a.front, ref_a) >= 0.0 else -1.0
        layer_a = float(layers.index[fid_a])
        layer_b = float(layers.index[fid_b])
        top_layers = max(layer_a, layer_b) + 1.0

        plus_ids: List[int] = []
        minus_ids: List[int] = []
        for sample in samples:
            plus_ids.append(
                builder.vertex(
                    sample.plus,
                    sample.normal,
                    _uv_of(sample.mid),
                    top_layers,
                    1.0,
                    0.0,
                    0.0,
                    side_a,
                    fid_a,
                )
            )
            minus_ids.append(
                builder.vertex(
                    sample.minus,
                    _scale3(sample.normal, -1.0),
                    _uv_of(sample.mid),
                    top_layers,
                    1.0,
                    0.0,
                    0.0,
                    -side_a,
                    fid_a,
                )
            )
        for i in range(len(samples) - 1):
            builder.oriented_triangle(
                plus_ids[i], plus_ids[i + 1], minus_ids[i + 1], samples[i].normal
            )
            builder.oriented_triangle(
                plus_ids[i], minus_ids[i + 1], minus_ids[i], samples[i].normal
            )

    mesh = OrigamiMesh(
        archetype=archetype,
        alpha=alpha,
        positions=builder.positions,
        normals=builder.normals,
        uvs=builder.uvs,
        indices=builder.indices,
        layer_counts=builder.layer_counts,
        crease_weights=builder.crease_weights,
        elastic_weights=builder.elastic_weights,
        twist_weights=builder.twist_weights,
        paper_sides=builder.paper_sides,
        face_ids=builder.face_ids,
        folds=fold_sequence(pattern),
        layer_pitch_m=pitch,
        paper_thickness_m=thickness,
        max_layers=layers.max_layers,
        scale=scale,
    )
    _assign_elastic_weights(mesh, faces)
    factor = scale
    if span_m is not None and span_m > 0.0:
        # Match the wing span of the *folded* model, not the width of the
        # sheet it was cut from.
        lo, hi = mesh.bounds()
        current = hi[2] - lo[2]
        if current > 1e-9:
            factor *= span_m / current
    if abs(factor - 1.0) > 1e-12:
        mesh.positions = [_scale3(p, factor) for p in mesh.positions]
        mesh.paper_thickness_m = thickness * factor
        mesh.layer_pitch_m = pitch * factor
        mesh.scale = factor
    return mesh


def _uv_of(point: Vec3) -> Vec2:
    """Planar UV used for the procedural paper grain."""
    return (
        point[0] / SHEET_LENGTH_M + 0.5,
        point[2] / SHEET_WIDTH_M + 0.5,
    )


@dataclass
class _FaceSkin:
    """The top / bottom boundary rings of one face plus its cut edges."""

    top: List[int] = field(default_factory=list)
    bottom: List[int] = field(default_factory=list)
    cut_edges: List[Tuple[int, int, int, int]] = field(default_factory=list)


def _build_face_skin(
    face: FoldedFace,
    pattern: CreasePattern,
    ref: Vec3,
    layer: float,
    side: float,
    sigma: float,
    offset: Dict[int, Vec3],
    roll_samples: Dict[Tuple[int, int], List[_RollSample]],
    alpha: float,
    builder: _MeshBuilder,
    thickness: float,
) -> _FaceSkin:
    """Build the boundary rings of a face.

    A crease edge is replaced by the corresponding rolled fold curve so the
    skin and the roll share their boundary exactly; a cut edge of the sheet
    keeps its straight segment and receives a side strip.
    """
    skin = _FaceSkin()
    half = 0.5 * thickness
    flat_face = pattern.face_by_id(face.fid)
    links = flat_face.links if flat_face is not None else []
    count = len(face.poly3d)
    # Packet camber only develops while the sheet is being folded, so it
    # scales with the fold progression and vanishes at the flat sheet.
    camber = alpha * PACKET_CAMBER_M * (1.0 + layer)
    segments = [(link.a, link.b) for link in links]
    for i in range(count):
        a = face.poly3d[i]
        b = face.poly3d[(i + 1) % count]
        link = _match_link(links, a, b)
        if link is not None:
            key = (min(face.fid, link.neighbour_fid), max(face.fid, link.neighbour_fid))
            samples = roll_samples.get(key)
            if samples is not None:
                reversed_order = _dot3(_sub3(a, samples[0].parent_point), _sub3(b, a)) < 0.0
                ordered = list(reversed(samples)) if reversed_order else list(samples)
                plus = [s.plus for s in ordered]
                minus = [s.minus for s in ordered]
                if sigma > 0.0:
                    top_pts, bottom_pts = plus, minus
                else:
                    top_pts, bottom_pts = minus, plus
                for j in range(len(top_pts)):
                    if skin.top and _same_point3(
                        builder.positions[skin.top[-1]], top_pts[j], 1e-9
                    ):
                        continue
                    skin.top.append(
                        builder.vertex(
                            top_pts[j],
                            ref,
                            _uv_of(top_pts[j]),
                            layer + 1.0,
                            1.0,
                            0.0,
                            0.0,
                            side,
                            face.fid,
                        )
                    )
                    if skin.bottom and _same_point3(
                        builder.positions[skin.bottom[-1]], bottom_pts[j], 1e-9
                    ):
                        continue
                    skin.bottom.append(
                        builder.vertex(
                            bottom_pts[j],
                            _scale3(ref, -1.0),
                            _uv_of(bottom_pts[j]),
                            layer + 1.0,
                            1.0,
                            0.0,
                            0.0,
                            -side,
                            face.fid,
                        )
                    )
                continue
        pa = _add3(a, offset[face.fid])
        pb = _add3(b, offset[face.fid])
        # Layered packets bow out of the sheet plane between their creases.
        # The bulge is proportional to the layer count, fades to zero at the
        # crease (``_camber_weight``) and is injected along the face normal so
        # the sheet thickness stays constant while the mid-surface cambered.
        wa = _camber_weight(pa, segments)
        wb = _camber_weight(pb, segments)
        ta = _add3(pa, _scale3(ref, half + camber * wa))
        tb = _add3(pb, _scale3(ref, half + camber * wb))
        ba = _sub3(pa, _scale3(ref, half - camber * wa))
        bb = _sub3(pb, _scale3(ref, half - camber * wb))
        crease_a = _crease_weight(links, a)
        crease_b = _crease_weight(links, b)
        if skin.top and _same_point3(builder.positions[skin.top[-1]], ta, 1e-9):
            top_a = skin.top[-1]
            bottom_a = skin.bottom[-1]
        else:
            top_a = builder.vertex(
                ta, ref, _uv_of(ta), layer + 1.0, crease_a, 0.0, 0.0, side, face.fid
            )
            bottom_a = builder.vertex(
                ba, _scale3(ref, -1.0), _uv_of(ba), layer + 1.0, crease_a, 0.0, 0.0, -side, face.fid
            )
            skin.top.append(top_a)
            skin.bottom.append(bottom_a)
        if skin.top and _same_point3(builder.positions[skin.top[0]], tb, 1e-9):
            top_b = skin.top[0]
            bottom_b = skin.bottom[0]
        else:
            top_b = builder.vertex(
                tb, ref, _uv_of(tb), layer + 1.0, crease_b, 0.0, 0.0, side, face.fid
            )
            bottom_b = builder.vertex(
                bb, _scale3(ref, -1.0), _uv_of(bb), layer + 1.0, crease_b, 0.0, 0.0, -side, face.fid
            )
            skin.top.append(top_b)
            skin.bottom.append(bottom_b)
        skin.cut_edges.append((top_a, top_b, bottom_b, bottom_a))
    return skin


def _assign_elastic_weights(mesh: OrigamiMesh, faces: Sequence[FoldedFace]) -> None:
    """Fill the spanwise bending weight and the chordwise twist weight."""
    wing_faces = [
        face
        for face in faces
        if face.group.startswith("wing") or face.group.startswith("elevon")
    ]
    if not wing_faces:
        return
    z_values: List[float] = []
    for face in wing_faces:
        for point in face.poly3d:
            z_values.append(abs(point[2]))
    z_root = min(z_values)
    z_tip = max(z_values)
    span = max(z_tip - z_root, 1e-9)
    x_values = [p[0] for face in wing_faces for p in face.poly3d]
    x_le = max(x_values)
    x_te = min(x_values)
    chord = max(x_le - x_te, 1e-9)
    group_of: Dict[int, str] = {face.fid: face.group for face in faces}
    for index, position in enumerate(mesh.positions):
        fid = mesh.face_ids[index]
        group = group_of.get(fid, "")
        if not (group.startswith("wing") or group.startswith("elevon")):
            continue
        station = max(0.0, min(1.0, (abs(position[2]) - z_root) / span))
        mesh.elastic_weights[index] = station * station
        twist = max(0.0, min(1.0, (x_le - position[0]) / chord))
        mesh.twist_weights[index] = twist


def _camber_weight(
    point: Vec3, segments: Sequence[Tuple[Vec3, Vec3]]
) -> float:
    """How far a point sits from the nearest crease line (0 .. 1).

    The weight is zero on the crease itself and rises smoothly towards the
    middle of the panel, which is where a folded paper packet bulges.
    """
    if not segments:
        return 0.0
    distance = min(
        _point_segment_distance_3d(point, a, b) for a, b in segments
    )
    if distance >= CAMBER_SPAN_M:
        return 1.0
    t = distance / CAMBER_SPAN_M
    return t * t * (3.0 - 2.0 * t)


def _crease_weight(links: Sequence[CreaseLink], point: Vec3) -> float:
    """Weight of a vertex relative to the crease lines of its own face."""
    best = 1.0
    for link in links:
        best = min(best, _point_segment_distance_3d(point, link.a, link.b))
    radius = 0.004
    if best >= radius:
        return 0.0
    return max(0.0, 1.0 - best / radius)


def _point_segment_distance_3d(p: Vec3, a: Vec3, b: Vec3) -> float:
    ab = _sub3(b, a)
    denom = _dot3(ab, ab)
    if denom <= 1e-18:
        return _len3(_sub3(p, a))
    t = max(0.0, min(1.0, _dot3(_sub3(p, a), ab) / denom))
    closest = _add3(a, _scale3(ab, t))
    return _len3(_sub3(p, closest))


def _match_link(
    links: Sequence[CreaseLink], a: Vec3, b: Vec3, eps: float = 1e-7
) -> Optional[CreaseLink]:
    """Find the crease link that produced the polygon edge ``a -> b``."""
    for link in links:
        if (_same_point3(link.a, a, eps) and _same_point3(link.b, b, eps)) or (
            _same_point3(link.a, b, eps) and _same_point3(link.b, a, eps)
        ):
            return link
    return None


def _same_point3(a: Vec3, b: Vec3, eps: float = 1e-7) -> bool:
    return (
        abs(a[0] - b[0]) <= eps and abs(a[1] - b[1]) <= eps and abs(a[2] - b[2]) <= eps
    )



#: Sheet half extents in the sheet plane (x = fore/aft, z = spanwise).
_HALF_LENGTH = SHEET_LENGTH_M * 0.5
_HALF_WIDTH = SHEET_WIDTH_M * 0.5


def _sheet_plane_to_uv(point: Tuple[float, float]) -> Vec2:
    """Convert a point of the sheet plane (x, z) into flat pattern (u, v)."""
    return (point[1] / SHEET_WIDTH_M + 0.5, point[0] / SHEET_LENGTH_M + 0.5)


def _uv_to_sheet_plane(point: Vec2) -> Tuple[float, float]:
    """Convert a flat pattern point (u, v) into the sheet plane (x, z)."""
    return ((point[1] - 0.5) * SHEET_LENGTH_M, (point[0] - 0.5) * SHEET_WIDTH_M)


def _clip_line_to_rect(
    point: Tuple[float, float],
    direction: Tuple[float, float],
    min_z: Optional[float] = None,
    max_z: Optional[float] = None,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Clip a line to the sheet rectangle in the sheet plane."""
    hits: List[Tuple[float, float]] = []
    z_lo = -_HALF_WIDTH if min_z is None else min_z
    z_hi = _HALF_WIDTH if max_z is None else max_z
    corners = [
        (-_HALF_LENGTH, z_lo),
        (_HALF_LENGTH, z_lo),
        (_HALF_LENGTH, z_hi),
        (-_HALF_LENGTH, z_hi),
    ]
    for i in range(4):
        a = corners[i]
        b = corners[(i + 1) % 4]
        ex = b[0] - a[0]
        ez = b[1] - a[1]
        denom = direction[0] * ez - direction[1] * ex
        if abs(denom) < 1e-12:
            continue
        rx = a[0] - point[0]
        rz = a[1] - point[1]
        t = (rx * ez - rz * ex) / denom
        u = (rx * direction[1] - rz * direction[0]) / denom
        if -1e-9 <= u <= 1.0 + 1e-9:
            hits.append((point[0] + direction[0] * t, point[1] + direction[1] * t))
    unique: List[Tuple[float, float]] = []
    for hit in hits:
        if not any(
            abs(hit[0] - q[0]) < 1e-9 and abs(hit[1] - q[1]) < 1e-9 for q in unique
        ):
            unique.append(hit)
    if len(unique) < 2:
        return None
    unique.sort(key=lambda q: (q[0], q[1]))
    return (unique[0], unique[-1])


def _perpendicular_bisector_3d(
    p: Tuple[float, float], q: Tuple[float, float]
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Midpoint and direction of the bisector of two points in the sheet plane."""
    mid = ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)
    dx = q[0] - p[0]
    dz = q[1] - p[1]
    norm = math.hypot(dx, dz)
    if norm <= 1e-12:
        return mid, (1.0, 0.0)
    return mid, (dz / norm, -dx / norm)


def _corner_crease(nose_v: float, center_u: float = 0.5, side: str = "left") -> Tuple[Vec2, Vec2]:
    """Crease that folds the upper corner onto the centre line.

    The crease is the perpendicular bisector of the corner and its landing
    point, computed in the *real* geometry of the sheet, so the corner lands
    exactly on the centre line even though the sheet is not square.
    """
    center_z = (center_u - 0.5) * SHEET_WIDTH_M
    corner = _uv_to_sheet_plane((0.0 if side == "left" else 1.0, 1.0))
    target = _uv_to_sheet_plane((center_u, nose_v))
    mid, direction = _perpendicular_bisector_3d(corner, target)
    clipped = _clip_line_to_rect(mid, direction, max_z=center_z) if side == "left" else _clip_line_to_rect(mid, direction, min_z=center_z)
    if clipped is None:
        return ((0.0, 0.5), (center_u, 1.0)) if side == "left" else ((center_u, 1.0), (1.0, 0.5))
    uv0, uv1 = _sheet_plane_to_uv(clipped[0]), _sheet_plane_to_uv(clipped[1])
    return (uv0, uv1) if side == "left" else (uv1, uv0)


def _mirror_crease(crease: Tuple[Vec2, Vec2], center_u: float = 0.5) -> Tuple[Vec2, Vec2]:
    """Mirror a crease across the vertical centre line of the sheet."""
    return (
        (2.0 * center_u - crease[1][0], crease[1][1]),
        (2.0 * center_u - crease[0][0], crease[0][1]),
    )


def _collar_crease(corner_p0: Vec2, corner_p1: Vec2, center_u: float = 0.5, side: str = "left") -> Tuple[Vec2, Vec2]:
    """Crease that folds the slanted edge of the nose onto the centre line.

    Computes the exact angle bisector between the rearward ray along the
    corner crease and the rearward centreline (-x) passing through their
    intersection on z=center_z, then clips to the active half-sheet.
    """
    center_z = (center_u - 0.5) * SHEET_WIDTH_M
    a = _uv_to_sheet_plane(corner_p0)
    b = _uv_to_sheet_plane(corner_p1)
    if a[0] >= b[0]:
        hi, lo = a, b
    else:
        hi, lo = b, a
    dx = lo[0] - hi[0]
    dz = lo[1] - hi[1]
    if abs(dz) > 1e-12:
        t_c = (center_z - hi[1]) / dz
        apex = (hi[0] + t_c * dx, center_z)
    else:
        apex = (0.5 * SHEET_LENGTH_M, center_z)
    norm = math.hypot(dx, dz)
    edge_dir = (dx / norm, dz / norm) if norm > 1e-12 else (-1.0, 0.0)
    centre_dir = (-1.0, 0.0)
    bisector = (edge_dir[0] + centre_dir[0], edge_dir[1] + centre_dir[1])
    bnorm = math.hypot(*bisector)
    bisector = (bisector[0] / bnorm, bisector[1] / bnorm) if bnorm > 1e-12 else (-1.0, 0.0)
    clipped = _clip_line_to_rect(apex, bisector, max_z=center_z) if side == "left" else _clip_line_to_rect(apex, bisector, min_z=center_z)
    if clipped is None:
        return ((0.0, 0.0), (center_u, 1.0)) if side == "left" else ((center_u, 1.0), (1.0, 0.0))
    p0 = _sheet_plane_to_uv(clipped[0])
    p1 = _sheet_plane_to_uv(clipped[1])
    return ((p0, p1) if p0[1] <= p1[1] else (p1, p0)) if side == "left" else ((p0, p1) if p0[1] >= p1[1] else (p1, p0))


def mesh_payload(mesh: OrigamiMesh) -> Dict[str, Any]:
    """Serialise a folded mesh into a JSON friendly payload."""
    lo, hi = mesh.bounds()
    flat_positions: List[float] = []
    for point in mesh.positions:
        flat_positions.extend(point)
    flat_normals: List[float] = []
    for normal in mesh.normals:
        flat_normals.extend(normal)
    flat_uvs: List[float] = []
    for uv in mesh.uvs:
        flat_uvs.extend(uv)
    flat_indices: List[int] = []
    for tri in mesh.indices:
        flat_indices.extend(tri)
    return {
        "archetype": mesh.archetype,
        "alpha": mesh.alpha,
        "positions": flat_positions,
        "normals": flat_normals,
        "uvs": flat_uvs,
        "indices": flat_indices,
        "layer_counts": [float(v) for v in mesh.layer_counts],
        "crease_weights": [float(v) for v in mesh.crease_weights],
        "elastic_weights": [float(v) for v in mesh.elastic_weights],
        "twist_weights": [float(v) for v in mesh.twist_weights],
        "paper_sides": [float(v) for v in mesh.paper_sides],
        "paper_thickness_m": mesh.paper_thickness_m,
        "layer_pitch_m": mesh.layer_pitch_m,
        "max_layers": mesh.max_layers,
        "scale": mesh.scale,
        "folds": list(mesh.folds),
        "bounds": {"min": list(lo), "max": list(hi)},
        "stats": {
            "vertices": mesh.vertex_count,
            "triangles": mesh.triangle_count,
            "surface_area_m2": mesh.surface_area(),
        },
    }


def apply_aeroelastic(
    mesh: OrigamiMesh, bend_deg: float = 0.0, twist_deg: float = 0.0
) -> OrigamiMesh:
    """Deform a mesh with the passive aero-elastic bending and twist.

    The deformation is driven by the per-vertex elastic weight (spanwise
    station of the wing) and twist weight (chordwise station), so the
    deformation is C1 continuous and the keel stays rigid.

    This is a **utility of the aero-elastic pipeline and of the unit tests**,
    not part of the production render path: the renderer keeps the mesh
    undeformed and transports the physical values to the shader instead
    (§A-15, the physics stays one-directional).  Calling it therefore changes
    the geometry on purpose and only where the caller asks for it.
    """
    if bend_deg == 0.0 and twist_deg == 0.0:
        return mesh
    bend = math.radians(bend_deg)
    twist = math.radians(twist_deg)
    positions: List[Vec3] = []
    for index, point in enumerate(mesh.positions):
        elastic = mesh.elastic_weights[index]
        chord = mesh.twist_weights[index]
        normal = mesh.normals[index]
        offset = elastic * elastic * bend * 0.25
        lateral = elastic * chord * twist
        positions.append(
            (
                point[0] + normal[0] * lateral,
                point[1] + normal[1] * lateral + offset,
                point[2] + normal[2] * lateral,
            )
        )
    mesh.positions = positions
    return mesh


def build_pattern(
    archetype: str,
    params: Optional[Dict[str, float]] = None,
    alpha: float = 1.0,
) -> CreasePattern:
    """Compile the flat crease pattern of one archetype."""
    params = params or {}
    keel_beta = float(params.get("keel_beta_deg", KEEL_V_GAP_DEG))
    fold_leading = float(params.get("fold_leading_deg", 0.0))
    fold_tip = float(params.get("fold_tip_deg", 0.0))
    elevon = float(params.get("elevon_deg", 0.0))
    fold_trailing = float(params.get("fold_trailing_deg", 15.0))
    dihedral = float(params.get("dihedral_deg", 5.0))
    creases = _archetype_creases(
        archetype, keel_beta, fold_leading, fold_tip, elevon, fold_trailing, dihedral
    )
    sheet = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    return _compile_pattern(
        archetype, ARCHETYPE_LABELS.get(archetype, archetype), sheet, creases, alpha
    )


#: Wing-crease sweep in sheet-u units from the tip to the nose end.
#: Matches ``_LEADING_SWEEP_U`` used for the wing fold (sheet units).
_LEADING_SWEEP_U: float = 0.05

#: Reference mean chord for f/c normalisation (m).  Origami geometry only;
#: consumed via :func:`extract_aero_parameters`.
_REFERENCE_MAC_M: float = 0.10


# Public aliases for cross-module origami layout & compiler usage
corner_crease = _corner_crease
mirror_crease = _mirror_crease
collar_crease = _collar_crease

# Backward-compatible re-exports from extracted legacy archetypes module
from milcy.origami._legacy_archetypes import (  # noqa: E402
    _archetype_creases as _archetype_creases,
    apply_aero_parameters as apply_aero_parameters,
    archetype_catalog as archetype_catalog,
    extract_aero_parameters as extract_aero_parameters,
)
