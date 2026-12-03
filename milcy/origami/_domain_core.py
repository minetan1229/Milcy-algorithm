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
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from milcy.origami.validation_fixes import cluster_signed_depth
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
                    )
                    sym_children.append(child_face)
                    produced.append(child_face)
                    next_fid += 1
                if shared is not None and len(sym_children) == 2:
                    c_plus, c_minus = sym_children
                    c_plus.links.append(CreaseLink(crease.key, shared[0], shared[1], c_minus.fid))
                    c_minus.links.append(CreaseLink(crease.key, shared[0], shared[1], c_plus.fid))
            else:
                moving = plus if crease.side > 0 else minus
                static = minus if crease.side > 0 else plus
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
                    links=list(face.links),
                )
                next_fid += 1
                produced.append(parent)
                # Record the shared edge on both halves so the mesh builder can
                # close the crease with a rolled fold.
                child.links.append(CreaseLink(crease.key, shared[0], shared[1], parent.fid))
                parent.links.append(CreaseLink(crease.key, shared[0], shared[1], child.fid))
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
            )
        )
    return folded


def _poly3d_centroid(poly: Sequence[Vec3]) -> Vec3:
    """Area-weighted centroid of a planar polygon."""
    from milcy.origami.validation_fixes import area_weighted_centroid_3d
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
    min_ax = min(p[0] for p in a)
    max_ax = max(p[0] for p in a)
    min_bx = min(p[0] for p in b)
    max_bx = max(p[0] for p in b)
    if max_ax < min_bx - 1e-9 or max_bx < min_ax - 1e-9:
        return False

    min_ay = min(p[1] for p in a)
    max_ay = max(p[1] for p in a)
    min_by = min(p[1] for p in b)
    max_by = max(p[1] for p in b)
    if max_ay < min_by - 1e-9 or max_by < min_ay - 1e-9:
        return False

    for poly in (a, b):
        count = len(poly)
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
            a_lo = min(p[0] * ax0 + p[1] * ax1 for p in a)
            a_hi = max(p[0] * ax0 + p[1] * ax1 for p in a)
            b_lo = min(p[0] * ax0 + p[1] * ax1 for p in b)
            b_hi = max(p[0] * ax0 + p[1] * ax1 for p in b)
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
        for i in members:
            projections[i] = _project_polygon(faces[i].poly3d, ref)
        depths: Dict[int, float] = {}
        for i in members:
            face = faces[i]
            # Use corrected depth calculation that doesn't flip sign based on face normal
            # This fixes the 180-degree fold layer ordering bug
            depths[i] = cluster_signed_depth(face.centroid3d, faces[lead].centroid3d, ref)

        # 3. build the "A is below B" DAG.
        overlaps: Dict[Tuple[int, int], bool] = {}
        for a in members:
            for b in members:
                if a == b:
                    continue
                overlaps[(a, b)] = _convex_overlap(projections[a], projections[b])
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

        longest: Dict[int, int] = {}
        for node in order:
            value = 0
            for prev in members:
                if node in edges[prev]:
                    value = max(value, longest.get(prev, 0) + 1)
            longest[node] = value
            index[faces[node].fid] = value

    max_layers = max(index.values()) + 1 if index else 0
    return LayerAssignment(
        index=index,
        reference=reference,
        max_layers=max_layers,
        has_cycle=has_cycle,
        cycle_face_count=cycle_face_count,
    )


