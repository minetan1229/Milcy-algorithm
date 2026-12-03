"""3D skinning mesh builder, roll-bezier crease fillets, and JSON mesh payload."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from milcy.origami._domain_archetypes import build_pattern
from milcy.origami._domain_core import (
    CAMBER_SPAN_M,
    CREASE_DEGENERATE_DENOM,
    LAYER_PITCH_M,
    PACKET_CAMBER_M,
    ROLL_SAMPLES,
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    VISUAL_THICKNESS_M,
    Crease,
    CreaseLink,
    CreasePattern,
    FoldedFace,
    Vec2,
    Vec3,
    _add3,
    _compile_pattern,
    _cross3,
    _dot3,
    _finite3,
    _fold_faces,
    _len3,
    _poly3d_centroid,
    _scale3,
    _sub3,
    _unit3,
    assign_layers,
    fold_sequence,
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
