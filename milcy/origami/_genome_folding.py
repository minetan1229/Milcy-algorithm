"""Origami genome constructors, crease conversion, and 3D folding execution."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from milcy.origami._genome_models import (
    _FOLD_TYPE_ALIASES,
    LAYER_ORDER_ABOVE,
    LAYER_ORDER_AUTO,
    LAYER_ORDER_BELOW,
    MAX_FOLD_ANGLE_DEG,
    MIN_FOLD_ANGLE_DEG,
    SHEET_OUTLINE,
    SYMMETRY_LEFT,
    SYMMETRY_RIGHT,
    SYMMETRY_SYMMETRIC,
    FoldStep,
    GenomeGeometry,
    OrigamiGenome,
    _clamp,
)
from milcy.origami.domain import (
    ARCHETYPE_LABELS,
    Crease,
    CreasePattern,
    FoldedFace,
    Vec2,
    Vec3,
    _archetype_creases,
    _fold_faces as engine_fold_faces,
    assign_layers,
    compile_creases,
)
from milcy.origami.validation_fixes import planform_area_silhouette

def genome_from_creases(
    creases: Sequence[Crease],
    key: str = "program",
    label: str = "fold programme",
    sheet: Optional[Sequence[Vec2]] = None,
) -> OrigamiGenome:
    """Wrap an existing crease programme into a genome.

    This is how the known-good archetypes become individuals of the search
    population: the genetic algorithm can then start from a design that is
    already throwable and mutate it, instead of having to rediscover the
    keel from scratch.
    """
    steps: List[FoldStep] = []
    for index, crease in enumerate(creases):
        if crease.side > 0:
            symmetry = SYMMETRY_LEFT
        elif crease.side < 0:
            symmetry = SYMMETRY_RIGHT
        else:
            symmetry = SYMMETRY_SYMMETRIC
        magnitude = abs(float(crease.angle_deg))
        mountain = bool(crease.up)
        group: Tuple[str, ...] = tuple(crease.groups) if crease.groups else ()
        set_group = crease.set_group or (group[0] if group else "base")
        pair = crease.set_group_pair
        steps.append(
            FoldStep(
                step_index=index + 1,
                crease_line=((float(crease.p0[0]), float(crease.p0[1])),
                             (float(crease.p1[0]), float(crease.p1[1]))),
                fold_angle_deg=magnitude if mountain else -magnitude,
                symmetry=symmetry,
                layer_order=LAYER_ORDER_AUTO,
                target_face_ids=(),
                group=group,
                set_group=set_group,
                set_group_pair=(pair[0], pair[1]) if pair else None,
                level=int(crease.level),
                residual_deg=float(crease.residual_deg),
                mountain=mountain,
                label=str(crease.key),
            )
        )
    return OrigamiGenome(
        steps=steps,
        sheet=list(sheet) if sheet else list(SHEET_OUTLINE),
        key=key,
        label=label,
        seed=0,
        strategy="archetype",
        meta={"step_count": len(steps)},
    )


def genome_from_archetype(
    archetype: str,
    params: Optional[Dict[str, float]] = None,
) -> OrigamiGenome:
    """The fold programme of one of the classic archetypes, as a genome."""

    values = params or {}
    creases = _archetype_creases(
        archetype,
        float(values.get("keel_beta_deg", 3.0)),
        float(values.get("fold_leading_deg", 0.0)),
        float(values.get("fold_tip_deg", 0.0)),
        float(values.get("elevon_deg", 0.0)),
        float(values.get("fold_trailing_deg", 15.0)),
        float(values.get("dihedral_deg", 5.0)),
    )
    return genome_from_creases(
        creases,
        key=archetype,
        label=ARCHETYPE_LABELS.get(archetype, archetype),
    )


def _fold_sense(value: Any, field: str, index: int) -> bool:
    """Resolve the fold sense of one step from a ``fold_type`` field.

    ``value`` is either the boolean sense itself or the name of a sense.
    A name that is not known is an error: guessing "mountain" would turn
    every valley fold of a genome into a mountain fold.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _FOLD_TYPE_ALIASES:
            return _FOLD_TYPE_ALIASES[key]
        raise ValueError(
            f"step {index}: unknown {field} {value!r}; expected 'mountain' or 'valley'"
        )
    raise ValueError(
        f"step {index}: {field} must be a string or a boolean, got {type(value).__name__}"
    )


def genome_from_dict(payload: Dict[str, Any]) -> OrigamiGenome:
    """Rebuild a genome from its JSON representation.

    The API accepts a genome from a client, so the dictionary form has to
    be parsed back into the data model without losing anything.

    The fold sense of a step is read from its ``fold_type`` field: the name
    of the sense (``"mountain"`` / ``"valley"``, the Japanese ``"山"`` /
    ``"谷"`` are accepted as well) or the boolean itself.  An unknown name
    is rejected with a :class:`ValueError` instead of being read as a
    mountain fold.  When the field is missing the boolean ``mountain`` key
    is used, and when that is missing too the sense follows the sign of the
    fold angle.  The angle that comes back carries the resolved sense in its
    sign (positive = mountain, negative = valley) and keeps its magnitude,
    which is the invariant the :class:`FoldStep` documents.

    The envelope of :func:`genome_payload` (``{"genome": {...}}``) is
    accepted as well, so a payload can be posted back as it was received.
    """
    if not isinstance(payload, dict):
        raise ValueError("a genome payload must be an object")
    if "steps" not in payload and isinstance(payload.get("genome"), dict):
        payload = payload["genome"]
    steps: List[FoldStep] = []
    for index, raw in enumerate(payload.get("steps") or [], start=1):
        line = raw.get("crease_line") or []
        if len(line) != 2:
            raise ValueError("every fold step needs a crease line with two points")
        p0 = (float(line[0][0]), float(line[0][1]))
        p1 = (float(line[1][0]), float(line[1][1]))
        angle = float(raw.get("fold_angle_deg", 0.0))
        magnitude = abs(_clamp(angle, MIN_FOLD_ANGLE_DEG, MAX_FOLD_ANGLE_DEG))
        fold_type = raw.get("fold_type")
        if fold_type is None:
            sense = raw.get("mountain")
            if sense is None:
                mountain = angle >= 0.0
            else:
                mountain = _fold_sense(sense, "mountain", index)
        else:
            mountain = _fold_sense(fold_type, "fold_type", index)
        # The sign of the angle carries the sense: the magnitude is kept
        # exactly, the sign follows the resolved sense.
        signed_angle = magnitude if mountain else -magnitude
        group = raw.get("group") or ()
        if isinstance(group, str):
            group = (group,)
        pair = raw.get("set_group_pair")
        steps.append(
            FoldStep(
                step_index=int(raw.get("step_index", index)),
                crease_line=(p0, p1),
                fold_angle_deg=signed_angle,
                symmetry=str(raw.get("symmetry", SYMMETRY_SYMMETRIC)),
                layer_order=str(raw.get("layer_order", LAYER_ORDER_AUTO)),
                target_face_ids=tuple(int(v) for v in (raw.get("target_face_ids") or ())),
                group=tuple(str(v) for v in group),
                set_group=str(raw.get("set_group", "base")),
                set_group_pair=(str(pair[0]), str(pair[1])) if pair else None,
                level=int(raw.get("level", 0)),
                residual_deg=float(raw.get("residual_deg", 0.0)),
                mountain=mountain,
                label=str(raw.get("label", "")),
            )
        )
    sheet = payload.get("sheet") or SHEET_OUTLINE
    return OrigamiGenome(
        steps=steps,
        sheet=[(float(point[0]), float(point[1])) for point in sheet],
        key=str(payload.get("key", "program")),
        label=str(payload.get("label", "fold programme")),
        seed=int(payload.get("seed", 0)),
        strategy=str(payload.get("strategy", "custom")),
        meta=dict(payload.get("meta") or {}),
    )


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def genome_to_creases(genome: OrigamiGenome) -> List[Crease]:
    """Translate a genome into the crease list of the folding engine."""
    creases: List[Crease] = []
    for step in genome.steps:
        (u0, v0), (u1, v1) = step.crease_line
        if symmetry_side(step.symmetry) == 0:
            side = 0
        else:
            side = symmetry_side(step.symmetry)
        creases.append(
            Crease(
                key=f"step{step.step_index:02d}",
                p0=(float(u0), float(v0)),
                p1=(float(u1), float(v1)),
                angle_deg=float(step.angle_magnitude_deg),
                side=int(side),
                up=bool(step.mountain),
                level=int(step.level),
                groups=None if not step.group else tuple(step.group),
                set_group=None
                if step.set_group_pair is not None
                else (None if step.set_group in step.group else step.set_group),
                set_group_pair=step.set_group_pair,
                residual_deg=float(step.residual_deg),
            )
        )
    return creases


def symmetry_side(symmetry: str) -> int:
    """Map a symmetry mode onto the engine's ``side`` convention."""
    if symmetry == SYMMETRY_SYMMETRIC:
        return 0
    if symmetry == SYMMETRY_LEFT:
        return 1
    if symmetry == SYMMETRY_RIGHT:
        return -1
    return 0


def _group_order(genome: OrigamiGenome) -> Dict[str, int]:
    """Stack order hint per group derived from the layer order rules."""
    order: Dict[str, int] = {}
    for step in genome.steps:
        if step.layer_order == LAYER_ORDER_ABOVE:
            # The moving half has to end up on top of the static half.
            order[step.set_group] = order.get(step.set_group, 0) + 1
            for name in step.group:
                order[name] = order.get(name, 0) - 1
        elif step.layer_order == LAYER_ORDER_BELOW:
            order[step.set_group] = order.get(step.set_group, 0) - 1
            for name in step.group:
                order[name] = order.get(name, 0) + 1
    return order


def fold_genome(
    genome: OrigamiGenome,
    alpha: float = 1.0,
    paper_gsm: float = 100.0,
) -> GenomeGeometry:
    """Execute a fold programme and return the resulting solid.

    The programme is evaluated in the order in which it is written: every
    crease cuts the panels it crosses along the *current* position of its
    line and rotates the moving half about that line, so the result is the
    state a pair of hands would actually produce.
    """
    creases = genome_to_creases(genome)
    pattern = compile_creases(creases, genome.sheet, alpha, genome.key, genome.label)
    faces = _fold_faces(pattern)
    # Normalize ventral-keel vertical datum so wing root sits at y=0 and ventral keel hangs at y <= 0
    body_ys = [pt[1] for f in faces if f.group in ("body_l", "body_r") for pt in f.poly3d]
    wing_ys = [pt[1] for f in faces if f.group in ("wing_l", "wing_r") for pt in f.poly3d]
    if body_ys and wing_ys:
        y_body_min = min(body_ys)
        y_wing_root = min(wing_ys)
        if y_body_min >= -1.0e-5 and y_wing_root > 1.0e-4:
            from dataclasses import replace as _dc_replace

            y_datum = max(pt[1] for f in faces for pt in f.poly3d)
            faces = [
                _dc_replace(
                    f,
                    poly3d=[(p[0], p[1] - y_datum, p[2]) for p in f.poly3d],
                    centroid3d=(f.centroid3d[0], f.centroid3d[1] - y_datum, f.centroid3d[2]),
                )
                for f in faces
            ]
    layers = assign_layers(faces, _group_order(genome))

    areal_density = max(float(paper_gsm), 1.0e-3) * 1.0e-3  # g/m^2 -> kg/m^2
    total_area = sum(face.area_m2 for face in faces)
    mass = max(areal_density * total_area, 1.0e-9)

    if faces:
        cx = sum(face.area_m2 * face.centroid3d[0] for face in faces) / total_area
        cy = sum(face.area_m2 * face.centroid3d[1] for face in faces) / total_area
        cz = sum(face.area_m2 * face.centroid3d[2] for face in faces) / total_area
    else:
        cx = cy = cz = 0.0
    cg: Vec3 = (cx, cy, cz)

    tensor = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for face in faces:
        poly = face.poly3d
        n_pts = len(poly)
        if n_pts < 3:
            continue
        p0 = poly[0]
        for k in range(1, n_pts - 1):
            p1 = poly[k]
            p2 = poly[k + 1]
            v10 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
            v20 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
            cross_x = v10[1] * v20[2] - v10[2] * v20[1]
            cross_y = v10[2] * v20[0] - v10[0] * v20[2]
            cross_z = v10[0] * v20[1] - v10[1] * v20[0]
            tri_area = 0.5 * math.sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z)
            if tri_area <= 1.0e-12:
                continue
            tri_mass = areal_density * tri_area
            tc_x = (p0[0] + p1[0] + p2[0]) / 3.0
            tc_y = (p0[1] + p1[1] + p2[1]) / 3.0
            tc_z = (p0[2] + p1[2] + p2[2]) / 3.0

            pts = (p0, p1, p2)
            dp = [
                (pts[0][0] - tc_x, pts[0][1] - tc_y, pts[0][2] - tc_z),
                (pts[1][0] - tc_x, pts[1][1] - tc_y, pts[1][2] - tc_z),
                (pts[2][0] - tc_x, pts[2][1] - tc_y, pts[2][2] - tc_z),
            ]
            m_xx = (tri_mass / 12.0) * sum(d[0] * d[0] for d in dp)
            m_yy = (tri_mass / 12.0) * sum(d[1] * d[1] for d in dp)
            m_zz = (tri_mass / 12.0) * sum(d[2] * d[2] for d in dp)
            m_xy = (tri_mass / 12.0) * sum(d[0] * d[1] for d in dp)
            m_xz = (tri_mass / 12.0) * sum(d[0] * d[2] for d in dp)
            m_yz = (tri_mass / 12.0) * sum(d[1] * d[2] for d in dp)

            tr_m = m_xx + m_yy + m_zz
            i_loc_xx = tr_m - m_xx
            i_loc_yy = tr_m - m_yy
            i_loc_zz = tr_m - m_zz
            i_loc_xy = -m_xy
            i_loc_xz = -m_xz
            i_loc_yz = -m_yz

            dx = tc_x - cx
            dy = tc_y - cy
            dz = tc_z - cz
            r2 = dx * dx + dy * dy + dz * dz

            tensor[0][0] += i_loc_xx + tri_mass * (r2 - dx * dx)
            tensor[1][1] += i_loc_yy + tri_mass * (r2 - dy * dy)
            tensor[2][2] += i_loc_zz + tri_mass * (r2 - dz * dz)
            tensor[0][1] += i_loc_xy - tri_mass * (dx * dy)
            tensor[0][2] += i_loc_xz - tri_mass * (dx * dz)
            tensor[1][2] += i_loc_yz - tri_mass * (dy * dz)
    tensor[1][0] = tensor[0][1]
    tensor[2][0] = tensor[0][2]
    tensor[2][1] = tensor[1][2]

    lo, hi = _solid_bounds(faces)
    span = max(hi[2] - lo[2], 1.0e-6)
    length = max(hi[0] - lo[0], 1.0e-6)
    wing_area = _planform_area(faces)
    chord = max(length, 1.0e-6)

    return GenomeGeometry(
        genome=genome,
        pattern=pattern,
        faces=faces,
        layers=layers,
        mass_kg=mass,
        cg=cg,
        inertia_tensor_kgm2=tensor,
        roll_inertia_kgm2=max(tensor[0][0], 1.0e-12),
        pitch_inertia_kgm2=max(tensor[2][2], 1.0e-12),
        yaw_inertia_kgm2=max(tensor[1][1], 1.0e-12),
        wing_area_m2=wing_area,
        span_m=span,
        length_m=length,
        chord_m=chord,
        total_area_m2=total_area,
        max_layers=layers.max_layers,
    )


def _fold_faces(pattern: CreasePattern) -> List[FoldedFace]:
    """Local import shim so the engine internals stay private."""

    return engine_fold_faces(pattern)


def _solid_bounds(faces: Sequence[FoldedFace]) -> Tuple[Vec3, Vec3]:
    if not faces:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    for face in faces:
        for point in face.poly3d:
            for axis in range(3):
                lo[axis] = min(lo[axis], point[axis])
                hi[axis] = max(hi[axis], point[axis])
    return (tuple(lo), tuple(hi))  # type: ignore[return-value]


def _planform_area(faces: Sequence[FoldedFace]) -> float:
    """Planform (silhouette shadow) area of the folded solid on the XZ plane without double-counting stacked layers."""

    sil = planform_area_silhouette(faces)
    if sil > 1.0e-7:
        return float(sil)
    total = 0.0
    for face in faces:
        if len(face.poly3d) < 3:
            continue
        area = 0.0
        for index in range(len(face.poly3d)):
            a = face.poly3d[index]
            b = face.poly3d[(index + 1) % len(face.poly3d)]
            area += a[0] * b[2] - b[0] * a[2]
        total += abs(0.5 * area)
    return max(total, 1.0e-9)
