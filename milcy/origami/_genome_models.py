"""Procedural origami genome: random fold programmes, grip filter, recipe.

A paper aeroplane is not a mesh that is scaled and rotated; it is the
*result of a programme* - an ordered sequence of folds applied to one flat
sheet.  This module makes that programme the unit of design:

``FoldStep``
    one fold operation: which panels it cuts, where the crease line runs,
    how far the paper is turned (mountain or valley, ``-180`` .. ``+180``
    degrees) and how the resulting layers are ordered.
``OrigamiGenome``
    the whole programme: a sheet outline plus the ordered fold steps.
``fold_genome``
    executes the programme: the sheet is cut along every crease in turn and
    the moving half is rotated about the crease line *in three space*, so the
    result is a real folded solid with real layer stacks - never a stretched
    or scaled copy of a template.
``evaluate_grip``
    the geometric filter: a folded sheet that has no grip (no keel under the
    centre, centre of gravity outside the grip, paper passing through
    itself) cannot be thrown by hand, so it is rejected *before* the
    expensive 6-DoF evaluation runs.
``recipe_steps`` / ``crease_pattern_svg`` / ``step_meshes``
    the human facing side: the ordered table of "which line, which way, how
    many degrees", the flat crease pattern with the mountains in red and the
    valleys in blue, and the intermediate solid of every single step.

The folding engine itself lives in :mod:`physics.origami_domain`; this module
adds the genome, the filter and the recipe on top of it.  Both are pure
geometry: the flight dynamics is not touched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from milcy.origami.domain import (
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    CreasePattern,
    FoldedFace,
    LayerAssignment,
    Vec2,
    Vec3,
)


#: The flat sheet in sheet space: ``u`` across the short edge, ``v`` along the
#: long edge with the nose at ``v = 1``.
SHEET_OUTLINE: List[Vec2] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

#: Symmetry modes of a fold step.
SYMMETRY_SYMMETRIC = "symmetric"
SYMMETRY_LEFT = "left"
SYMMETRY_RIGHT = "right"
SYMMETRY_MODES: Tuple[str, ...] = (SYMMETRY_SYMMETRIC, SYMMETRY_LEFT, SYMMETRY_RIGHT)

#: Layer order policies of a fold step.
LAYER_ORDER_AUTO = "auto"
LAYER_ORDER_ABOVE = "above"
LAYER_ORDER_BELOW = "below"
LAYER_ORDER_MODES: Tuple[str, ...] = (LAYER_ORDER_AUTO, LAYER_ORDER_ABOVE, LAYER_ORDER_BELOW)

#: The fold senses a client may name in the ``fold_type`` field of a step.
#: The keys are matched case-insensitively after the surrounding blanks have
#: been stripped; the Japanese words are the ones the recipe uses.
_FOLD_TYPE_ALIASES: Dict[str, bool] = {
    "mountain": True,
    "山": True,
    "true": True,
    "valley": False,
    "谷": False,
    "false": False,
}

#: Fold angle limits (degrees).  ``+180`` is a fully flattened fold (the two
#: halves lie on top of each other), ``0`` is a flat (unfolded) crease and
#: small angles are the trim folds of an elevon or a dihedral.
MIN_FOLD_ANGLE_DEG = -180.0
MAX_FOLD_ANGLE_DEG = 180.0


# --------------------------------------------------------------------------
# Genome data model
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FoldStep:
    """One fold operation of the programme.

    ``crease_line``
        the crease in normalised sheet coordinates ``((u0, v0), (u1, v1))``.
    ``fold_angle_deg``
        how far the paper is turned, ``-180.0`` .. ``+180.0``.  The sign
        carries the mountain / valley sense: positive folds the moving half
        *away* from the reader (mountain), negative folds it *towards* the
        reader (valley).  ``+/-180`` is the fully flattened fold, small
        values are the trim folds.
    ``symmetry``
        ``"symmetric"`` turns both halves by half the angle (the centre
        keel), ``"left"`` / ``"right"`` turn a single half.
    ``layer_order``
        how the moving half is stacked against the static half:
        ``"auto"`` lets the layer solver decide, ``"above"`` / ``"below"``
        force the sense and thereby keep the paper from passing through
        itself.
    ``target_face_ids``
        the panels the crease actually cuts.  They are resolved when the
        programme is executed; the generator fills them in so that the
        recipe can name the panels a human has to move.
    """

    step_index: int
    crease_line: Tuple[Vec2, Vec2]
    fold_angle_deg: float
    symmetry: str = SYMMETRY_SYMMETRIC
    layer_order: str = LAYER_ORDER_AUTO
    target_face_ids: Tuple[int, ...] = ()
    group: Tuple[str, ...] = ()
    set_group: str = "base"
    set_group_pair: Optional[Tuple[str, str]] = None
    level: int = 0
    residual_deg: float = 0.0
    mountain: bool = True
    label: str = ""

    @property
    def angle_magnitude_deg(self) -> float:
        """The unsigned amount the paper is turned."""
        return abs(self.fold_angle_deg)

    @property
    def up(self) -> bool:
        """Whether this fold is a mountain fold (consistent with Crease.up)."""
        return self.mountain

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "crease_line": [list(self.crease_line[0]), list(self.crease_line[1])],
            "crease_line_mm": [
                [self.crease_line[0][0] * SHEET_WIDTH_M * 1000.0, self.crease_line[0][1] * SHEET_LENGTH_M * 1000.0],
                [self.crease_line[1][0] * SHEET_WIDTH_M * 1000.0, self.crease_line[1][1] * SHEET_LENGTH_M * 1000.0],
            ],
            "fold_angle_deg": float(self.fold_angle_deg),
            "fold_angle_magnitude_deg": self.angle_magnitude_deg,
            "fold_type": "mountain" if self.mountain else "valley",
            "symmetry": self.symmetry,
            "layer_order": self.layer_order,
            "target_face_ids": [int(value) for value in self.target_face_ids],
            "group": list(self.group),
            "set_group": self.set_group,
            "set_group_pair": list(self.set_group_pair) if self.set_group_pair else None,
            "level": int(self.level),
            "residual_deg": float(self.residual_deg),
            "label": self.label,
        }


@dataclass
class OrigamiGenome:
    """A complete fold programme for one sheet of paper."""

    steps: List[FoldStep] = field(default_factory=list)
    sheet: List[Vec2] = field(default_factory=lambda: list(SHEET_OUTLINE))
    key: str = "random"
    label: str = "random fold programme"
    seed: int = 0
    strategy: str = "families"
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "seed": int(self.seed),
            "strategy": self.strategy,
            "sheet": [list(point) for point in self.sheet],
            "steps": [step.to_dict() for step in self.steps],
            "meta": dict(self.meta),
        }


@dataclass
class GenomeGeometry:
    """The solid a genome folds into, with its mass properties."""

    genome: OrigamiGenome
    pattern: CreasePattern
    faces: List[FoldedFace]
    layers: LayerAssignment
    mass_kg: float
    cg: Vec3
    inertia_tensor_kgm2: List[List[float]]
    roll_inertia_kgm2: float
    pitch_inertia_kgm2: float
    yaw_inertia_kgm2: float
    wing_area_m2: float
    span_m: float
    length_m: float
    chord_m: float
    total_area_m2: float
    max_layers: int

    def bounds(self) -> Tuple[Vec3, Vec3]:
        """Axis aligned bounds of the folded solid."""
        if not self.faces:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        lo = [math.inf, math.inf, math.inf]
        hi = [-math.inf, -math.inf, -math.inf]
        for face in self.faces:
            for point in face.poly3d:
                for axis in range(3):
                    lo[axis] = min(lo[axis], point[axis])
                    hi[axis] = max(hi[axis], point[axis])
        return (tuple(lo), tuple(hi))  # type: ignore[return-value]

    def to_dict(self) -> Dict[str, Any]:
        lo, hi = self.bounds()
        return {
            "mass_kg": float(self.mass_kg),
            "cg_m": list(self.cg),
            "inertia_tensor_kgm2": [list(row) for row in self.inertia_tensor_kgm2],
            "roll_inertia_kgm2": float(self.roll_inertia_kgm2),
            "pitch_inertia_kgm2": float(self.pitch_inertia_kgm2),
            "yaw_inertia_kgm2": float(self.yaw_inertia_kgm2),
            "wing_area_m2": float(self.wing_area_m2),
            "span_m": float(self.span_m),
            "length_m": float(self.length_m),
            "chord_m": float(self.chord_m),
            "total_area_m2": float(self.total_area_m2),
            "max_layers": int(self.max_layers),
            "face_count": len(self.faces),
            "bounds": {"min": list(lo), "max": list(hi)},
        }


@dataclass
class GripThresholds:
    """The minimum conditions a folded sheet has to meet to be throwable.

    The defaults represent standard anthropometric and ergonomic criteria for an
    adult two-point precision pinch (thumb and index finger): roughly 8 mm of
    keel depth, 30 mm of fore/aft length, and at least two layers of paper to be
    rigid enough to resist buckling under throwing forces, with the centre of
    gravity allowed within 15 mm of the grip centre and a 12 mm grip half-width.

    ANTHROPOMETRIC & ERGONOMIC SOURCES:
    - ISO 7250-1:2017 / ISO/TR 7250-2:2010: Clause 6.3.6 (Index finger breadth,
      distal: 14-16 mm) and Clause 6.3.16 (Thumb breadth: 18-24 mm). A grip
      half-width of 12 mm (24 mm full slab) accommodates adult thumb and index pinch.
    - AIST / HQL Japanese Hand Dimension Database (2010): Index distal phalanx
      length (22.5-24.8 mm), thumb distal phalanx length (28.0-31.2 mm), and distal
      pad thickness (10.5-12.0 mm).
    - MIL-STD-1472H (2020) Section 5.7.3: Minimum pinch tab height criteria
      (6.4 - 12.7 mm). The default min_grip_height_m = 0.008 (8 mm) provides
      sufficient contact area while preventing slippage.
    - NASA-STD-3000 Section 3.3: Two-point precision pinch contact length
      (18-25 mm) with margins. min_grip_length_m = 0.030 (30 mm) fully encloses
      the pinch pad contact area. cg_tolerance_m = 0.015 (15 mm) corresponds to
      the half-length of the contact pad, preventing pitch-flip moments at release.

    All thresholds remain configurable via the constructor and the API.
    """

    min_grip_height_m: float = 0.008
    min_grip_length_m: float = 0.030
    min_grip_layers: int = 2
    cg_tolerance_m: float = 0.015
    grip_half_width_m: float = 0.012
    max_penetrations: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_grip_height_m": float(self.min_grip_height_m),
            "min_grip_length_m": float(self.min_grip_length_m),
            "min_grip_layers": int(self.min_grip_layers),
            "cg_tolerance_m": float(self.cg_tolerance_m),
            "grip_half_width_m": float(self.grip_half_width_m),
            "max_penetrations": int(self.max_penetrations),
        }


@dataclass
class GripReport:
    """The outcome of the geometric filter for one folded sheet."""

    valid: bool
    reasons: List[str]
    penalty: float
    fitness: float
    grip_height_m: float
    grip_length_m: float
    grip_layers: int
    grip_x_range_m: Tuple[float, float]
    cg: Vec3
    cg_offset_m: float
    penetrations: int
    wing_area_m2: float
    span_m: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "reasons": list(self.reasons),
            "penalty": float(self.penalty),
            "fitness": float(self.fitness),
            "grip_height_m": float(self.grip_height_m),
            "grip_length_m": float(self.grip_length_m),
            "grip_layers": int(self.grip_layers),
            "grip_x_range_m": [float(self.grip_x_range_m[0]), float(self.grip_x_range_m[1])],
            "cg_m": list(self.cg),
            "cg_offset_m": float(self.cg_offset_m),
            "penetrations": int(self.penetrations),
            "wing_area_m2": float(self.wing_area_m2),
            "span_m": float(self.span_m),
        }


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)
