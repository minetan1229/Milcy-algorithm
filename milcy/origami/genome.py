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

Navigation Guide (AI / Developer Map):
  - Core active pipeline (used by compiler.py / adapter.py / benchmark.py / stl_export.py / view_milcy_elite.py):
      FoldStep, OrigamiGenome, GripThresholds, genome_from_creases, fold_genome,
      detect_penetrations, adjacent_panel_pairs, evaluate_grip, step_meshes
  - Legacy / standalone GA & SVG recipe helpers (not used in Stage 1-4 CLI):
      random_genome, mutate_genome, crossover_genomes, repair_by_mutation,
      genome_from_archetype, genome_to_aircraft_config, recipe_markdown, crease_pattern_svg
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from milcy.origami.domain import (
    LAYER_PITCH_M,
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    Crease,
    CreasePattern,
    FoldedFace,
    LayerAssignment,
    Vec2,
    Vec3,
    assign_layers,
    compile_creases,
)

__all__ = [
    "FoldStep",
    "OrigamiGenome",
    "GenomeGeometry",
    "GripThresholds",
    "GripReport",
    "SHEET_OUTLINE",
    "random_genome",
    "genome_from_creases",
    "genome_from_archetype",
    "genome_from_dict",
    "genome_to_creases",
    "fold_genome",
    "evaluate_grip",
    "detect_penetrations",
    "adjacent_panel_pairs",
    "genome_to_aircraft_config",
    "mutate_genome",
    "crossover_genomes",
    "repair_by_mutation",
    "recipe_steps",
    "recipe_markdown",
    "crease_pattern_svg",
    "step_meshes",
    "genome_payload",
]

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
    max_grip_layers: int = 24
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


# --------------------------------------------------------------------------
# Genome generation
# --------------------------------------------------------------------------
def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


def _random_crease_line(rng: random.Random) -> Tuple[Vec2, Vec2]:
    """A crease line drawn uniformly from the sheet."""
    edge = rng.randrange(4)
    t = rng.uniform(0.15, 0.85)
    if edge == 0:
        p0: Vec2 = (t, 0.0)
    elif edge == 1:
        p0 = (1.0, t)
    elif edge == 2:
        p0 = (1.0 - t, 1.0)
    else:
        p0 = (0.0, 1.0 - t)
    angle = rng.uniform(0.0, math.pi)
    length = rng.uniform(0.25, 1.2)
    p1 = (
        _clamp(p0[0] + length * math.cos(angle), 0.0, 1.0),
        _clamp(p0[1] + length * math.sin(angle), 0.0, 1.0),
    )
    if abs(p1[0] - p0[0]) < 1.0e-6 and abs(p1[1] - p0[1]) < 1.0e-6:
        p1 = (1.0 - p0[0], 1.0 - p0[1])
    return p0, p1


def _family_crease_line(rng: random.Random, family: str) -> Tuple[Vec2, Vec2]:
    """A crease line drawn from one of the classic fold families.

    The *programme* stays random (which family, which angle, which side,
    which order), but the lines themselves stay inside the family of lines a
    human would actually crease: the centre keel, the nose diagonals, the
    transverse wing folds and the trailing edge trims.
    """
    if family == "keel":
        offset = rng.uniform(-0.18, 0.18)
        u = _clamp(0.5 + offset, 0.02, 0.98)
        return (u, 0.0), (u, 1.0)
    if family == "diagonal":
        corner = rng.randrange(4)
        v_end = rng.uniform(0.35, 0.95)
        if corner == 0:
            return (0.0, 0.0), (1.0, v_end)
        if corner == 1:
            return (1.0, 0.0), (0.0, v_end)
        if corner == 2:
            return (1.0, 1.0), (0.0, 1.0 - v_end)
        return (0.0, 1.0), (1.0, 1.0 - v_end)
    if family == "cross":
        v = rng.uniform(0.10, 0.92)
        skew = rng.uniform(-0.15, 0.15)
        return (0.0, _clamp(v - skew, 0.0, 1.0)), (1.0, _clamp(v + skew, 0.0, 1.0))
    if family == "spar":
        v = rng.uniform(0.15, 0.95)
        u0 = rng.uniform(0.05, 0.45)
        u1 = rng.uniform(0.55, 0.95)
        return (u0, v), (u1, v)
    # "free"
    return _random_crease_line(rng)


#: The crease families the generator can draw from.
CREASE_FAMILIES: Tuple[str, ...] = ("keel", "diagonal", "cross", "spar", "free")


def random_genome(
    rng: Optional[random.Random] = None,
    steps: int = 8,
    strategy: str = "families",
    sheet: Optional[Sequence[Vec2]] = None,
    seed: int = 0,
    key: str = "random",
) -> OrigamiGenome:
    """Generate a random fold programme.

    ``strategy="free"`` is generation 0: every crease line, every angle and
    every symmetry is drawn uniformly at random, so the search starts from a
    completely unconstrained population.

    ``strategy="families"`` keeps the *lines* inside the classic fold
    families (keel, nose diagonals, transverse folds, trailing edge trims)
    while the programme itself - which family, which angle, which side, in
    which order, on which panel - stays random.  That population is still
    random but a large part of it can actually be folded by hand, so the
    grip filter has something to select.

    The folds form a tree: the first step cuts the whole sheet, its moving
    half joins a new group, and every later step either continues on the
    base sheet or works on one of the groups a previous step created.  That
    is what makes the programme a *sequence* instead of a bag of creases.
    """
    rng = rng or random.Random(seed)
    outline = list(sheet) if sheet else list(SHEET_OUTLINE)
    total = max(1, int(steps))
    families = CREASE_FAMILIES if strategy != "free" else ("free",)

    # The group pool: the name of the panels a crease may cut.  "base" is
    # the part of the sheet that has not been moved yet.
    groups: List[str] = ["base"]
    programme: List[FoldStep] = []

    for index in range(1, total + 1):
        family = families[rng.randrange(len(families))]
        line = _family_crease_line(rng, family)

        # A fold that keeps the paper together is either symmetric or turns
        # one half; a fold that peels a flap off is always asymmetric.
        if family == "keel" and rng.random() < 0.7:
            symmetry = SYMMETRY_SYMMETRIC
        else:
            symmetry = rng.choice(SYMMETRY_MODES)

        angle_magnitude = rng.uniform(15.0, 180.0)
        mountain = rng.random() < 0.5
        fold_angle = angle_magnitude if mountain else -angle_magnitude

        # The panel the crease cuts: mostly the untouched sheet, sometimes a
        # piece a previous step created.
        source: Tuple[str, ...] = ()
        if len(groups) > 1 and rng.random() < 0.45:
            source = (groups[rng.randrange(1, len(groups))],)
        moving = f"g{index}"

        layer_order = LAYER_ORDER_AUTO
        if rng.random() < 0.35:
            layer_order = LAYER_ORDER_ABOVE if rng.random() < 0.5 else LAYER_ORDER_BELOW

        programme.append(
            FoldStep(
                step_index=index,
                crease_line=line,
                fold_angle_deg=_clamp(fold_angle, MIN_FOLD_ANGLE_DEG, MAX_FOLD_ANGLE_DEG),
                symmetry=symmetry,
                layer_order=layer_order,
                target_face_ids=(),
                group=source,
                set_group=moving,
                mountain=mountain,
                label=f"{family} fold",
            )
        )
        groups.append(moving)

    return OrigamiGenome(
        steps=programme,
        sheet=outline,
        key=key,
        label=f"random fold programme ({strategy}, {total} steps)",
        seed=int(seed),
        strategy=strategy,
        meta={"families": list(families), "step_count": total},
    )


def mutate_genome(
    genome: OrigamiGenome,
    rng: Optional[random.Random] = None,
    mutation_rate: float = 0.5,
    angle_sigma_deg: float = 8.0,
    crease_sigma: float = 0.03,
) -> OrigamiGenome:
    """Return a mutated copy of ``genome``.

    Two systematic, small disturbances that keep the programme structure
    (step count, symmetry, group tree) intact:

    * angle mutation - a fold angle is nudged by a zero-mean Gaussian
      (degrees) and clamped to the physical range;
    * crease micro-movement - a crease endpoint is nudged within the sheet
      and clamped back into ``[0, 1]``.

    The random-generation distribution of :func:`random_genome` is not
    touched; this only produces a neighbouring individual of an existing
    one, which a genetic algorithm uses for hill-climbing and repair.
    """
    rng = rng or random.Random()
    steps: List[FoldStep] = []
    for step in genome.steps:
        fa = step.fold_angle_deg
        (u0, v0), (u1, v1) = step.crease_line
        if rng.random() < mutation_rate:
            if rng.random() < 0.5:
                fa = _clamp(fa + rng.gauss(0.0, angle_sigma_deg), MIN_FOLD_ANGLE_DEG, MAX_FOLD_ANGLE_DEG)
            else:
                u0 = _clamp(u0 + rng.gauss(0.0, crease_sigma), 0.0, 1.0)
                v0 = _clamp(v0 + rng.gauss(0.0, crease_sigma), 0.0, 1.0)
                u1 = _clamp(u1 + rng.gauss(0.0, crease_sigma), 0.0, 1.0)
                v1 = _clamp(v1 + rng.gauss(0.0, crease_sigma), 0.0, 1.0)
        steps.append(
            FoldStep(
                step_index=step.step_index,
                crease_line=((u0, v0), (u1, v1)),
                fold_angle_deg=fa,
                symmetry=step.symmetry,
                layer_order=step.layer_order,
                target_face_ids=step.target_face_ids,
                group=step.group,
                set_group=step.set_group,
                set_group_pair=step.set_group_pair,
                level=step.level,
                residual_deg=step.residual_deg,
                mountain=(not step.mountain) if (fa * step.fold_angle_deg < 0.0) else step.mountain,
                label=step.label,
            )
        )
    return OrigamiGenome(
        steps=steps,
        sheet=genome.sheet,
        key=genome.key,
        label=genome.label,
        seed=genome.seed,
        strategy=genome.strategy,
        meta=dict(genome.meta),
    )


def crossover_genomes(
    a: OrigamiGenome, b: OrigamiGenome, rng: Optional[random.Random] = None
) -> OrigamiGenome:
    """Union crossover: the child's crease set is the union of the parents'.

    Every distinct crease line carried by either parent appears once in the
    child, ordered by first appearance, with the angle of the parent that
    carried it.  All steps cut the base sheet so no dangling group
    references survive; the result is always a foldable programme.  This is
    the "parents' union" crossover: the child inherits the union of the
    parents' folds rather than blending a single shared template.
    """
    rng = rng or random.Random()
    seen: set = set()
    steps: List[FoldStep] = []
    order = (a, b) if rng.random() < 0.5 else (b, a)
    index = 1
    for parent in order:
        for step in parent.steps:
            (p0, p1) = step.crease_line
            key = (round(p0[0], 6), round(p0[1], 6), round(p1[0], 6), round(p1[1], 6))
            if key in seen:
                continue
            seen.add(key)
            steps.append(
                FoldStep(
                    step_index=index,
                    crease_line=step.crease_line,
                    fold_angle_deg=step.fold_angle_deg,
                    symmetry=SYMMETRY_SYMMETRIC,
                    layer_order=LAYER_ORDER_AUTO,
                    target_face_ids=(),
                    group=(),
                    set_group="base",
                    mountain=step.mountain,
                    label=f"union step {index}",
                )
            )
            index += 1
    if not steps:
        # Both parents empty: fall back to a single flat crease so the
        # child stays foldable instead of degenerate.
        steps = [
            FoldStep(
                step_index=1,
                crease_line=((0.5, 0.0), (0.5, 1.0)),
                fold_angle_deg=180.0,
                symmetry=SYMMETRY_SYMMETRIC,
                layer_order=LAYER_ORDER_AUTO,
                target_face_ids=(),
                group=(),
                set_group="base",
                mountain=True,
                label="fallback flat fold",
            )
        ]
    return OrigamiGenome(
        steps=steps,
        sheet=a.sheet,
        key="crossover",
        label="union crossover of two genomes",
        seed=0,
        strategy="crossover",
        meta={"parents": [a.key, b.key], "step_count": len(steps)},
    )


def repair_by_mutation(
    genome: OrigamiGenome,
    rng: Optional[random.Random] = None,
    max_attempts: int = 8,
    paper_gsm: float = 100.0,
) -> OrigamiGenome:
    """Repair an individual by repeated mutation until it passes the grip filter.

    ``genome`` is returned as-is when it already passes.  Otherwise
    :func:`mutate_genome` is applied up to ``max_attempts`` times and the
    first mutant that passes :func:`evaluate_grip` is returned.  If no
    mutant passes, the last mutant is returned.  This systematic
    disturbance operator raises the acceptance rate of the initial
    population without altering the random-generation distribution.
    """
    rng = rng or random.Random()
    if evaluate_grip(fold_genome(genome, paper_gsm=paper_gsm)).valid:
        return genome
    best = genome
    for _ in range(max(1, int(max_attempts))):
        mutant = mutate_genome(genome, rng=rng)
        if evaluate_grip(fold_genome(mutant, paper_gsm=paper_gsm)).valid:
            return mutant
        best = mutant
    return best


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
    from .domain import ARCHETYPE_LABELS, _archetype_creases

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



def _sanitize_finite_deg(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    f = float(val)
    return f if math.isfinite(f) else 0.0


def _rodrigues_rotate(pt: Vec3, origin: Vec3, axis: Vec3, angle_rad: float) -> Vec3:
    """Rotate 3D point ``pt`` around unit ``axis`` passing through ``origin`` by ``angle_rad``."""
    vx = pt[0] - origin[0]
    vy = pt[1] - origin[1]
    vz = pt[2] - origin[2]
    c = math.cos(angle_rad)
    sn = math.sin(angle_rad)
    ux, uy, uz = axis
    dot_uv = ux * vx + uy * vy + uz * vz
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    one_m_c = 1.0 - c
    return (
        origin[0] + vx * c + cx * sn + ux * dot_uv * one_m_c,
        origin[1] + vy * c + cy * sn + uy * dot_uv * one_m_c,
        origin[2] + vz * c + cz * sn + uz * dot_uv * one_m_c,
    )


def _split_poly3d_by_plane(
    poly: Sequence[Vec3],
    origin: Vec3,
    normal: Vec3,
    eps: float = 1.0e-9,
) -> Tuple[List[Vec3], List[Vec3]]:
    """Split convex 3D polygon into (pos_half, neg_half) by plane (origin, normal)."""
    n = len(poly)
    if n < 3:
        return [], []
    dists = [
        (pt[0] - origin[0]) * normal[0]
        + (pt[1] - origin[1]) * normal[1]
        + (pt[2] - origin[2]) * normal[2]
        for pt in poly
    ]
    pos: List[Vec3] = []
    neg: List[Vec3] = []
    for i in range(n):
        j = (i + 1) % n
        pi, pj = poly[i], poly[j]
        di, dj = dists[i], dists[j]
        if di >= -eps:
            pos.append(pi)
        if di <= eps:
            neg.append(pi)
        if (di > eps and dj < -eps) or (di < -eps and dj > eps):
            t = di / (di - dj)
            inter: Vec3 = (
                pi[0] + t * (pj[0] - pi[0]),
                pi[1] + t * (pj[1] - pi[1]),
                pi[2] + t * (pj[2] - pi[2]),
            )
            pos.append(inter)
            neg.append(inter)

    def _dedup(pts: List[Vec3]) -> List[Vec3]:
        out: List[Vec3] = []
        for pt in pts:
            if not out or (
                abs(pt[0] - out[-1][0]) > 1.0e-8
                or abs(pt[1] - out[-1][1]) > 1.0e-8
                or abs(pt[2] - out[-1][2]) > 1.0e-8
            ):
                out.append(pt)
        if len(out) >= 2 and (
            abs(out[0][0] - out[-1][0]) <= 1.0e-8
            and abs(out[0][1] - out[-1][1]) <= 1.0e-8
            and abs(out[0][2] - out[-1][2]) <= 1.0e-8
        ):
            out.pop()
        return out

    pos_clean = _dedup(pos)
    neg_clean = _dedup(neg)
    return (pos_clean if len(pos_clean) >= 3 else []), (neg_clean if len(neg_clean) >= 3 else [])


def _poly3d_area_normal_centroid(poly: Sequence[Vec3]) -> Tuple[float, Vec3, Vec3]:
    """Compute exact area, unit normal, and area-weighted centroid of a planar 3D polygon."""
    if len(poly) < 3:
        return 0.0, (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)
    p0 = poly[0]
    sx = sy = sz = 0.0
    cx_acc = cy_acc = cz_acc = 0.0
    area_acc = 0.0
    for k in range(1, len(poly) - 1):
        p1, p2 = poly[k], poly[k + 1]
        v1x, v1y, v1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        v2x, v2y, v2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = v1y * v2z - v1z * v2y
        ny = v1z * v2x - v1x * v2z
        nz = v1x * v2y - v1y * v2x
        mag = math.sqrt(nx * nx + ny * ny + nz * nz)
        tri_a = 0.5 * mag
        if tri_a > 1.0e-12:
            sx += nx
            sy += ny
            sz += nz
            area_acc += tri_a
            cx_acc += tri_a * (p0[0] + p1[0] + p2[0]) / 3.0
            cy_acc += tri_a * (p0[1] + p1[1] + p2[1]) / 3.0
            cz_acc += tri_a * (p0[2] + p1[2] + p2[2]) / 3.0
    n_mag = math.sqrt(sx * sx + sy * sy + sz * sz)
    normal: Vec3 = (sx / n_mag, sy / n_mag, sz / n_mag) if n_mag > 1.0e-12 else (0.0, 1.0, 0.0)
    cen: Vec3 = (
        (cx_acc / area_acc, cy_acc / area_acc, cz_acc / area_acc)
        if area_acc > 1.0e-12
        else p0
    )
    return area_acc, normal, cen


def _norm3(v: Vec3) -> Vec3:
    m = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if m <= 1.0e-15:
        return (0.0, 0.0, 0.0)
    return (v[0] / m, v[1] / m, v[2] / m)


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3_local(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _dist3(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _apply_rigid_4valent_gusset(
    faces: List[FoldedFace],
    elevon_left_deg: float,
    elevon_right_deg: float,
    layers: Optional[LayerAssignment] = None,
    fid_parent_map: Optional[Dict[int, int]] = None,
    gusset_info_out: Optional[Dict[str, Any]] = None,
) -> List[FoldedFace]:
    """Apply TO-01 Option B: 4-valent vertex rigid gusset folding (straight creases only).

    Zero stretch (0.000 mm), zero area error (0.000 mm^2), zero boundary gap (0.000 mm):
      - ``has_winglet=False``: Single straight diagonal hinge from trailing-edge root A to
        outer hinge tip B; outboard/TE half rotates rigidly by R(u_e, delta).
      - ``has_winglet=True`` & ``delta > 0``: 4-valent vertex V4 at outer elevon hinge tip,
        diagonal hinge V4 -> A, and isometric gusset triangle (V4, P3', P4) on winglet TE
        with w = ||dp||^2 / (2 * (dp . e_wl)).
      - ``has_winglet=True`` & ``delta < 0``: 4-valent vertex V4 at inner elevon hinge root,
        diagonal hinge V4 -> P3, and isometric gusset triangle (V4, A', P4) on body TE
        with w_b = ||dp||^2 / (2 * (dp . e_bd)).
    Non-finite angles (NaN / ±inf) safely degrade to 0.0 (undeformed).
    """
    el_l = _sanitize_finite_deg(elevon_left_deg)
    el_r = _sanitize_finite_deg(elevon_right_deg)
    if abs(el_l) < 1.0e-6 and abs(el_r) < 1.0e-6:
        return faces
    from dataclasses import replace as _dc_replace

    next_fid = max((int(f.fid) for f in faces), default=-1) + 1
    out_of_bounds = False
    gusset_records: List[Dict[str, Any]] = []

    def _alloc_fid(parent_fid: int) -> int:
        nonlocal next_fid
        assigned = next_fid
        next_fid += 1
        if layers is not None:
            layers.index[assigned] = layers.index.get(parent_fid, 0)
            if parent_fid in layers.reference:
                layers.reference[assigned] = layers.reference[parent_fid]
        if fid_parent_map is not None:
            fid_parent_map[assigned] = parent_fid
        return assigned

    def _make_face(template: FoldedFace, fid: int, poly: List[Vec3]) -> FoldedFace:
        area, normal, cen = _poly3d_area_normal_centroid(poly)
        if _dot3_local(normal, template.normal) < 0.0:
            poly = list(reversed(poly))
            normal = (-normal[0], -normal[1], -normal[2])
        return _dc_replace(
            template,
            fid=fid,
            poly3d=poly,
            normal=normal,
            area_m2=area,
            centroid3d=cen,
        )

    work_faces = list(faces)

    for side, el_deg in (("l", el_l), ("r", el_r)):
        if abs(el_deg) < 1.0e-6:
            continue
        el_group = f"elevon_{side}"
        wl_group = f"winglet_{side}"
        bd_group = f"body_{side}"

        el_indices = [idx for idx, f in enumerate(work_faces) if f.group == el_group and len(f.poly3d) >= 3]
        if not el_indices:
            continue
        wl_indices = [idx for idx, f in enumerate(work_faces) if f.group == wl_group and len(f.poly3d) >= 3]
        bd_indices = [idx for idx, f in enumerate(work_faces) if f.group == bd_group and len(f.poly3d) >= 3]

        # Identify main elevon face (largest area) to locate A, Q_root, Q_out, P3
        main_el_idx = max(el_indices, key=lambda idx: work_faces[idx].area_m2)
        main_el = work_faces[main_el_idx]
        el_pts = list(main_el.poly3d)
        xs = [p[0] for p in el_pts]
        x_te = min(xs)
        x_hinge = max(xs)
        te_pts = [p for p in el_pts if abs(p[0] - x_te) < 1.0e-3]
        hinge_pts = [p for p in el_pts if abs(p[0] - x_hinge) < 1.0e-3]
        if len(te_pts) < 2 or len(hinge_pts) < 2:
            continue
        pt_a = min(te_pts, key=lambda p: abs(p[2]))
        pt_p3 = max(te_pts, key=lambda p: abs(p[2]))
        pt_q_root = min(hinge_pts, key=lambda p: abs(p[2]))
        pt_q_out = max(hinge_pts, key=lambda p: abs(p[2]))

        n_up = main_el.normal
        if n_up[1] < 0.0:
            n_up = (-n_up[0], -n_up[1], -n_up[2])
        theta = math.radians(el_deg)
        has_wl = len(wl_indices) > 0

        if not has_wl or el_deg > 0.0:
            # Hinge line: V4 (= pt_q_out) -> A (= pt_a)
            v4 = pt_q_out
            p_pivot = pt_a
            u_axis = _norm3((v4[0] - p_pivot[0], v4[1] - p_pivot[1], v4[2] - p_pivot[2]))
            # Orient u_axis so that positive theta rotates pt_p3 toward +n_up
            v_test = (pt_p3[0] - v4[0], pt_p3[1] - v4[1], pt_p3[2] - v4[2])
            if _dot3_local(_cross3(u_axis, v_test), n_up) < 0.0:
                u_axis = (-u_axis[0], -u_axis[1], -u_axis[2])

            # Split plane normal pointing toward the moving (trailing/outboard) side (pt_p3)
            n_split = _norm3(_cross3(n_up, (v4[0] - p_pivot[0], v4[1] - p_pivot[1], v4[2] - p_pivot[2])))
            if _dot3_local(n_split, v_test) < 0.0:
                n_split = (-n_split[0], -n_split[1], -n_split[2])

            pt_p3_rot = _rodrigues_rotate(pt_p3, v4, u_axis, theta)
            dp = (pt_p3_rot[0] - pt_p3[0], pt_p3_rot[1] - pt_p3[1], pt_p3_rot[2] - pt_p3[2])

            # If winglet exists, compute gusset point P4 on winglet trailing edge
            wl_target_idx: Optional[int] = None
            pt_p4: Optional[Vec3] = None
            w_len = 0.0
            l_wl_te = 0.0
            if has_wl:
                for widx in wl_indices:
                    wf = work_faces[widx]
                    if any(_dist3(pt, pt_p3) < 1.0e-4 for pt in wf.poly3d):
                        wl_target_idx = widx
                        break
                if wl_target_idx is not None:
                    wf = work_faces[wl_target_idx]
                    wl_te_pts = [p for p in wf.poly3d if abs(p[0] - x_te) < 1.0e-3]
                    if len(wl_te_pts) >= 2:
                        p_wl_bot = min(wl_te_pts, key=lambda p: _dist3(p, pt_p3))
                        p_wl_top = max(wl_te_pts, key=lambda p: _dist3(p, pt_p3))
                        e_wl_vec = (
                            p_wl_top[0] - p_wl_bot[0],
                            p_wl_top[1] - p_wl_bot[1],
                            p_wl_top[2] - p_wl_bot[2],
                        )
                        l_wl_te = math.sqrt(_dot3_local(e_wl_vec, e_wl_vec))
                        e_wl = _norm3(e_wl_vec)
                        denom = 2.0 * _dot3_local(dp, e_wl)
                        dp2 = _dot3_local(dp, dp)
                        if denom <= 1.0e-9 or l_wl_te <= 1.0e-6:
                            out_of_bounds = True
                        else:
                            w_len = dp2 / denom
                            if w_len <= 0.0 or w_len > l_wl_te - 1.0e-6:
                                out_of_bounds = True
                            else:
                                pt_p4 = (
                                    pt_p3[0] + w_len * e_wl[0],
                                    pt_p3[1] + w_len * e_wl[1],
                                    pt_p3[2] + w_len * e_wl[2],
                                )

            # Update elevon faces: split by plane (v4, n_split); pos side rotates rigidly
            new_replacements: Dict[int, List[FoldedFace]] = {}
            for eidx in el_indices:
                ef = work_faces[eidx]
                pos_poly, neg_poly = _split_poly3d_by_plane(ef.poly3d, v4, n_split)
                pieces: List[FoldedFace] = []
                if neg_poly:
                    pieces.append(_make_face(ef, int(ef.fid), neg_poly))
                if pos_poly:
                    rot_poly = [_rodrigues_rotate(pt, v4, u_axis, theta) for pt in pos_poly]
                    fid_pos = int(ef.fid) if not pieces else _alloc_fid(int(ef.fid))
                    pieces.append(_make_face(ef, fid_pos, rot_poly))
                if pieces:
                    new_replacements[eidx] = pieces

            # Update winglet face with isometric gusset triangle (V4, P3', P4)
            if wl_target_idx is not None and pt_p4 is not None and not out_of_bounds:
                wf = work_faces[wl_target_idx]
                wf_normal = wf.normal
                # Plane through (v4, pt_p4) perpendicular to wf_normal, pointing toward pt_p3
                n_wl_split = _norm3(
                    _cross3(wf_normal, (pt_p4[0] - v4[0], pt_p4[1] - v4[1], pt_p4[2] - v4[2]))
                )
                if _dot3_local(
                    n_wl_split, (pt_p3[0] - v4[0], pt_p3[1] - v4[1], pt_p3[2] - v4[2])
                ) < 0.0:
                    n_wl_split = (-n_wl_split[0], -n_wl_split[1], -n_wl_split[2])
                _, rem_poly = _split_poly3d_by_plane(wf.poly3d, v4, n_wl_split)
                gusset_poly: List[Vec3] = [v4, pt_p3_rot, pt_p4]
                wl_pieces: List[FoldedFace] = []
                if rem_poly:
                    wl_pieces.append(_make_face(wf, int(wf.fid), rem_poly))
                fid_g = _alloc_fid(int(wf.fid)) if wl_pieces else int(wf.fid)
                g_area, g_norm, g_cen = _poly3d_area_normal_centroid(gusset_poly)
                if _dot3_local(g_norm, wf.normal) < 0.0:
                    gusset_poly = [v4, pt_p4, pt_p3_rot]
                    g_norm = (-g_norm[0], -g_norm[1], -g_norm[2])
                wl_pieces.append(
                    _dc_replace(
                        wf,
                        fid=fid_g,
                        poly3d=gusset_poly,
                        normal=g_norm,
                        area_m2=g_area,
                        centroid3d=g_cen,
                    )
                )
                new_replacements[wl_target_idx] = wl_pieces
                gusset_records.append(
                    {
                        "side": side,
                        "el_deg": el_deg,
                        "mode": "winglet_te",
                        "t_frac": w_len / max(l_wl_te, 1.0e-9),
                        "w_m": w_len,
                        "te_len_m": l_wl_te,
                    }
                )
            elif not has_wl:
                gusset_records.append(
                    {
                        "side": side,
                        "el_deg": el_deg,
                        "mode": "no_winglet",
                        "t_frac": 0.0,
                        "w_m": 0.0,
                        "te_len_m": 0.0,
                    }
                )

            if new_replacements:
                rebuilt: List[FoldedFace] = []
                for idx, f in enumerate(work_faces):
                    if idx in new_replacements:
                        rebuilt.extend(new_replacements[idx])
                    else:
                        rebuilt.append(f)
                work_faces = rebuilt

        else:
            # has_winglet=True and el_deg < 0 (TE down):
            # 4-valent vertex V4 = pt_q_root; diagonal hinge V4 -> pt_p3; gusset on body TE
            v4 = pt_q_root
            p_pivot = pt_p3
            u_axis = _norm3((p_pivot[0] - v4[0], p_pivot[1] - v4[1], p_pivot[2] - v4[2]))
            v_test = (pt_a[0] - v4[0], pt_a[1] - v4[1], pt_a[2] - v4[2])
            # Orient u_axis so positive theta moves pt_a toward +n_up (negative theta moves pt_a toward -n_up)
            if _dot3_local(_cross3(u_axis, v_test), n_up) < 0.0:
                u_axis = (-u_axis[0], -u_axis[1], -u_axis[2])

            n_split = _norm3(_cross3(n_up, (p_pivot[0] - v4[0], p_pivot[1] - v4[1], p_pivot[2] - v4[2])))
            if _dot3_local(n_split, v_test) < 0.0:
                n_split = (-n_split[0], -n_split[1], -n_split[2])

            pt_a_rot = _rodrigues_rotate(pt_a, v4, u_axis, theta)
            dp = (pt_a_rot[0] - pt_a[0], pt_a_rot[1] - pt_a[1], pt_a_rot[2] - pt_a[2])

            bd_target_idx: Optional[int] = None
            pt_p4_bd: Optional[Vec3] = None
            wb_len = 0.0
            l_bd_te = 0.0
            for bidx in bd_indices:
                bf = work_faces[bidx]
                if any(_dist3(pt, pt_a) < 1.0e-4 for pt in bf.poly3d):
                    bd_target_idx = bidx
                    break
            if bd_target_idx is not None:
                bf = work_faces[bd_target_idx]
                bd_te_pts = [p for p in bf.poly3d if abs(p[0] - x_te) < 1.0e-3]
                if len(bd_te_pts) >= 2:
                    p_bd_top = min(bd_te_pts, key=lambda p: _dist3(p, pt_a))
                    p_bd_bot = max(bd_te_pts, key=lambda p: _dist3(p, pt_a))
                    e_bd_vec = (
                        p_bd_bot[0] - p_bd_top[0],
                        p_bd_bot[1] - p_bd_top[1],
                        p_bd_bot[2] - p_bd_top[2],
                    )
                    l_bd_te = math.sqrt(_dot3_local(e_bd_vec, e_bd_vec))
                    e_bd = _norm3(e_bd_vec)
                    denom = 2.0 * _dot3_local(dp, e_bd)
                    dp2 = _dot3_local(dp, dp)
                    if denom <= 1.0e-9 or l_bd_te <= 1.0e-6:
                        out_of_bounds = True
                    else:
                        wb_len = dp2 / denom
                        if wb_len <= 0.0 or wb_len > l_bd_te - 1.0e-6:
                            out_of_bounds = True
                        else:
                            pt_p4_bd = (
                                pt_a[0] + wb_len * e_bd[0],
                                pt_a[1] + wb_len * e_bd[1],
                                pt_a[2] + wb_len * e_bd[2],
                            )

            new_replacements = {}
            for eidx in el_indices:
                ef = work_faces[eidx]
                pos_poly, neg_poly = _split_poly3d_by_plane(ef.poly3d, v4, n_split)
                pieces = []
                if neg_poly:
                    pieces.append(_make_face(ef, int(ef.fid), neg_poly))
                if pos_poly:
                    rot_poly = [_rodrigues_rotate(pt, v4, u_axis, theta) for pt in pos_poly]
                    fid_pos = int(ef.fid) if not pieces else _alloc_fid(int(ef.fid))
                    pieces.append(_make_face(ef, fid_pos, rot_poly))
                if pieces:
                    new_replacements[eidx] = pieces

            if bd_target_idx is not None and pt_p4_bd is not None and not out_of_bounds:
                bf = work_faces[bd_target_idx]
                bf_normal = bf.normal
                n_bd_split = _norm3(
                    _cross3(bf_normal, (pt_p4_bd[0] - v4[0], pt_p4_bd[1] - v4[1], pt_p4_bd[2] - v4[2]))
                )
                if _dot3_local(
                    n_bd_split, (pt_a[0] - v4[0], pt_a[1] - v4[1], pt_a[2] - v4[2])
                ) < 0.0:
                    n_bd_split = (-n_bd_split[0], -n_bd_split[1], -n_bd_split[2])
                _, rem_poly = _split_poly3d_by_plane(bf.poly3d, v4, n_bd_split)
                gusset_poly_bd: List[Vec3] = [v4, pt_a_rot, pt_p4_bd]
                bd_pieces: List[FoldedFace] = []
                if rem_poly:
                    bd_pieces.append(_make_face(bf, int(bf.fid), rem_poly))
                fid_g = _alloc_fid(int(bf.fid)) if bd_pieces else int(bf.fid)
                g_area, g_norm, g_cen = _poly3d_area_normal_centroid(gusset_poly_bd)
                if _dot3_local(g_norm, bf.normal) < 0.0:
                    gusset_poly_bd = [v4, pt_p4_bd, pt_a_rot]
                    g_norm = (-g_norm[0], -g_norm[1], -g_norm[2])
                bd_pieces.append(
                    _dc_replace(
                        bf,
                        fid=fid_g,
                        poly3d=gusset_poly_bd,
                        normal=g_norm,
                        area_m2=g_area,
                        centroid3d=g_cen,
                    )
                )
                new_replacements[bd_target_idx] = bd_pieces
                gusset_records.append(
                    {
                        "side": side,
                        "el_deg": el_deg,
                        "mode": "body_te",
                        "t_frac": wb_len / max(l_bd_te, 1.0e-9),
                        "w_m": wb_len,
                        "te_len_m": l_bd_te,
                    }
                )

            if new_replacements:
                rebuilt = []
                for idx, f in enumerate(work_faces):
                    if idx in new_replacements:
                        rebuilt.extend(new_replacements[idx])
                    else:
                        rebuilt.append(f)
                work_faces = rebuilt

    if gusset_info_out is not None:
        gusset_info_out["out_of_bounds"] = out_of_bounds
        gusset_info_out["records"] = gusset_records
    return work_faces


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
    # Normalize ventral-keel vertical datum on folded.faces only (pattern.faces keeps raw fold
    # transforms for uncut-continuity inverse mapping) so wing root sits at y=0 and keel at y <= 0
    body_ys = [pt[1] for f in faces if f.group in ("body_l", "body_r") for pt in f.poly3d]
    wing_ys = [pt[1] for f in faces if f.group in ("wing_l", "wing_r") for pt in f.poly3d]
    if body_ys and wing_ys:
        y_body_min = min(body_ys)
        y_wing_root = max(body_ys)
        if y_body_min >= -1.0e-5 and y_wing_root > 1.0e-4:
            from dataclasses import replace as _dc_replace

            y_datum = y_wing_root
            faces = [
                _dc_replace(
                    f,
                    poly3d=[(p[0], p[1] - y_datum, p[2]) for p in f.poly3d],
                    centroid3d=(f.centroid3d[0], f.centroid3d[1] - y_datum, f.centroid3d[2]),
                )
                for f in faces
            ]
            for pf in pattern.faces:
                pf.poly3d = [(p[0], p[1] - y_datum, p[2]) for p in pf.poly3d]
                pf.trans = (pf.trans[0], pf.trans[1] - y_datum, pf.trans[2])
                pf.links = [
                    _dc_replace(
                        lk,
                        a=(lk.a[0], lk.a[1] - y_datum, lk.a[2]),
                        b=(lk.b[0], lk.b[1] - y_datum, lk.b[2]),
                    )
                    for lk in pf.links
                ]
    layers = assign_layers(faces, _group_order(genome))

    el_l_res = 0.0
    el_r_res = 0.0
    for _st in genome.steps:
        if _st.label == "elevon_l" and abs(_st.fold_angle_deg) <= 1.0e-6:
            el_l_res = _sanitize_finite_deg(_st.residual_deg)
        elif _st.label == "elevon_r" and abs(_st.fold_angle_deg) <= 1.0e-6:
            el_r_res = _sanitize_finite_deg(_st.residual_deg)
    if abs(el_l_res) > 1.0e-6 or abs(el_r_res) > 1.0e-6:
        curl_parent_map: Dict[int, int] = {}
        gusset_info: Dict[str, Any] = {}
        faces = _apply_rigid_4valent_gusset(
            faces,
            el_l_res,
            el_r_res,
            layers=layers,
            fid_parent_map=curl_parent_map,
            gusset_info_out=gusset_info,
        )
        if curl_parent_map:
            setattr(pattern, "_curl_fid_parent", curl_parent_map)
        if gusset_info.get("out_of_bounds", False):
            setattr(pattern, "_gusset_out_of_bounds", True)
        if gusset_info.get("records"):
            setattr(pattern, "_gusset_records", gusset_info["records"])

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
    from .domain import _fold_faces as engine_fold_faces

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
    from milcy.origami.geometry_utils import planform_area_silhouette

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
    polys: List[List[Vec3]] = [outline(face) for face in faces]
    # 3D AABB broad-phase with eps_box >= pierce_tol (1.6e-3) guarantees zero false negatives
    # while tightly rejecting thin-sheet pairs separated out-of-plane.
    eps_box = max(float(tolerance), 1.0e-4)
    aabbs: List[Optional[Tuple[float, float, float, float, float, float]]] = [None] * count
    for index, points in enumerate(polys):
        if len(points) < 3:
            continue
        x0 = x1 = points[0][0]
        y0 = y1 = points[0][1]
        z0 = z1 = points[0][2]
        for k in range(1, len(points)):
            px, py, pz = points[k]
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
        aabbs[index] = (x0 - eps_box, x1 + eps_box, y0 - eps_box, y1 + eps_box, z0 - eps_box, z1 + eps_box)

    hits: List[Dict[str, Any]] = []
    for i in range(count):
        bi = aabbs[i]
        if bi is None:
            continue
        face_i = faces[i]
        poly_i = polys[i]
        fid_i = int(face_i.fid)
        ix0, ix1, iy0, iy1, iz0, iz1 = bi
        for j in range(i + 1, count):
            bj = aabbs[j]
            if bj is None:
                continue
            if ix1 < bj[0] or bj[1] < ix0 or iy1 < bj[2] or bj[3] < iy0 or iz1 < bj[4] or bj[5] < iz0:
                continue
            face_j = faces[j]
            fid_j = int(face_j.fid)
            fid_pair = (fid_i, fid_j) if fid_i < fid_j else (fid_j, fid_i)
            if fid_pair in adjacent:
                continue
            if _panels_intersect(face_i, face_j, poly_i, polys[j], tolerance):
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
    if ndot < 0.995 and n_a >= 3 and n_b >= 3:
        from milcy.origami.geometry_utils import panels_intersect_3d

        if panels_intersect_3d(poly_a, face_a.normal, poly_b, face_b.normal, eps=max(tolerance, 1.0e-6)):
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
    curl_parent = getattr(pattern, "_curl_fid_parent", None)
    if isinstance(curl_parent, dict) and curl_parent:
        by_parent: Dict[int, List[int]] = {}
        for child_fid, parent_fid in curl_parent.items():
            by_parent.setdefault(int(parent_fid), [int(parent_fid)]).append(int(child_fid))
        extra: set = set()
        for parent_fid, group_fids in by_parent.items():
            for a_i in range(len(group_fids)):
                for b_i in range(a_i + 1, len(group_fids)):
                    fa_k, fb_k = group_fids[a_i], group_fids[b_i]
                    extra.add((fa_k, fb_k) if fa_k < fb_k else (fb_k, fa_k))
        for pa, pb in pairs:
            ga = by_parent.get(pa, [pa])
            gb = by_parent.get(pb, [pb])
            if len(ga) == 1 and len(gb) == 1:
                continue
            for ca in ga:
                for cb in gb:
                    if ca != cb:
                        extra.add((ca, cb) if ca < cb else (cb, ca))
        pairs.update(extra)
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
        keel_wall_covering = [f for f in covering if abs(f.normal[1]) <= 0.7]
        layers = len(keel_wall_covering) if keel_wall_covering else len(covering)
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


# --------------------------------------------------------------------------
# Handover to the 6-DoF model
# --------------------------------------------------------------------------
# Public aliases for cross-module Tier-0 & STL usage
separated_polygons = _separated_polygons
point_in_polygon3d = _point_in_polygon3d
segments_cross = _segments_cross

# Backward-compatible re-exports from extracted recipe & visualization module
from milcy.origami._genome_recipe import (  # noqa: E402
    _cut_faces as _cut_faces,
    _instruction as _instruction,
    crease_pattern_svg as crease_pattern_svg,
    genome_payload as genome_payload,
    genome_to_aircraft_config as genome_to_aircraft_config,
    recipe_markdown as recipe_markdown,
    recipe_steps as recipe_steps,
    step_meshes as step_meshes,
)
