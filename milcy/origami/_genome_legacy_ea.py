"""Legacy random-crease evolutionary operators and air_simulation handover.

Kept for backward compatibility and regression tests; active Milcy v3 MAP-Elites
search mutates ``ParametricOrigamiConfig`` via ``milcy/search/mutation.py``.
"""

from __future__ import annotations

import math
import random
from typing import Sequence, Any, List, Optional, Tuple

from milcy.origami._genome_checks import evaluate_grip
from milcy.origami._genome_folding import fold_genome
from milcy.origami._genome_models import (
    LAYER_ORDER_ABOVE,
    LAYER_ORDER_AUTO,
    LAYER_ORDER_BELOW,
    MAX_FOLD_ANGLE_DEG,
    MIN_FOLD_ANGLE_DEG,
    SHEET_OUTLINE,
    SYMMETRY_MODES,
    SYMMETRY_SYMMETRIC,
    FoldStep,
    GenomeGeometry,
    OrigamiGenome,
    _clamp,
)
from milcy.origami.domain import (
    Vec2,
)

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


# --------------------------------------------------------------------------
# Handover to the 6-DoF model
# --------------------------------------------------------------------------
def genome_to_aircraft_config(
    geometry: GenomeGeometry,
    paper_gsm: float = 100.0,
    base: Optional[Any] = None,
    wingspan_m: Optional[float] = None,
) -> Any:
    """Build the ``AircraftConfig`` that matches a folded genome.

    The geometry of the fold becomes the geometry of the flight model: the
    planform area and the span of the solid, the paper areal density for the
    mass and the inertia tensor of the folded sheet about its centre of
    gravity.

    ``wingspan_m`` applies the same two-stage fit used by the origami API
    (``api/routes/origami.py``): the fold is first generated on the
    sheet-width basis and the real span is measured, then every linear
    dimension is re-scaled so the folded wing span matches ``wingspan_m``.
    Areas scale with ``fit**2``, mass with ``fit**2`` (fixed areal density)
    and the inertia tensor with ``fit**4`` (mass ``fit**2`` times length
    squared ``fit**2``).  When omitted the measured span is used as-is.
    """
    import dataclasses
    from types import SimpleNamespace

    config: Any
    if base is None:
        config = SimpleNamespace()
    elif dataclasses.is_dataclass(base) and not isinstance(base, type):
        config = dataclasses.replace(base)
    else:
        config = base
    areal_density = max(float(paper_gsm), 1.0e-3) * 1.0e-3

    span = max(float(geometry.span_m), 1.0e-6)
    area = max(float(geometry.wing_area_m2), 1.0e-9)
    total_area = max(float(geometry.total_area_m2), 1.0e-9)

    fit = 1.0
    if wingspan_m is not None:
        wingspan_target = float(wingspan_m)
        if not math.isfinite(wingspan_target) or wingspan_target <= 0.0:
            raise ValueError(f"wingspan_m must be a finite positive number, got {wingspan_m!r}")
        fit = wingspan_target / span

    span_s = span * fit
    area_s = area * fit * fit
    total_area_s = total_area * fit * fit
    aspect = max((span_s * span_s) / area_s, 1.0e-3)
    taper = 0.5
    fit4 = fit * fit * fit * fit

    config.wingspan_m = span_s
    config.wing_area_m2 = area_s
    config.aspect_ratio = aspect
    config.taper_ratio = taper
    config.mass_kg = max(areal_density * total_area_s, 1.0e-9)
    config.sheet_area_m2 = total_area_s
    config.roll_inertia_kgm2 = max(float(geometry.roll_inertia_kgm2) * fit4, 1.0e-12)
    config.pitch_inertia_kgm2 = max(float(geometry.pitch_inertia_kgm2) * fit4, 1.0e-12)
    config.yaw_inertia_kgm2 = max(float(geometry.yaw_inertia_kgm2) * fit4, 1.0e-12)
    config.inertia_xy_kgm2 = float(geometry.inertia_tensor_kgm2[0][2]) * fit4
    config.inertia_xz_kgm2 = -float(geometry.inertia_tensor_kgm2[0][1]) * fit4
    config.inertia_yz_kgm2 = -float(geometry.inertia_tensor_kgm2[1][2]) * fit4
    return config
