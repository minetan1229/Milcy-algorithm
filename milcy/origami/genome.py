"""Procedural origami genome: data model, folding, checks, export, and legacy EA (public facade).

Internal submodules (strictly acyclic DAG):
  - _genome_models: FoldStep, OrigamiGenome, GenomeGeometry, GripThresholds, GripReport.
  - _genome_folding: genome_from_*, genome_to_creases, fold_genome, silhouette area.
  - _genome_checks: detect_penetrations, adjacent_panel_pairs, evaluate_grip.
  - _genome_export: recipe_steps, recipe_markdown, crease_pattern_svg, step_meshes, genome_payload.
  - _genome_legacy_ea: Legacy random/mutate/crossover genome operators & aircraft_config handover.
"""

from __future__ import annotations

from milcy.origami.domain import (
    SHEET_LENGTH_M as SHEET_LENGTH_M,
    SHEET_WIDTH_M as SHEET_WIDTH_M,
    Crease as Crease,
    CreasePattern as CreasePattern,
    FoldedFace as FoldedFace,
    Vec2 as Vec2,
    Vec3 as Vec3,
)

from milcy.origami._genome_models import (
    SHEET_OUTLINE as SHEET_OUTLINE,
    SYMMETRY_SYMMETRIC as SYMMETRY_SYMMETRIC,
    SYMMETRY_LEFT as SYMMETRY_LEFT,
    SYMMETRY_RIGHT as SYMMETRY_RIGHT,
    SYMMETRY_MODES as SYMMETRY_MODES,
    LAYER_ORDER_AUTO as LAYER_ORDER_AUTO,
    LAYER_ORDER_ABOVE as LAYER_ORDER_ABOVE,
    LAYER_ORDER_BELOW as LAYER_ORDER_BELOW,
    LAYER_ORDER_MODES as LAYER_ORDER_MODES,
    _FOLD_TYPE_ALIASES as _FOLD_TYPE_ALIASES,
    MIN_FOLD_ANGLE_DEG as MIN_FOLD_ANGLE_DEG,
    MAX_FOLD_ANGLE_DEG as MAX_FOLD_ANGLE_DEG,
    FoldStep as FoldStep,
    OrigamiGenome as OrigamiGenome,
    GenomeGeometry as GenomeGeometry,
    GripThresholds as GripThresholds,
    GripReport as GripReport,
    _clamp as _clamp,
)

from milcy.origami._genome_folding import (
    genome_from_creases as genome_from_creases,
    genome_from_archetype as genome_from_archetype,
    _fold_sense as _fold_sense,
    genome_from_dict as genome_from_dict,
    genome_to_creases as genome_to_creases,
    symmetry_side as symmetry_side,
    _group_order as _group_order,
    fold_genome as fold_genome,
    _fold_faces as _fold_faces,
    _solid_bounds as _solid_bounds,
    _planform_area as _planform_area,
)

from milcy.origami._genome_checks import (
    _segment_distance as _segment_distance,
    _point_in_polygon3d as _point_in_polygon3d,
    _point_segment_distance_2d as _point_segment_distance_2d,
    _dominant_axis as _dominant_axis,
    _segments_cross as _segments_cross,
    _separated_polygons as _separated_polygons,
    detect_penetrations as detect_penetrations,
    _segment_pierces_polygon as _segment_pierces_polygon,
    _panels_intersect as _panels_intersect,
    _centroid as _centroid,
    adjacent_panel_pairs as adjacent_panel_pairs,
    evaluate_grip as evaluate_grip,
)

from milcy.origami._genome_export import (
    recipe_steps as recipe_steps,
    _cut_faces as _cut_faces,
    _instruction as _instruction,
    recipe_markdown as recipe_markdown,
    crease_pattern_svg as crease_pattern_svg,
    step_meshes as step_meshes,
    genome_payload as genome_payload,
)

from milcy.origami._genome_legacy_ea import (
    _random_crease_line as _random_crease_line,
    _family_crease_line as _family_crease_line,
    CREASE_FAMILIES as CREASE_FAMILIES,
    random_genome as random_genome,
    mutate_genome as mutate_genome,
    crossover_genomes as crossover_genomes,
    repair_by_mutation as repair_by_mutation,
    genome_to_aircraft_config as genome_to_aircraft_config,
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
