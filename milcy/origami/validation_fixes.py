"""Backward-compatible facade re-exporting geometry and aeroelasticity helpers.

Split by domain responsibility:
  - Geometry utilities: milcy/origami/geometry_utils.py
  - Aeroelasticity & orthotropic stiffness: milcy/aero/aeroelastic.py
"""

from milcy.aero.aeroelastic import (
    elastica_cantilever_tip,
    orthotropic_spanwise_modulus,
)
from milcy.origami.geometry_utils import (
    HAS_SHAPELY,
    Vec2,
    Vec3,
    area_weighted_centroid_3d,
    cluster_signed_depth,
    origami_to_frd_inertia,
    panels_intersect_3d,
    planform_area_silhouette,
    validate_flat_foldable_vertex,
)

__all__ = [
    "HAS_SHAPELY",
    "Vec2",
    "Vec3",
    "area_weighted_centroid_3d",
    "cluster_signed_depth",
    "elastica_cantilever_tip",
    "origami_to_frd_inertia",
    "orthotropic_spanwise_modulus",
    "panels_intersect_3d",
    "planform_area_silhouette",
    "validate_flat_foldable_vertex",
]
