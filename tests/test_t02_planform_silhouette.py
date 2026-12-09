"""Regression tests for T-02 (PRA-02): Shapely planform silhouette topology stability."""

from __future__ import annotations

import math
from types import SimpleNamespace

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.geometry_utils import _planform_area_grid, planform_area_silhouette


def _compile_winglet_faces(winglet_angle_deg: float):
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=4,
            taper_ratio=0.65,
            nose_length_ratio=0.28,
            nose_ballast_g=0.0,
        ),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(
            wingspan_ratio=0.75,
            dihedral_deg=3.5,
            elevon_left_deg=2.0,
            elevon_right_deg=2.0,
            has_winglet=True,
            winglet_angle_deg=winglet_angle_deg,
        ),
    )
    cand = OrigamiAdapter().compile_candidate(
        cfg, candidate_id=f"t02-wa-{winglet_angle_deg}", include_macro=False
    )
    return cand._folded_cache[1]


def test_planform_silhouette_no_drop_at_winglet_24deg() -> None:
    """Silhouette area must not silently drop at wa=24 deg and must decrease monotonically 24 -> 25 deg."""
    f24 = _compile_winglet_faces(24.0)
    f25 = _compile_winglet_faces(25.0)

    grid24 = _planform_area_grid(f24.faces, grid_size=500)
    grid25 = _planform_area_grid(f25.faces, grid_size=500)

    rel_err_24 = abs(f24.wing_area_m2 - grid24) / max(grid24, 1.0e-9)
    rel_err_25 = abs(f25.wing_area_m2 - grid25) / max(grid25, 1.0e-9)

    assert rel_err_24 < 0.005, f"wa=24.0 silhouette dropped: {f24.wing_area_m2*1e4:.2f} vs grid {grid24*1e4:.2f} cm2"
    assert rel_err_25 < 0.005, f"wa=25.0 silhouette dropped: {f25.wing_area_m2*1e4:.2f} vs grid {grid25*1e4:.2f} cm2"
    assert f24.wing_area_m2 > f25.wing_area_m2, (
        f"Expected monotonic projected area decrease from 24->25 deg, got "
        f"{f24.wing_area_m2*1e4:.4f} <= {f25.wing_area_m2*1e4:.4f} cm2"
    )


def test_planform_silhouette_so2_rotation_and_scale_invariance() -> None:
    """Silhouette area must be invariant under XZ SO(2) rotations and scale as s^2."""
    f24 = _compile_winglet_faces(24.0)
    base_area = planform_area_silhouette(f24.faces)

    # SO(2) rotation in XZ plane
    rot_areas = []
    for deg in (0.0, 17.0, 37.0, 90.0):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        rot_faces = [
            SimpleNamespace(
                poly3d=[(c * p[0] - s * p[2], p[1], s * p[0] + c * p[2]) for p in face.poly3d]
            )
            for face in f24.faces
        ]
        rot_areas.append(planform_area_silhouette(rot_faces))
    max_rot_rel = max(abs(a - base_area) / base_area for a in rot_areas)
    assert max_rot_rel < 1.0e-4, f"SO(2) rotation variance too large: {max_rot_rel:.3e} ({rot_areas})"

    # Scale invariance: scaling coordinates by s must scale area by s^2
    for scale in (0.5, 2.0):
        scaled_faces = [
            SimpleNamespace(
                poly3d=[(scale * p[0], scale * p[1], scale * p[2]) for p in face.poly3d]
            )
            for face in f24.faces
        ]
        scaled_area = planform_area_silhouette(scaled_faces)
        expected = base_area * (scale ** 2)
        rel_err = abs(scaled_area - expected) / expected
        assert rel_err < 1.0e-4, f"Scale={scale} area mismatch: {scaled_area} vs {expected} (err={rel_err:.3e})"
