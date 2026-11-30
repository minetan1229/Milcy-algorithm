"""Regression tests for geometry audit P0/P1 fixes:
1. Strict 3D self-intersection catches coplanar X-crossings and sub-2mm piercing.
2. STL export layer separation scales with shell thickness to prevent layer self-overlap.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, detect_strict_self_intersections


def test_strict_penetration_catches_coplanar_x_crossing_and_sub_2mm_pierce() -> None:
    # Coplanar overlapping squares rotated 45 deg (star-of-david / X-crossing)
    f1 = SimpleNamespace(
        fid=1,
        group="wing_l",
        normal=(0.0, 1.0, 0.0),
        poly3d=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, 0.1), (0.0, 0.0, 0.1)],
    )
    f2 = SimpleNamespace(
        fid=2,
        group="wing_r",
        normal=(0.0, 1.0, 0.0),
        poly3d=[(0.05, 0.0, -0.02), (0.12, 0.0, 0.05), (0.05, 0.0, 0.12), (-0.02, 0.0, 0.05)],
    )
    hits_coplanar = detect_strict_self_intersections([f1, f2])
    assert len(hits_coplanar) == 1

    # Sub-2mm (0.8 mm) 3D edge-piercing penetration
    f3 = SimpleNamespace(
        fid=3,
        group="winglet_l",
        normal=(0.0, 0.0, 1.0),
        poly3d=[(0.02, -0.0008, 0.05), (0.08, 0.0008, 0.05), (0.08, 0.0008, 0.08), (0.02, -0.0008, 0.08)],
    )
    hits_pierce = detect_strict_self_intersections([f1, f3])
    assert len(hits_pierce) == 1


def test_stl_export_succeeds_with_thickness_scaled_separation(tmp_path: Path) -> None:
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="stl-sep-check")
    stl_path, meta_path = export_candidate_to_stl(cand, tmp_path, thickness_m=0.0008)
    assert stl_path.exists() and stl_path.stat().st_size > 1000
    assert meta_path.exists()
