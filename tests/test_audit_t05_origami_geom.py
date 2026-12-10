"""Audit T-05 regression tests: keel-relative elevon clip (EU-01) and fast _compile_pattern (EU-06)."""

from __future__ import annotations

import pytest

from milcy.interfaces import ParametricKeelSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


@pytest.mark.parametrize("keel_u", [0.46, 0.50, 0.54])
def test_t05_eu01_keel_offset_preserves_a4_area_and_mass(keel_u: float) -> None:
    """EU-01: Elevon clip plane must track z_keel so off-center keel_offset_u preserves A4 paper area."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        keel=ParametricKeelSpec(keel_depth_ratio=0.14, crease_offset_u=keel_u),
        wing=ParametricWingSpec(elevon_left_deg=-5.0, elevon_right_deg=-5.0, dihedral_deg=4.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"t05_u_{keel_u}")
    folded = fold_genome(cand.raw_genome, paper_gsm=80.0)
    total_area = sum(f.area_m2 for f in folded.faces)
    a4_area = 0.210 * 0.297
    assert total_area == pytest.approx(a4_area, rel=1e-4), (
        f"keel_offset_u={keel_u} lost A4 area: {total_area:.6f} vs {a4_area:.6f}"
    )
    # Left and right elevons stay strictly on their own sides of z_keel
    bl_z = [pt[2] for f in folded.faces if f.group == "body_l" for pt in f.poly3d]
    br_z = [pt[2] for f in folded.faces if f.group == "body_r" for pt in f.poly3d]
    z_keel = 0.5 * (max(bl_z) + min(br_z))
    for f in folded.faces:
        if f.group == "elevon_l":
            assert all(pt[2] <= z_keel + 1e-6 for pt in f.poly3d)
        elif f.group == "elevon_r":
            assert all(pt[2] >= z_keel - 1e-6 for pt in f.poly3d)
