"""Stage A audit verification regression tests (T001-T006)."""

from __future__ import annotations

import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M


@pytest.mark.parametrize("ku", [0.48, 0.49, 0.50, 0.51, 0.52])
@pytest.mark.parametrize("el_pair", [(-10.0, -10.0), (5.0, -5.0), (10.0, 10.0)])
def test_t001_asymmetric_keel_preserves_a4_area_and_mass(ku: float, el_pair: tuple[float, float]) -> None:
    """T001: Elevon clipping uses actual keel center plane z_keel, preserving A4 area and 4.9896g mass."""
    a4_area = SHEET_WIDTH_M * SHEET_LENGTH_M
    a4_mass_kg = a4_area * 0.080
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=ku),
        wing=ParametricWingSpec(
            wingspan_ratio=0.65,
            dihedral_deg=4.0,
            elevon_left_deg=el_pair[0],
            elevon_right_deg=el_pair[1],
            has_winglet=True,
            winglet_angle_deg=60.0,
        ),
        paper_gsm=80.0,
    )
    cand = OrigamiAdapter().compile_candidate(cfg, include_macro=False)
    folded = cand._folded_cache[1]
    assert cand.geometry is not None
    assert abs(folded.total_area_m2 - a4_area) < 1.0e-12
    assert abs(cand.geometry.mass_kg - a4_mass_kg) < 1.0e-12
    ok_u, gap_m, _ = check_uncut_continuity(folded.pattern, allow_elevon_slit=False)
    assert ok_u and gap_m < 1.0e-6
    assert cand.metadata.get("tier0_valid") is True
