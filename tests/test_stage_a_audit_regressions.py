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


def test_t002_csg_union_stl_has_zero_degenerate_normals_and_watertight_edges(tmp_path) -> None:
    """T002: csg_union=True applies manifold-preserving simplify(1e-5) with zero zero-normals and watertight edges."""
    import numpy as np
    from milcy.cfd.stl_export import export_candidate_to_stl

    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(wingspan_ratio=0.65, dihedral_deg=4.0, elevon_left_deg=3.0, elevon_right_deg=3.0, has_winglet=True),
        paper_gsm=80.0,
    )
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="t002_csg", include_macro=False)
    stl_p, _ = export_candidate_to_stl(cand, tmp_path, thickness_m=0.0008, csg_union=True, strict_csg=True)
    lines = stl_p.read_text(encoding="utf-8").splitlines()
    edge_counts: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    zero_n = 0
    tri_count = 0

    def _vk(v: np.ndarray) -> tuple[int, int, int]:
        return (round(float(v[0]) * 1e7), round(float(v[1]) * 1e7), round(float(v[2]) * 1e7))

    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("facet normal"):
            tri_count += 1
            n = np.array([float(x) for x in lines[i].split()[2:5]])
            v0 = np.array([float(x) for x in lines[i + 2].split()[1:4]])
            v1 = np.array([float(x) for x in lines[i + 3].split()[1:4]])
            v2 = np.array([float(x) for x in lines[i + 4].split()[1:4]])
            if float(np.linalg.norm(n)) < 0.5:
                zero_n += 1
            ks = (_vk(v0), _vk(v1), _vk(v2))
            for a, b in ((ks[0], ks[1]), (ks[1], ks[2]), (ks[2], ks[0])):
                ek = (a, b) if a < b else (b, a)
                edge_counts[ek] = edge_counts.get(ek, 0) + 1
            i += 7
        else:
            i += 1

    assert tri_count > 0
    assert zero_n == 0
    assert sum(1 for c in edge_counts.values() if c == 1) == 0
    assert sum(1 for c in edge_counts.values() if c > 2) == 0
