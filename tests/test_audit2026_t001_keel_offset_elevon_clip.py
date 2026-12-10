"""Regression tests for T001: asymmetric keel_offset_u elevon Z-plane clipping."""
from __future__ import annotations

import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    check_uncut_continuity,
    detect_hinge_layer_penetrations,
)
from milcy.origami.genome import assign_layers

EXACT_A4_AREA_M2 = 0.210 * 0.297
EXACT_A4_MASS_G = EXACT_A4_AREA_M2 * 80.0  # 4.9896 g


@pytest.mark.parametrize("ku", [0.48, 0.50, 0.52])
def test_t001_exact_a4_area_and_mass_for_asymmetric_keel_offset(ku: float) -> None:
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=ku),
        wing=ParametricWingSpec(
            wingspan_ratio=0.60,
            dihedral_deg=4.0,
            elevon_left_deg=-5.0,
            elevon_right_deg=-5.0,
            has_winglet=True,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"t001-ku-{ku}")
    folded = cand._folded_cache[1]
    total_area = sum(f.area_m2 for f in folded.faces)
    assert abs(total_area - EXACT_A4_AREA_M2) < 1.0e-12
    assert abs(cand.geometry.mass_kg * 1000.0 - EXACT_A4_MASS_G) < 1.0e-9
    ok_uncut, _, _ = check_uncut_continuity(folded.pattern)
    assert ok_uncut is True
    assert detect_hinge_layer_penetrations(folded.pattern, folded.faces, assign_layers(folded.faces)) == []


def test_t001_adversarial_128_extreme_asymmetric_keel_configs() -> None:
    adapter = OrigamiAdapter()
    max_area_err = 0.0
    for ku in (0.48, 0.52):
        for kd in (0.05, 0.15):
            for dih in (-5.0, 15.0):
                for el in (-15.0, -5.0, 5.0, 15.0):
                    for fc in (3, 6):
                        for wl in (True, False):
                            cfg = ParametricOrigamiConfig(
                                nose=ParametricNoseSpec(fold_count=fc),
                                keel=ParametricKeelSpec(keel_depth_ratio=kd, crease_offset_u=ku),
                                wing=ParametricWingSpec(
                                    wingspan_ratio=0.60,
                                    dihedral_deg=dih,
                                    elevon_left_deg=el,
                                    elevon_right_deg=el,
                                    has_winglet=wl,
                                ),
                            )
                            cand = adapter.compile_candidate(cfg)
                            folded = cand._folded_cache[1]
                            area_err = abs(sum(f.area_m2 for f in folded.faces) - EXACT_A4_AREA_M2)
                            max_area_err = max(max_area_err, area_err)
                            ok_uncut, _, _ = check_uncut_continuity(folded.pattern)
                            assert ok_uncut is True, f"uncut failed: ku={ku} kd={kd} dih={dih} el={el} fc={fc} wl={wl}"
                            h_hits = detect_hinge_layer_penetrations(
                                folded.pattern, folded.faces, assign_layers(folded.faces)
                            )
                            assert h_hits == [], f"hinge pen: ku={ku} kd={kd} dih={dih} el={el} fc={fc} wl={wl}"
    assert max_area_err < 1.0e-12


@pytest.mark.parametrize("ku", [0.48, 0.50, 0.52])
def test_t001_elevons_stay_on_own_side_of_actual_keel_plane(ku: float) -> None:
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=ku),
        wing=ParametricWingSpec(
            has_winglet=False,
            dihedral_deg=15.0,
            elevon_left_deg=15.0,
            elevon_right_deg=15.0,
        ),
    )
    cand = adapter.compile_candidate(cfg)
    folded = cand._folded_cache[1]
    body_zs = [pt[2] for f in folded.faces if f.group in ("body_l", "body_r") for pt in f.poly3d]
    z_keel = 0.5 * (min(body_zs) + max(body_zs))
    el_l = [f for f in folded.faces if f.group == "elevon_l"]
    el_r = [f for f in folded.faces if f.group == "elevon_r"]
    assert el_l and el_r
    assert max(pt[2] for f in el_l for pt in f.poly3d) <= z_keel - 1.0e-5 + 1.0e-9
    assert min(pt[2] for f in el_r for pt in f.poly3d) >= z_keel + 1.0e-5 - 1.0e-9
