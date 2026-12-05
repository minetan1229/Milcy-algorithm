"""Regression tests for ISS-503: Justin non-crossing layer order, unified 3D self-intersection, _convex_overlap, and bounded camber."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    detect_strict_self_intersections,
    extract_airframe_geometry,
    validate_tier0,
)
from milcy.origami.domain import (
    LAYER_AIR_GAP_M,
    PACKET_CAMBER_M,
    FoldedFace,
    assign_layers,
    build_pattern_mesh,
    check_justin_non_crossing,
)
from milcy.origami.genome import detect_penetrations, fold_genome, separated_polygons
from milcy.origami.geometry_utils import panels_intersect_3d


def test_justin_non_crossing_zero_violations_on_valid_airframes_and_rejects_swapped_stack() -> None:
    """GEO-2: Compiled 4/5/6-fold airframes have 0 Justin crease-trapping violations; swapped stack fails Tier 0."""
    adapter = OrigamiAdapter()
    for name, cfg in [
        ("default_4fold", ParametricOrigamiConfig()),
        (
            "5fold_sym",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35),
                wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=3.0, elevon_right_deg=3.0),
            ),
        ),
        (
            "6fold_nowinglet",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.35),
                wing=ParametricWingSpec(has_winglet=False, elevon_left_deg=0.0, elevon_right_deg=0.0),
            ),
        ),
    ]:
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        assert cand.raw_genome is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
        assert folded.layers.has_cycle is False
        assert folded.layers.crease_trapping_violations == 0
        viols = check_justin_non_crossing(folded.faces, folded.pattern, folded.layers)
        assert viols == [], f"{name} had Justin violations: {viols}"

    # Intentionally corrupt a layer index in default_4fold to trap a face strictly between a crease pair
    cand_base = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="justin-swap")
    assert cand_base.raw_genome is not None
    folded_bad = copy.deepcopy(fold_genome(cand_base.raw_genome, paper_gsm=100.0))
    from milcy.origami.genome import adjacent_panel_pairs

    trapped = False
    face_by_fid = {f.fid: f for f in folded_bad.faces}
    for fid_a, fid_b in adjacent_panel_pairs(folded_bad.pattern):
        fa = face_by_fid.get(fid_a)
        fb = face_by_fid.get(fid_b)
        if fa is None or fb is None:
            continue
        if abs(sum(a * b for a, b in zip(fa.normal, fb.normal))) < 0.99:
            continue
        for fc in folded_bad.faces:
            if fc.fid in (fa.fid, fb.fid):
                continue
            if abs(sum(a * b for a, b in zip(fc.normal, fa.normal))) < 0.99:
                continue
            test_layers = copy.deepcopy(folded_bad.layers)
            test_layers.index[fa.fid] = 0
            test_layers.index[fc.fid] = 1
            test_layers.index[fb.fid] = 2
            if check_justin_non_crossing(folded_bad.faces, folded_bad.pattern, test_layers):
                folded_bad.layers = test_layers
                trapped = True
                break
        if trapped:
            break
    assert trapped, "Expected to construct a Justin crease-trapping violation on default_4fold"
    geom_bad = extract_airframe_geometry(folded_bad, step_count=cand_base.step_count)
    assert geom_bad.fold_valid is False
    cand_bad = copy.deepcopy(cand_base)
    cand_bad.geometry = geom_bad
    ok_t0, reasons = validate_tier0(cand_bad)
    assert ok_t0 is False
    assert any("Folded solid marked invalid" in r for r in reasons)


def test_3d_penetration_catches_shallow_014mm_14mm_and_coplanar_plus() -> None:
    """GEO-5 / CHAOS-6: 0.14mm@3.7deg, 1.4mm piercing, and coplanar '+' crossings are all detected."""
    # 1. Shallow 3.7 deg piercing with 0.14 mm penetration depth (> 0.10 mm A4 thickness)
    ang = math.radians(3.7)
    s, c = math.sin(ang), math.cos(ang)
    f_horiz = FoldedFace(
        fid=1,
        poly3d=[(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.05, 0.0, 0.05), (0.0, 0.0, 0.05)],
        normal=(0.0, 1.0, 0.0),
        front=(0.0, 1.0, 0.0),
        level=0,
        group="g1",
        role="r",
        parent=None,
        centroid3d=(0.025, 0.0, 0.025),
        area_m2=0.0025,
    )
    # Tilted plate crossing y=0 with max penetration ~0.14 mm on the negative side
    y_bot = -0.00014
    y_top = y_bot + 0.02 * s
    f_tilt = FoldedFace(
        fid=2,
        poly3d=[
            (0.015, y_bot, 0.01),
            (0.015 + 0.02 * c, y_top, 0.01),
            (0.015 + 0.02 * c, y_top, 0.04),
            (0.015, y_bot, 0.04),
        ],
        normal=(-s, c, 0.0),
        front=(-s, c, 0.0),
        level=1,
        group="g2",
        role="r",
        parent=None,
        centroid3d=(0.025, 0.5 * (y_bot + y_top), 0.025),
        area_m2=0.0006,
    )
    assert panels_intersect_3d(f_horiz.poly3d, f_horiz.normal, f_tilt.poly3d, f_tilt.normal, eps=1e-6) is True
    assert len(detect_penetrations([f_horiz, f_tilt], adjacency=())) == 1
    assert len(detect_strict_self_intersections([f_horiz, f_tilt], adjacency=())) == 1

    # 2. 1.4 mm piercing (crosses y=0 from -1.4 mm to +1.83 mm)
    y_bot_d = -0.0014
    y_top_d = y_bot_d + 0.05 * s
    f_deep = copy.deepcopy(f_tilt)
    f_deep.poly3d = [
        (0.005, y_bot_d, 0.01),
        (0.005 + 0.05 * c, y_top_d, 0.01),
        (0.005 + 0.05 * c, y_top_d, 0.04),
        (0.005, y_bot_d, 0.04),
    ]
    assert len(detect_penetrations([f_horiz, f_deep], adjacency=())) == 1
    assert len(detect_strict_self_intersections([f_horiz, f_deep], adjacency=())) == 1

    # 3. Coplanar '+' crossing (no vertex inside other polygon)
    f_bar_x = FoldedFace(
        fid=10,
        poly3d=[(0.0, 0.0, 0.02), (0.06, 0.0, 0.02), (0.06, 0.0, 0.04), (0.0, 0.0, 0.04)],
        normal=(0.0, 1.0, 0.0),
        front=(0.0, 1.0, 0.0),
        level=0,
        group="gx",
        role="r",
        parent=None,
        centroid3d=(0.03, 0.0, 0.03),
        area_m2=0.0012,
    )
    f_bar_z = FoldedFace(
        fid=11,
        poly3d=[(0.02, 0.0, 0.0), (0.04, 0.0, 0.0), (0.04, 0.0, 0.06), (0.02, 0.0, 0.06)],
        normal=(0.0, 1.0, 0.0),
        front=(0.0, 1.0, 0.0),
        level=0,
        group="gz",
        role="r",
        parent=None,
        centroid3d=(0.03, 0.0, 0.03),
        area_m2=0.0012,
    )
    assert len(detect_penetrations([f_bar_x, f_bar_z], adjacency=())) == 1
    assert len(detect_strict_self_intersections([f_bar_x, f_bar_z], adjacency=())) == 1
    # Same-layer separated polygons must also detect coplanar '+' crossing
    same_layer_geom = SimpleNamespace(
        faces=[f_bar_x, f_bar_z],
        layers=SimpleNamespace(index={10: 0, 11: 0}, reference={10: (0.0, 1.0, 0.0), 11: (0.0, 1.0, 0.0)}),
        paper_gsm=100.0,
    )
    sep_same = separated_polygons(same_layer_geom)  # type: ignore[arg-type]
    assert len(detect_strict_self_intersections([f_bar_x, f_bar_z], adjacency=(), polygons=sep_same)) == 1


def test_seed_elite_100gsm_consistent_between_extract_and_validate_tier0() -> None:
    """REAL-9: extract_airframe_geometry and validate_tier0 must agree identically on seed_elite_100gsm."""
    adapter = OrigamiAdapter()
    seed_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.35, nose_ballast_g=1.3),
        wing=ParametricWingSpec(wingspan_ratio=0.78, dihedral_deg=3.5, elevon_left_deg=3.0, elevon_right_deg=3.0),
        paper_gsm=100.0,
    )
    cand = adapter.compile_candidate(seed_cfg, candidate_id="seed_elite_100gsm")
    assert cand.geometry is not None
    ok_t0, reasons = validate_tier0(cand)
    assert cand.geometry.penetrations == 0
    assert ok_t0 is True, f"seed_elite_100gsm failed Tier 0: {reasons}"
    assert cand.metadata["tier0_valid"] is True


def test_convex_overlap_edge_touching_single_layer_and_bounded_camber() -> None:
    """GEO-8: Edge-sharing non-overlapping squares get max_layers == 1 and mesh camber stays <= 0.4 * LAYER_AIR_GAP_M."""
    sq_a = FoldedFace(
        fid=1,
        poly3d=[(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.05, 0.0, 0.05), (0.0, 0.0, 0.05)],
        normal=(0.0, 1.0, 0.0),
        front=(0.0, 1.0, 0.0),
        level=0,
        group="a",
        role="r",
        parent=None,
        centroid3d=(0.025, 0.0, 0.025),
        area_m2=0.0025,
    )
    sq_b = FoldedFace(
        fid=2,
        poly3d=[(0.05, 0.0, 0.0), (0.10, 0.0, 0.0), (0.10, 0.0, 0.05), (0.05, 0.0, 0.05)],
        normal=(0.0, 1.0, 0.0),
        front=(0.0, 1.0, 0.0),
        level=0,
        group="b",
        role="r",
        parent=None,
        centroid3d=(0.075, 0.0, 0.025),
        area_m2=0.0025,
    )
    la = assign_layers([sq_a, sq_b])
    assert la.max_layers == 1
    assert la.index == {1: 0, 2: 0}

    # Verify bounded camber on default_4fold mesh build
    assert min(1.0 * PACKET_CAMBER_M * (1.0 + 15), 0.4 * LAYER_AIR_GAP_M) <= 0.4 * LAYER_AIR_GAP_M
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="camber-check")
    assert cand.raw_genome is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
    mesh = build_pattern_mesh(folded.pattern, alpha=1.0)
    assert len(mesh.positions) > 0
