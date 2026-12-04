"""Regression tests for ISS-501: eliminate V-keel false-positive penetrations while preserving true positives."""

from __future__ import annotations

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    detect_hinge_layer_penetrations,
    detect_strict_self_intersections,
)
from milcy.origami.domain import CreaseLink, CreasePattern, Face, FoldedFace, LayerAssignment
from milcy.origami.genome import adjacent_panel_pairs, separated_polygons


def test_iss501_symmetric_deep_vkeel_no_false_positive_penetrations() -> None:
    """Symmetric deep V-keel (kd=0.15, span=0.56) must pass Tier-0 with zero raw/sep/hinge hits."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.45, nose_length_ratio=0.28, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.15, crease_offset_u=0.50),
        wing=ParametricWingSpec(
            wingspan_ratio=0.56,
            dihedral_deg=6.5,
            elevon_left_deg=1.5,
            elevon_right_deg=1.5,
            has_winglet=False,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iss501-sym-vkeel")
    assert cand.metadata["tier0_valid"] is True, f"reasons={cand.metadata.get('tier0_reasons')}"
    folded = getattr(cand, "_folded_cache")[1]
    adj = adjacent_panel_pairs(folded.pattern)
    raw_hits = detect_strict_self_intersections(
        folded.faces, adjacency=adj, polygons={f.fid: f.poly3d for f in folded.faces}
    )
    sep_hits = detect_strict_self_intersections(
        folded.faces, adjacency=adj, polygons=separated_polygons(folded, alpha=0.30)
    )
    hinge_hits = detect_hinge_layer_penetrations(folded.pattern, folded.faces, folded.layers)
    assert raw_hits == []
    assert sep_hits == []
    assert hinge_hits == []


def test_iss501_192_config_boundary_sweep_zero_vkeel_false_positives() -> None:
    """192-config parameter boundary sweep must produce 0 cross-V-keel hinge FPs and 0 L/R sep-collision FPs."""
    adapter = OrigamiAdapter()
    fp_hinge = 0
    fp_lr_sep = 0

    for fc in (3, 6):
        nlr = 0.45 if fc >= 5 else 0.28
        for taper in (0.45, 0.82):
            for span_r in (0.56, 0.88):
                for wl_ang in (0.0, 5.0, 85.0, 90.0):
                    for u_off in (0.48, 0.50, 0.52):
                        for kd in (0.05, 0.15):
                            cfg = ParametricOrigamiConfig(
                                nose=ParametricNoseSpec(
                                    fold_count=fc,
                                    taper_ratio=taper,
                                    nose_length_ratio=nlr,
                                    nose_ballast_g=0.0,
                                ),
                                keel=ParametricKeelSpec(keel_depth_ratio=kd, crease_offset_u=u_off),
                                wing=ParametricWingSpec(
                                    wingspan_ratio=span_r,
                                    dihedral_deg=6.5,
                                    elevon_left_deg=1.5,
                                    elevon_right_deg=1.5,
                                    has_winglet=(wl_ang > 0.0),
                                    winglet_angle_deg=wl_ang,
                                ),
                            )
                            cand = adapter.compile_candidate(cfg, candidate_id="iss501-scan")
                            if cand.metadata["tier0_valid"]:
                                continue
                            folded = getattr(cand, "_folded_cache")[1]
                            hh = detect_hinge_layer_penetrations(folded.pattern, folded.faces, folded.layers)
                            if hh and all(
                                (h["group_a"].endswith("_l") and h["pierced_group"].endswith("_r"))
                                or (h["group_a"].endswith("_r") and h["pierced_group"].endswith("_l"))
                                for h in hh
                            ):
                                fp_hinge += 1
                            else:
                                sh = detect_strict_self_intersections(
                                    folded.faces,
                                    adjacency=adjacent_panel_pairs(folded.pattern),
                                    polygons=separated_polygons(folded, alpha=0.30),
                                )
                                if sh and all(
                                    (h["group_a"].endswith("_l") and h["group_b"].endswith("_r"))
                                    or (h["group_a"].endswith("_r") and h["group_b"].endswith("_l"))
                                    for h in sh
                                ):
                                    fp_lr_sep += 1

    assert fp_hinge == 0, f"Unexpected cross-V-keel hinge FPs: {fp_hinge}"
    assert fp_lr_sep == 0, f"Unexpected L/R keel sep-collision FPs: {fp_lr_sep}"


def test_iss501_true_synthetic_penetrations_and_hinge_piercings_still_detected() -> None:
    """True 3D penetrations, coplanar '+' crossings, and coplanar hinge piercings must remain 100% detected."""
    n_y = (0.0, 1.0, 0.0)
    n_z = (0.0, 0.0, 1.0)

    # 1. True 3D orthogonal piercing (with polygons dict supplied)
    f_h = FoldedFace(
        fid=1,
        poly3d=[(-0.02, 0.0, -0.02), (0.02, 0.0, -0.02), (0.02, 0.0, 0.02), (-0.02, 0.0, 0.02)],
        normal=n_y,
        front=n_y,
        level=0,
        group="a",
        role="a",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=1.6e-3,
    )
    f_v = FoldedFace(
        fid=2,
        poly3d=[(-0.01, -0.02, 0.0), (0.01, -0.02, 0.0), (0.01, 0.02, 0.0), (-0.01, 0.02, 0.0)],
        normal=n_z,
        front=n_z,
        level=1,
        group="b",
        role="b",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=8.0e-4,
    )
    assert len(detect_strict_self_intersections([f_h, f_v], polygons={1: f_h.poly3d, 2: f_v.poly3d})) == 1

    # 2. True coplanar '+' crossing (with polygons dict supplied)
    f_b1 = FoldedFace(
        fid=3,
        poly3d=[(-0.03, 0.0, -0.005), (0.03, 0.0, -0.005), (0.03, 0.0, 0.005), (-0.03, 0.0, 0.005)],
        normal=n_y,
        front=n_y,
        level=0,
        group="c",
        role="c",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=6.0e-4,
    )
    f_b2 = FoldedFace(
        fid=4,
        poly3d=[(-0.005, 0.0, -0.03), (0.005, 0.0, -0.03), (0.005, 0.0, 0.03), (-0.005, 0.0, 0.03)],
        normal=n_y,
        front=n_y,
        level=1,
        group="d",
        role="d",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=6.0e-4,
    )
    assert len(detect_strict_self_intersections([f_b1, f_b2], polygons={3: f_b1.poly3d, 4: f_b2.poly3d})) == 1

    # 3. True coplanar hinge piercing (strict coplanar stack)
    poly_a = [(0.0, 0.0, -0.02), (0.04, 0.0, -0.02), (0.04, 0.0, 0.02), (0.0, 0.0, 0.02)]
    poly_c = [(-0.02, 0.0, -0.03), (0.02, 0.0, -0.03), (0.02, 0.0, 0.03), (-0.02, 0.0, 0.03)]
    ha, hb = (0.0, 0.0, -0.02), (0.0, 0.0, 0.02)
    pat = CreasePattern(
        key="syn",
        label="syn",
        faces=[
            Face(fid=1, poly3d=poly_a, group="a", links=[CreaseLink("h", ha, hb, 2)]),
            Face(fid=2, poly3d=poly_a, group="b", links=[CreaseLink("h", ha, hb, 1)]),
            Face(fid=3, poly3d=poly_c, group="c", links=[]),
        ],
        nodes=[],
        creases=[],
    )
    ff_a = FoldedFace(fid=1, poly3d=poly_a, normal=n_y, front=n_y, level=0, group="a", role="a", parent=None, centroid3d=(0.02, 0.0, 0.0), area_m2=1.6e-3)
    ff_b = FoldedFace(fid=2, poly3d=poly_a, normal=n_y, front=n_y, level=1, group="b", role="b", parent=None, centroid3d=(0.02, 0.0, 0.0), area_m2=1.6e-3)
    ff_c = FoldedFace(fid=3, poly3d=poly_c, normal=n_y, front=n_y, level=2, group="c", role="c", parent=None, centroid3d=(0.0, 0.0, 0.0), area_m2=2.4e-3)
    bad_layers = LayerAssignment(index={1: 0, 3: 1, 2: 2}, reference={1: n_y, 2: n_y, 3: n_y}, max_layers=3)
    hits = detect_hinge_layer_penetrations(pat, [ff_a, ff_b, ff_c], bad_layers)
    assert len(hits) == 1 and hits[0]["pierced_face"] == 3
