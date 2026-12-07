"""Regression tests for ISS-101: CreaseLink rewiring, Justin/Bern-Hayes layer order, and unified alpha."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    detect_hinge_layer_penetrations,
    extract_airframe_geometry,
)
from milcy.origami.domain import CreaseLink, CreasePattern, Face, FoldedFace, LayerAssignment


def test_iss101_fold_counts_3_to_6_zero_dangling_and_zero_hinge_piercings() -> None:
    """fold_count=3..6 must have 0 dangling CreaseLinks, 0 hinge piercings, and pass Tier-0."""
    adapter = OrigamiAdapter()

    for fc in (3, 4, 5, 6):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(
                fold_count=fc,
                taper_ratio=0.62,
                nose_length_ratio=0.35,
                nose_ballast_g=0.0,
            ),
            wing=ParametricWingSpec(
                wingspan_ratio=0.76,
                dihedral_deg=6.5,
                elevon_left_deg=1.2,
                elevon_right_deg=1.2,
            ),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss101-fc{fc}")
        if fc <= 5:
            assert cand.metadata["tier0_valid"] is True, (
                f"fc={fc} failed Tier-0: {cand.metadata.get('tier0_reasons')}"
            )
        else:
            assert cand.metadata["tier0_valid"] is False
            assert cand.geometry is not None and cand.geometry.thickness_limit_ok is False
        folded = getattr(cand, "_folded_cache")[1]
        live_fids = {f.fid for f in folded.faces}
        total_links = sum(len(pf.links) for pf in folded.pattern.faces)
        dangling = sum(
            1
            for pf in folded.pattern.faces
            for lk in pf.links
            if lk.neighbour_fid not in live_fids
        )
        assert total_links > 0, f"fc={fc}: expected non-empty CreaseLinks"
        assert dangling == 0, f"fc={fc}: found {dangling}/{total_links} dangling CreaseLinks"
        assert folded.layers.has_cycle is False, f"fc={fc}: layer DAG reported cycle"

        hinge_hits = detect_hinge_layer_penetrations(folded.pattern, folded.faces, folded.layers)
        assert hinge_hits == [], f"fc={fc}: unexpected hinge piercings: {hinge_hits}"


def test_iss101_synthetic_hinge_piercing_detected_and_rejected() -> None:
    """Dedicated O(|E_links|) checker must catch synthetic Justin/Bern-Hayes hinge violations."""
    # Two coplanar faces A (L=0) and B (L=2) joined by a hinge along x=0, z in [-0.02, +0.02],
    # while coplanar face C (L=1) spans x in [-0.02, +0.02], z in [-0.03, +0.03] across the hinge.
    poly_a = [(0.0, 0.0, -0.02), (0.04, 0.0, -0.02), (0.04, 0.0, 0.02), (0.0, 0.0, 0.02)]
    poly_b = [(0.0, 0.0, -0.02), (0.04, 0.0, -0.02), (0.04, 0.0, 0.02), (0.0, 0.0, 0.02)]
    poly_c = [(-0.02, 0.0, -0.03), (0.02, 0.0, -0.03), (0.02, 0.0, 0.03), (-0.02, 0.0, 0.03)]
    hinge_a = (0.0, 0.0, -0.02)
    hinge_b = (0.0, 0.0, 0.02)

    pf_a = Face(fid=1, poly3d=poly_a, group="a", links=[CreaseLink("h1", hinge_a, hinge_b, 2)])
    pf_b = Face(fid=2, poly3d=poly_b, group="b", links=[CreaseLink("h1", hinge_a, hinge_b, 1)])
    pf_c = Face(fid=3, poly3d=poly_c, group="c", links=[])
    pattern = CreasePattern(key="syn", label="syn", faces=[pf_a, pf_b, pf_c], nodes=[], creases=[])

    n_up = (0.0, 1.0, 0.0)
    ff_a = FoldedFace(fid=1, poly3d=poly_a, normal=n_up, front=n_up, level=0, group="a", role="a", parent=None, centroid3d=(0.02, 0.0, 0.0), area_m2=1.6e-3)
    ff_b = FoldedFace(fid=2, poly3d=poly_b, normal=n_up, front=n_up, level=1, group="b", role="b", parent=None, centroid3d=(0.02, 0.0, 0.0), area_m2=1.6e-3)
    ff_c = FoldedFace(fid=3, poly3d=poly_c, normal=n_up, front=n_up, level=2, group="c", role="c", parent=None, centroid3d=(0.0, 0.0, 0.0), area_m2=2.4e-3)

    bad_layers = LayerAssignment(
        index={1: 0, 3: 1, 2: 2},
        reference={1: n_up, 2: n_up, 3: n_up},
        max_layers=3,
    )
    hits = detect_hinge_layer_penetrations(pattern, [ff_a, ff_b, ff_c], bad_layers)
    assert len(hits) == 1
    assert hits[0]["type"] == "hinge_layer_penetration"
    assert hits[0]["pierced_face"] == 3

    good_layers = LayerAssignment(
        index={1: 0, 2: 1, 3: 2},
        reference={1: n_up, 2: n_up, 3: n_up},
        max_layers=3,
    )
    assert detect_hinge_layer_penetrations(pattern, [ff_a, ff_b, ff_c], good_layers) == []

    # Verify extract_airframe_geometry rejects a real folded solid if its layer order is corrupted
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.35, nose_ballast_g=0.0),
        ),
        candidate_id="iss101-corrupt-test",
    )
    folded = getattr(cand, "_folded_cache")[1]
    # Corrupt one nose_tip_r face layer to sit far across coplanar collar/flap/body layers
    corrupted_idx = dict(folded.layers.index)
    nose_tips_r = [f.fid for f in folded.faces if f.group == "nose_tip_r"]
    assert nose_tips_r
    corrupted_idx[nose_tips_r[0]] = max(corrupted_idx.values()) + 5
    corrupted_layers = replace(folded.layers, index=corrupted_idx)
    corrupted_geom_obj = SimpleNamespace(
        faces=folded.faces,
        pattern=folded.pattern,
        layers=corrupted_layers,
        mass_kg=folded.mass_kg,
        wing_area_m2=folded.wing_area_m2,
        span_m=folded.span_m,
        chord_m=folded.chord_m,
        cg=folded.cg,
        planform_area_m2=getattr(folded, "planform_area_m2", 0.0),
    )
    airframe = extract_airframe_geometry(corrupted_geom_obj)
    assert airframe.fold_valid is False
    assert airframe.penetrations >= 1


def test_iss101_ref_balanced_glider_passes_tier0_with_unified_alpha() -> None:
    """ref_balanced_glider must pass Tier-0 once extract_airframe_geometry and validate_tier0 share alpha."""
    adapter = OrigamiAdapter()
    ref_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=4,
            taper_ratio=0.65,
            nose_length_ratio=0.30,
            nose_ballast_g=0.0,
        ),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(
            wingspan_ratio=0.78,
            dihedral_deg=3.5,
            elevon_left_deg=2.5,
            elevon_right_deg=2.5,
            has_winglet=True,
        ),
    )
    cand = adapter.compile_candidate(ref_cfg, candidate_id="ref_balanced_glider")
    assert cand.metadata["tier0_valid"] is True, f"reasons={cand.metadata.get('tier0_reasons')}"
    assert cand.metadata["tier0_reasons"] == []
    assert cand.geometry is not None
    assert cand.geometry.penetrations == 0

    folded = getattr(cand, "_folded_cache")[1]
    live_fids = {f.fid for f in folded.faces}
    dangling = sum(1 for pf in folded.pattern.faces for lk in pf.links if lk.neighbour_fid not in live_fids)
    assert dangling == 0
    assert detect_hinge_layer_penetrations(folded.pattern, folded.faces, folded.layers) == []
