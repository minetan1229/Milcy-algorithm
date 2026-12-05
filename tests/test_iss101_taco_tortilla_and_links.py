"""Regression tests for ISS-101: CreaseLink inheritance and Taco-Tortilla non-interleaving layer solver."""

from __future__ import annotations

from dataclasses import replace

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, extract_airframe_geometry, validate_tier0
from milcy.origami.domain import CreaseLink, FoldedFace, LayerAssignment, assign_layers
from milcy.origami.genome import fold_genome


def test_iss101_zero_dangling_links_and_zero_taco_tortilla_fc3_to_fc6() -> None:
    """fc=3..6 and default config must have 0 dangling CreaseLinks, 0 Taco-Tortilla violations, and tier0=True."""
    adapter = OrigamiAdapter()
    base = ParametricOrigamiConfig()
    cases = [
        ("default_fc4", base),
        ("fc3_el0", replace(base, nose=replace(base.nose, fold_count=3), wing=replace(base.wing, elevon_left_deg=0.0, elevon_right_deg=0.0))),
        ("fc4_el0", replace(base, nose=replace(base.nose, fold_count=4), wing=replace(base.wing, elevon_left_deg=0.0, elevon_right_deg=0.0))),
        ("fc5_el0", replace(base, nose=replace(base.nose, fold_count=5), wing=replace(base.wing, elevon_left_deg=0.0, elevon_right_deg=0.0))),
        ("fc6_el0", replace(base, nose=replace(base.nose, fold_count=6), wing=replace(base.wing, elevon_left_deg=0.0, elevon_right_deg=0.0))),
    ]
    for label, cfg in cases:
        cand = adapter.compile_candidate(cfg, candidate_id=label, include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert ok, f"{label} failed tier0: {reasons}"
        geom = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
        fmap = {f.fid: f for f in geom.faces}
        total_links = sum(len(pf.links) for pf in geom.pattern.faces)
        valid_links = sum(1 for pf in geom.pattern.faces for lk in pf.links if lk.neighbour_fid in fmap)
        assert total_links > 0
        assert valid_links == total_links, f"{label} has {total_links - valid_links} dangling CreaseLinks"
        assert not geom.layers.has_cycle
        assert geom.layers.taco_tortilla_violations == 0, f"{label} has {geom.layers.taco_tortilla_violations} Taco-Tortilla violations"


def test_iss101_unsatisfiable_taco_tortilla_detected_and_rejected_at_tier0() -> None:
    """When hard depth constraints trap face C strictly inside 180-deg hinge (A, B), solver flags violation and Tier 0 rejects."""
    # Face A (z=0.000) and Face B (z=0.002) are connected by a 180-deg hinge along x=0.05, y in [0.02, 0.08].
    # Face C sits strictly between them in depth (z=0.001) and covers x in [0.0, 0.1], y in [0.0, 0.1], piercing the hinge.
    hinge_a = (0.05, 0.02, 0.000)
    hinge_b = (0.05, 0.08, 0.000)
    fa = FoldedFace(
        fid=1,
        poly3d=[(0.05, 0.02, 0.000), (0.09, 0.02, 0.000), (0.09, 0.08, 0.000), (0.05, 0.08, 0.000)],
        normal=(0.0, 0.0, 1.0),
        front=(0.0, 0.0, 1.0),
        level=0,
        group="a",
        role="a",
        parent=None,
        centroid3d=(0.07, 0.05, 0.000),
        area_m2=0.0024,
        links=(CreaseLink(key="h180", a=hinge_a, b=hinge_b, neighbour_fid=2),),
    )
    fb = FoldedFace(
        fid=2,
        poly3d=[(0.05, 0.02, 0.002), (0.09, 0.02, 0.002), (0.09, 0.08, 0.002), (0.05, 0.08, 0.002)],
        normal=(0.0, 0.0, 1.0),
        front=(0.0, 0.0, -1.0),
        level=1,
        group="b",
        role="b",
        parent=0,
        centroid3d=(0.07, 0.05, 0.002),
        area_m2=0.0024,
        links=(CreaseLink(key="h180", a=hinge_a, b=hinge_b, neighbour_fid=1),),
    )
    fc = FoldedFace(
        fid=3,
        poly3d=[(0.00, 0.00, 0.001), (0.10, 0.00, 0.001), (0.10, 0.10, 0.001), (0.00, 0.10, 0.001)],
        normal=(0.0, 0.0, 1.0),
        front=(0.0, 0.0, 1.0),
        level=2,
        group="c",
        role="c",
        parent=None,
        centroid3d=(0.05, 0.05, 0.001),
        area_m2=0.0100,
        links=(),
    )
    la = assign_layers([fa, fb, fc])
    assert la.taco_tortilla_violations >= 1

    # Verify extract_airframe_geometry marks fold_valid=False when taco_tortilla_violations > 0
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="tt-reject", include_macro=False)
    folded = fold_genome(cand.raw_genome, paper_gsm=cand.config.paper_gsm)
    bad_layers = LayerAssignment(
        index=folded.layers.index,
        reference=folded.layers.reference,
        max_layers=folded.layers.max_layers,
        has_cycle=False,
        cycle_face_count=0,
        taco_tortilla_violations=1,
    )
    bad_folded = replace(folded, layers=bad_layers)
    airframe = extract_airframe_geometry(bad_folded, step_count=cand.step_count)
    assert airframe.fold_valid is False
