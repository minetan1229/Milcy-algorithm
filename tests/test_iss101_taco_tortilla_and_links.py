"""Regression tests for ISS-101: CreaseLink inheritance, y_datum sync, and independent 1um Taco-Tortilla verification."""

from __future__ import annotations

import math
from dataclasses import replace

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, extract_airframe_geometry, validate_tier0
from milcy.origami.domain import (
    CreaseLink,
    FoldedFace,
    LayerAssignment,
    _clip_segment_to_poly_edges_3d,
    _dot3,
    _len3,
    _project_polygon,
    _sub3,
    assign_layers,
)
from milcy.origami.genome import adjacent_panel_pairs, fold_genome


def _independent_taco_tortilla_count(geom) -> int:
    """Independent 1um-precision Taco-Tortilla checker directly from adjacent_panel_pairs & poly3d."""
    fmap = {f.fid: f for f in geom.faces}
    adj = adjacent_panel_pairs(geom.pattern)
    viols = 0
    for fid_a, fid_b in sorted(adj):
        if fid_a not in fmap or fid_b not in fmap:
            continue
        fa, fb = fmap[fid_a], fmap[fid_b]
        if _dot3(fa.front, fb.front) >= -0.99 or abs(_dot3(fa.normal, fb.normal)) < 0.9999:
            continue
        shared = None
        na = len(fa.poly3d)
        for i in range(na):
            e0, e1 = fa.poly3d[i], fa.poly3d[(i + 1) % na]
            seg = _clip_segment_to_poly_edges_3d(e0, e1, fb.poly3d)
            if seg is not None and (
                shared is None or _len3(_sub3(seg[1], seg[0])) > _len3(_sub3(shared[1], shared[0]))
            ):
                shared = seg
        if shared is None:
            continue
        ref = geom.layers.reference[fid_a]
        hp = _project_polygon(shared, ref)
        hp0, hp1 = hp[0], hp[1]
        za, zb = geom.layers.index[fid_a], geom.layers.index[fid_b]
        lo, hi = min(za, zb), max(za, zb)
        for fc in geom.faces:
            if fc.fid in (fid_a, fid_b) or abs(_dot3(fc.normal, ref)) < 0.99:
                continue
            zc = geom.layers.index[fc.fid]
            if not (lo < zc < hi):
                continue
            pc = _project_polygon(fc.poly3d, ref)
            n = len(pc)
            area2 = sum(pc[i][0] * pc[(i + 1) % n][1] - pc[(i + 1) % n][0] * pc[i][1] for i in range(n))
            if abs(area2) <= 1e-12:
                continue
            ori = 1.0 if area2 > 0 else -1.0
            dx, dy = hp1[0] - hp0[0], hp1[1] - hp0[1]
            t_lo, t_hi = 0.0, 1.0
            hit = True
            for i in range(n):
                a_v, b_v = pc[i], pc[(i + 1) % n]
                ex, ey = b_v[0] - a_v[0], b_v[1] - a_v[1]
                el = math.hypot(ex, ey)
                if el <= 1e-12:
                    continue
                nx, ny = (-ey / el) * ori, (ex / el) * ori
                num = (hp0[0] - a_v[0]) * nx + (hp0[1] - a_v[1]) * ny - 1e-6
                den = dx * nx + dy * ny
                if abs(den) <= 1e-12:
                    if num <= 0.0:
                        hit = False
                        break
                elif den > 0.0:
                    t_lo = max(t_lo, -num / den)
                else:
                    t_hi = min(t_hi, -num / den)
                if t_lo >= t_hi - 1e-9:
                    hit = False
                    break
            if hit and t_hi > t_lo + 1e-9:
                viols += 1
    return viols


def test_iss101_zero_dangling_links_synced_datum_and_zero_independent_taco_tortilla() -> None:
    """fc=3..6 + variants must have 0 dangling/asymmetric links, FoldedFace.links on poly3d, and 0 indep 1um TT violations."""
    adapter = OrigamiAdapter()
    base = ParametricOrigamiConfig()
    cases = [
        ("default_fc4", base),
        ("fc3_el0", replace(base, nose=replace(base.nose, fold_count=3), wing=replace(base.wing, elevon_left_deg=0.0, elevon_right_deg=0.0))),
        ("fc4_el0", replace(base, nose=replace(base.nose, fold_count=4), wing=replace(base.wing, elevon_left_deg=0.0, elevon_right_deg=0.0))),
        ("fc5_el0", replace(base, nose=replace(base.nose, fold_count=5), wing=replace(base.wing, elevon_left_deg=0.0, elevon_right_deg=0.0))),
        ("fc6_el0", replace(base, nose=replace(base.nose, fold_count=6), wing=replace(base.wing, elevon_left_deg=0.0, elevon_right_deg=0.0))),
        ("fc5_asym_keel", replace(base, nose=replace(base.nose, fold_count=5), keel=replace(base.keel, crease_offset_u=0.515))),
        ("fc6_neg_dih", replace(base, nose=replace(base.nose, fold_count=6), wing=replace(base.wing, dihedral_deg=-3.0))),
        ("fc6_high_keel", replace(base, nose=replace(base.nose, fold_count=6), keel=replace(base.keel, keel_depth_ratio=0.13))),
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

        # Verify every FoldedFace.links endpoint lies on its face's poly3d boundary (guards y_datum shift sync)
        for f in geom.faces:
            for lk in f.links:
                assert _clip_segment_to_poly_edges_3d(lk.a, lk.b, f.poly3d) is not None, (
                    f"{label}: FoldedFace({f.fid}).link(->{lk.neighbour_fid}) does not lie on face poly3d"
                )
                nbr = fmap[lk.neighbour_fid]
                assert any(nl.neighbour_fid == f.fid for nl in nbr.links), (
                    f"{label}: asymmetric CreaseLink {f.fid} -> {lk.neighbour_fid}"
                )

        assert not geom.layers.has_cycle
        assert geom.layers.taco_tortilla_violations == 0
        assert _independent_taco_tortilla_count(geom) == 0, f"{label} failed independent 1um Taco-Tortilla check"


def test_iss101_unsatisfiable_taco_tortilla_detected_and_rejected_at_tier0() -> None:
    """When hard depth constraints trap face C strictly inside 180-deg hinge (A, B), solver flags violation and Tier 0 rejects."""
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
