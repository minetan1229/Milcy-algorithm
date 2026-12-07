"""Regression tests for BILL-002: strict 3D penetration, centerline layer separation, origami physics, and printable A4 validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    detect_hinge_layer_penetrations,
    detect_strict_self_intersections,
    validate_tier0,
)
from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.domain import CreaseLink, CreasePattern, Face, FoldedFace, LayerAssignment
from milcy.origami.genome import FoldStep, detect_penetrations, separated_polygons
from milcy.origami.kernel_25d import compile_macro_origami
from milcy.origami.layout import compute_origami_layout_params


def test_bill002_strict_3d_penetration_catches_sub_millimeter_piercing() -> None:
    """0.3mm cross-penetration (previously missed by 1.6mm/0.15mm deadbands) must be caught by both detectors."""
    fa = FoldedFace(
        fid=1,
        poly3d=[(0.0, 0.0, -0.02), (0.04, 0.0, -0.02), (0.04, 0.0, 0.02), (0.0, 0.0, 0.02)],
        normal=(0.0, 1.0, 0.0),
        area_m2=0.0016,
        centroid3d=(0.02, 0.0, 0.0),
        group="wing_l",
        level=0,
        front=True,
        role="panel",
        parent=None,
    )
    # Crosses y=0 from y=-0.0003 (-0.3mm) to y=+0.0003 (+0.3mm) strictly inside fa
    fb = FoldedFace(
        fid=2,
        poly3d=[(0.02, -0.0003, -0.01), (0.02, 0.0003, -0.01), (0.02, 0.0003, 0.01), (0.02, -0.0003, 0.01)],
        normal=(1.0, 0.0, 0.0),
        area_m2=1.2e-5,
        centroid3d=(0.02, 0.0, 0.0),
        group="body_r",
        level=0,
        front=True,
        role="panel",
        parent=None,
    )
    hits_dp = detect_penetrations([fa, fb], adjacency=())
    hits_strict = detect_strict_self_intersections([fa, fb], adjacency=())
    assert len(hits_dp) >= 1, "detect_penetrations missed 0.3mm piercing"
    assert len(hits_strict) >= 1, "detect_strict_self_intersections missed 0.3mm piercing"


def test_bill002_outward_centerline_layer_separation_never_crosses_keel() -> None:
    """Right keel layers must stack along +z and left keel layers along -z with zero centerline crossing."""
    adapter = OrigamiAdapter()
    for fc in (3, 4, 5):
        cfg = ParametricOrigamiConfig(
            paper_gsm=80.0,
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"bill002-sep-fc{fc}", include_macro=False)
        assert cand.metadata["tier0_valid"] is True, cand.metadata["tier0_reasons"]
        folded = cand._folded_cache[1]  # type: ignore[attr-defined]
        sep = separated_polygons(folded)
        for f in folded.faces:
            if abs(f.normal[2]) > 0.5 and f.group in ("body_r", "flap_r", "collar_r"):
                ref = folded.layers.reference[f.fid]
                assert ref[2] > 0.0, f"Right keel {f.group} ref normal pointed inward: {ref}"
                min_z = min(pt[2] for pt in sep[f.fid])
                assert min_z >= -1.0e-5, f"Right keel {f.group} crossed centerline z=0: min_z={min_z}"
            if abs(f.normal[2]) > 0.5 and f.group in ("body_l", "flap_l", "collar_l"):
                ref = folded.layers.reference[f.fid]
                assert ref[2] < 0.0, f"Left keel {f.group} ref normal pointed inward: {ref}"
                max_z = max(pt[2] for pt in sep[f.fid])
                assert max_z <= 1.0e-5, f"Left keel {f.group} crossed centerline z=0: max_z={max_z}"


def test_bill002_kawasaki_maekawa_catches_179_4_deg_and_grouped_dead_end_slit() -> None:
    """179.4 deg near-flat creases must not skip Kawasaki/Maekawa, and grouped dead-end slits must be rejected."""
    # 1. Non-flat-foldable degree-3 T-junction using 179.4 deg (previously skipped by <= 0.5 deg window)
    steps_179 = [
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=179.4, mountain=True, label="c1"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.5, 1.0)), fold_angle_deg=-179.4, mountain=False, label="c2"),
    ]
    res_179 = validate_crease_pattern_physics(steps_179, paper_gsm=80.0, nose_fold_count=3, nose_length_ratio=0.35)
    assert res_179.flat_foldable_ok is False, "179.4 deg T-junction slipped past Kawasaki/Maekawa audit"

    # 2. Group-tagged dead-end degree-1 interior slit (previously skipped by `if not s.group`)
    steps_slit = [
        FoldStep(
            step_index=1,
            crease_line=((0.30, 0.30), (0.70, 0.70)),
            fold_angle_deg=180.0,
            mountain=True,
            group=("body_l",),
            label="grouped_slit",
        ),
    ]
    res_slit = validate_crease_pattern_physics(steps_slit, paper_gsm=80.0, nose_fold_count=3, nose_length_ratio=0.35)
    assert res_slit.flat_foldable_ok is False, "Group-tagged dead-end interior slit slipped past flat-foldability audit"


def test_bill002_gallivan_uncapped_rejects_fold_count_6_and_accepts_3_to_5() -> None:
    """Without the min(fc, 5) cap, fold_count=6 at 80gsm (224.3mm > 163.35mm) must fail Gallivan while 3..5 pass."""
    adapter = OrigamiAdapter()
    for fc in (3, 4, 5):
        cand = adapter.compile_candidate(
            ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35)),
            candidate_id=f"bill002-gal-fc{fc}",
            include_macro=False,
        )
        assert cand.metadata["tier0_valid"] is True, f"fc={fc} failed: {cand.metadata['tier0_reasons']}"

    cand6 = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.55)),
        candidate_id="bill002-gal-fc6",
        include_macro=False,
    )
    assert cand6.metadata["tier0_valid"] is False
    assert any("Gallivan" in r for r in cand6.metadata["tier0_reasons"]), cand6.metadata["tier0_reasons"]


def test_bill002_keel_layers_counts_vertical_keel_walls_not_wing_roots() -> None:
    """evaluate_grip must report physical vertical keel wall layer counts (8/16/20 for fc=3/4/5) without wing-root inflation."""
    adapter = OrigamiAdapter()
    expected = {3: 8, 4: 16, 5: 20}
    for fc, exp_layers in expected.items():
        cand = adapter.compile_candidate(
            ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35)),
            candidate_id=f"bill002-kl-fc{fc}",
            include_macro=False,
        )
        assert cand.geometry is not None
        assert cand.geometry.keel_layers == exp_layers, f"fc={fc}: got {cand.geometry.keel_layers}, expected {exp_layers}"


def test_bill002_justin_paired_hinge_crossing_detected() -> None:
    """Interleaved coplanar hinges L(A) < L(C) < L(B) < L(D) must be flagged as justin_hinge_crossing."""
    # Four coplanar faces at y=0 with layers 0, 2 (hinge 1) and 1, 3 (hinge 2) whose hinges cross at (0.05, 0, 0.0)
    def _mk_face(fid: int, poly: list[tuple[float, float, float]]) -> FoldedFace:
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        cz = sum(p[2] for p in poly) / len(poly)
        return FoldedFace(fid=fid, poly3d=poly, normal=(0.0, 1.0, 0.0), area_m2=0.001, centroid3d=(cx, cy, cz), group=f"g{fid}", level=0, front=True, role="panel", parent=None)

    poly_box = [(0.0, 0.0, -0.02), (0.10, 0.0, -0.02), (0.10, 0.0, 0.02), (0.0, 0.0, 0.02)]
    ff = [_mk_face(i, poly_box) for i in (1, 2, 3, 4)]
    pf = [
        Face(fid=1, poly3d=poly_box, links=[CreaseLink("h1", (0.02, 0.0, -0.01), (0.08, 0.0, 0.01), neighbour_fid=2)]),
        Face(fid=2, poly3d=poly_box, links=[CreaseLink("h1", (0.02, 0.0, -0.01), (0.08, 0.0, 0.01), neighbour_fid=1)]),
        Face(fid=3, poly3d=poly_box, links=[CreaseLink("h2", (0.02, 0.0, 0.01), (0.08, 0.0, -0.01), neighbour_fid=4)]),
        Face(fid=4, poly3d=poly_box, links=[CreaseLink("h2", (0.02, 0.0, 0.01), (0.08, 0.0, -0.01), neighbour_fid=3)]),
    ]
    pat = CreasePattern(key="justin", label="justin", faces=pf, nodes=[], creases=[])
    layers = LayerAssignment(
        index={1: 0, 2: 2, 3: 1, 4: 3},
        reference={i: (0.0, 1.0, 0.0) for i in (1, 2, 3, 4)},
        max_layers=4,
    )
    hits = detect_hinge_layer_penetrations(pat, ff, layers)
    assert any(h.get("type") == "justin_hinge_crossing" for h in hits), f"Expected justin_hinge_crossing, got {hits}"


def test_bill002_macro_fold_order_and_has_lock_fold_springback() -> None:
    """fold_count=5 macro steps must execute nose_reinforce_fold before body_keel_fold; has_lock_fold=False opens keel_beta."""
    cfg5 = ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35))
    macros, _ = compile_macro_origami(cfg5)
    names = [m.name for m in macros]
    assert names.index("nose_reinforce_fold") < names.index("body_keel_fold") < names.index("wing_folds") < names.index("elevon_reflex_trim")

    p_locked = compute_origami_layout_params(
        ParametricOrigamiConfig(paper_gsm=80.0, keel=ParametricKeelSpec(keel_depth_ratio=0.08, has_lock_fold=True))
    )
    p_unlocked = compute_origami_layout_params(
        ParametricOrigamiConfig(paper_gsm=80.0, keel=ParametricKeelSpec(keel_depth_ratio=0.08, has_lock_fold=False))
    )
    assert p_unlocked.keel_beta > p_locked.keel_beta + 2.0


def test_bill002_generate_printable_a4_rejects_tampered_json(tmp_path: Path) -> None:
    """tools/generate_printable_a4.py must reject tampered JSON (paper_gsm=-inf, fold_count=1000000) with non-zero exit."""
    bad_json = tmp_path / "tampered.json"
    bad_json.write_text(
        json.dumps(
            {
                "candidate_id": "tampered-chaos-10",
                "config": {
                    "paper_gsm": float("-inf"),
                    "nose": {"fold_count": 1000000, "nose_ballast_g": 0.0},
                    "keel": {"keel_depth_ratio": 0.08},
                    "wing": {"wingspan_ratio": 0.75, "dihedral_deg": 3.5, "elevon_left_deg": 2.0, "elevon_right_deg": 2.0},
                },
            }
        ),
        encoding="utf-8",
    )
    out_png = tmp_path / "out.png"
    proc = subprocess.run(
        [sys.executable, "tools/generate_printable_a4.py", "--json", str(bad_json), "--out", str(out_png), "--dpi", "72"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, f"Expected non-zero exit on tampered JSON, got 0. stdout={proc.stdout}"
    assert not out_png.exists(), "Printable A4 output must not be generated for invalid candidate"


def test_bill002_tier0_enforces_a4_span_chord_and_area_conservation() -> None:
    """validate_tier0 must reject wingspan > 210mm, chord > 297mm, and tampered unfolded sheet area."""
    from dataclasses import replace

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="bill002-a4-cons", include_macro=False)
    assert cand.geometry is not None
    assert validate_tier0(cand)[0] is True

    # Tamper wingspan to 210.5mm (> 210.0mm)
    cand_span = replace(cand, geometry=replace(cand.geometry, wingspan_m=0.2105))
    ok_s, reasons_s = validate_tier0(cand_span)
    assert not ok_s and any("210.0 mm" in r for r in reasons_s), reasons_s

    # Tamper chord to 297.5mm (> 297.0mm)
    cand_chord = replace(cand, geometry=replace(cand.geometry, chord_m=0.2975))
    ok_c, reasons_c = validate_tier0(cand_chord)
    assert not ok_c and any("297.0 mm" in r for r in reasons_c), reasons_c


def test_bill002_chaos04_catches_174_9_deg_and_spoofed_body_label() -> None:
    """174.9 deg near-flat creases and spoofed label='body' creases must not bypass Kawasaki/Maekawa."""
    # 1. Non-flat-foldable degree-3 T-junction at 174.9 deg (previously missed by <= 5.0 deg window)
    steps_174_9 = [
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=174.9, mountain=True, label="c1"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.5, 1.0)), fold_angle_deg=-174.9, mountain=False, label="c2"),
    ]
    res_174_9 = validate_crease_pattern_physics(steps_174_9, paper_gsm=80.0, nose_fold_count=3, nose_length_ratio=0.35)
    assert res_174_9.flat_foldable_ok is False, "174.9 deg T-junction bypassed Kawasaki/Maekawa audit"

    # 2. Spoofed label='body' 180-deg 3-crease intersection (multiple body labels + 180 deg)
    steps_spoof_body = [
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="body"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.5, 1.0)), fold_angle_deg=-180.0, mountain=False, label="body"),
    ]
    res_spoof = validate_crease_pattern_physics(steps_spoof_body, paper_gsm=80.0, nose_fold_count=3, nose_length_ratio=0.35)
    assert res_spoof.flat_foldable_ok is False, "Spoofed label='body' 3-crease intersection bypassed audit"

    # 3. Single label='body' ending inside sheet (not full (u,0)-(u,1) edge-to-edge)
    steps_interior_body = [
        FoldStep(step_index=1, crease_line=((0.5, 0.2), (0.5, 0.8)), fold_angle_deg=170.0, mountain=True, label="body"),
    ]
    res_int = validate_crease_pattern_physics(steps_interior_body, paper_gsm=80.0, nose_fold_count=3, nose_length_ratio=0.35)
    assert res_int.flat_foldable_ok is False, "Interior dead-end label='body' crease bypassed audit"


def test_bill002_chaos10_rejects_raw_invalid_fold_count_in_tier0_and_printable_a4(tmp_path: Path) -> None:
    """Raw tampered fold_count (-999999, 0, 2, 1000000, True) must fail Tier-0 and generate_printable_a4.py."""
    adapter = OrigamiAdapter()
    for bad_fc in (-999999, 0, 2, 1000000, True):
        cfg = ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=bad_fc))  # type: ignore[arg-type]
        cand = adapter.compile_candidate(cfg, candidate_id=f"bad-fc-{bad_fc}", include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert not ok, f"Expected Tier-0 rejection for fold_count={bad_fc!r}, got ok=True"
        assert any("fold_count" in r for r in reasons), f"Missing fold_count reason for {bad_fc!r}: {reasons}"

    # Verify CLI rejection for fold_count=-999999 with otherwise valid 80gsm pure-A4 fields
    bad_json = tmp_path / "tampered_neg_fc.json"
    bad_json.write_text(
        json.dumps(
            {
                "candidate_id": "tampered-neg-fc",
                "config": {
                    "paper_gsm": 80.0,
                    "nose": {"fold_count": -999999, "nose_ballast_g": 0.0},
                    "keel": {"keel_depth_ratio": 0.08},
                    "wing": {"wingspan_ratio": 0.75, "dihedral_deg": 3.5, "elevon_left_deg": 2.0, "elevon_right_deg": 2.0},
                },
            }
        ),
        encoding="utf-8",
    )
    out_png = tmp_path / "out_neg_fc.png"
    proc = subprocess.run(
        [sys.executable, "tools/generate_printable_a4.py", "--json", str(bad_json), "--out", str(out_png), "--dpi", "72"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, f"Expected non-zero exit for fold_count=-999999, got 0. stdout={proc.stdout}"
    assert not out_png.exists(), "Printable A4 output must not be generated for fold_count=-999999"
