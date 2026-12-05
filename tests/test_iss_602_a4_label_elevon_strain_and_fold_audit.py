"""Regression tests for ISS-602 (REALIZABILITY):
- extract_unfolded_crease_segments 1-indexed zero-padded label parity
- Continuous elevon chordwise arc-length preservation & 5% non-isometric edge strain Tier 0 gate
- Flat-foldability double loophole closure (149.9999 deg / 45 deg slits & group=('flap_l',) reflected target slit)
- check_justin_non_crossing 0.050 mm same-cluster normal step detection
"""
from __future__ import annotations

from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics
from milcy.origami.domain import (
    CreasePattern,
    Face,
    FoldedFace,
    LayerAssignment,
    check_justin_non_crossing,
)
from milcy.origami.genome import FoldStep, fold_genome
from tools.generate_printable_a4 import extract_unfolded_crease_segments


def test_a4_extract_unfolded_crease_segments_1indexed_label_parity() -> None:
    adapter = OrigamiAdapter()
    cfg5 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5),
        wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=4.0, elevon_right_deg=4.0),
    )
    cand = adapter.compile_candidate(cfg5, candidate_id="iss602-a4-5fold")
    assert cand.raw_genome is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
    segs = extract_unfolded_crease_segments(folded.pattern, cand.raw_genome)
    labels = {lbl for lbl, _, _ in segs}

    expected = {
        "body",
        "corner_l",
        "corner_r",
        "collar_l",
        "collar_r",
        "nose_lock_l",
        "nose_lock_r",
        "nose_reinforce_l",
        "nose_reinforce_r",
        "wing_l",
        "wing_r",
        "winglet_l",
        "winglet_r",
        "elevon_l",
        "elevon_r",
    }
    assert expected.issubset(labels), f"Missing labels: {expected - labels}"
    # No unmapped raw stepXX keys may leak into printable pattern labels
    assert not any(lbl.startswith("step") for lbl in labels), f"Unmapped step keys leaked: {labels}"


def test_continuous_elevon_strain_gate_passes_normal_and_rejects_high_angles() -> None:
    adapter = OrigamiAdapter()

    for el_ok in (3.0, 6.0, 8.0):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4),
            wing=ParametricWingSpec(
                wingspan_ratio=0.72,
                dihedral_deg=4.0,
                elevon_left_deg=el_ok,
                elevon_right_deg=el_ok,
                has_winglet=True,
            ),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss602-el-{el_ok}")
        ok, reasons = validate_tier0(cand)
        assert ok is True, f"Valid trim elevon={el_ok} deg failed Tier 0: {reasons}"
        assert float(cand.metadata.get("max_elevon_edge_strain", 0.0)) <= 0.05

    for el_bad in (12.0, 15.0):
        cfg_bad = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4),
            wing=ParametricWingSpec(
                wingspan_ratio=0.72,
                dihedral_deg=4.0,
                elevon_left_deg=el_bad,
                elevon_right_deg=el_bad,
                has_winglet=True,
            ),
        )
        cand_bad = adapter.compile_candidate(cfg_bad, candidate_id=f"iss602-el-bad-{el_bad}")
        ok_bad, reasons_bad = validate_tier0(cand_bad)
        assert ok_bad is False, f"Excessive elevon={el_bad} deg should fail Tier 0"
        assert float(cand_bad.metadata.get("max_elevon_edge_strain", 0.0)) > 0.05
        assert any("edge strain" in r for r in reasons_bad)


def test_flat_fold_double_loophole_149deg_and_reflected_group_slit_rejected() -> None:
    # 1. 149.9999 deg T-junction + isolated slit must be rejected
    steps_149 = [
        FoldStep(
            step_index=1,
            label="body",
            fold_angle_deg=149.9999,
            crease_line=((0.5, 0.0), (0.5, 1.0)),
            mountain=True,
            set_group_pair=("body_l", "body_r"),
        ),
        FoldStep(
            step_index=2,
            label="t_branch",
            fold_angle_deg=149.9999,
            crease_line=((0.5, 0.5), (0.8, 0.5)),
            mountain=True,
            group=("body_r",),
        ),
        FoldStep(
            step_index=3,
            label="slit",
            fold_angle_deg=149.9999,
            crease_line=((0.2, 0.4), (0.4, 0.6)),
            mountain=True,
            group=("body_l",),
        ),
    ]
    res_149 = validate_crease_pattern_physics(steps_149)
    assert res_149.flat_foldable_ok is False

    # 2. Shallow 45 deg isolated interior slit must be rejected
    steps_45 = [
        FoldStep(
            step_index=1,
            label="body",
            fold_angle_deg=180.0,
            crease_line=((0.5, 0.0), (0.5, 1.0)),
            mountain=True,
            set_group_pair=("body_l", "body_r"),
        ),
        FoldStep(
            step_index=2,
            label="slit45",
            fold_angle_deg=45.0,
            crease_line=((0.2, 0.4), (0.4, 0.6)),
            mountain=True,
            group=("body_l",),
        ),
    ]
    res_45 = validate_crease_pattern_physics(steps_45)
    assert res_45.flat_foldable_ok is False

    # 3. Reflected group=('flap_l',) target degree-1 isolated slit must be rejected
    comp = ParametricOrigamiCompiler()
    base_steps = list(comp.compile_steps(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=4))))
    bad_flap_slit = FoldStep(
        step_index=99,
        label="bad_flap_slit",
        fold_angle_deg=180.0,
        crease_line=((0.35, 0.80), (0.40, 0.85)),
        mountain=True,
        group=("flap_l",),
    )
    res_flap = validate_crease_pattern_physics(base_steps + [bad_flap_slit])
    assert res_flap.flat_foldable_ok is False

    # 3b. Exact Agent-GEO counterexample: fc=3 + reflected group=('flap_l',) with set_group='bogus_slit' or default 'base'
    base_steps_fc3 = list(comp.compile_steps(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3))))
    for sg in ("bogus_slit", "base"):
        slit_fc3 = FoldStep(
            step_index=99,
            label=f"slit_{sg}",
            fold_angle_deg=180.0,
            crease_line=((0.12, 0.85), (0.22, 0.85)),
            mountain=True,
            group=("flap_l",),
            set_group=sg,
        )
        res_fc3 = validate_crease_pattern_physics(base_steps_fc3 + [slit_fc3])
        assert res_fc3.flat_foldable_ok is False, f"Slit with set_group={sg!r} bypassed audit!"
        assert res_fc3.maekawa_violations >= 1

    # 4. Standard 3-, 4-, 5-fold aircraft remain flat_foldable_ok == True
    for fc in (3, 4, 5):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc), wing=ParametricWingSpec(has_winglet=True))
        steps_ok = comp.compile_steps(cfg)
        audit = validate_crease_pattern_physics(steps_ok, nose_fold_count=fc, nose_length_ratio=cfg.nose.nose_length_ratio)
        assert audit.flat_foldable_ok is True, f"Valid {fc}-fold failed: {audit.reasons}"


def test_justin_non_crossing_detects_0p050mm_same_cluster_step() -> None:
    ident_rot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    zero_t = (0.0, 0.0, 0.0)
    up_n = (0.0, 1.0, 0.0)

    # Faces A (layer 0) and B (layer 2) share flat-sheet crease along x=0, z in [0, 0.04]
    poly_a = [(0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.04, 0.0, 0.04), (0.0, 0.0, 0.04)]
    poly_b = [(0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.04, 0.0, 0.04), (0.0, 0.0, 0.04)]
    # In flat sheet, B is reflected across x=0 so rot flips X and shares x=0 edge with A
    flip_x_rot = ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))

    for y_c_m in (0.0, 5.0e-5):  # 0.000 mm and 0.050 mm (half paper thickness)
        poly_c = [(-0.02, y_c_m, -0.01), (0.02, y_c_m, -0.01), (0.02, y_c_m, 0.05), (-0.02, y_c_m, 0.05)]
        pfaces = [
            Face(fid=1, poly3d=poly_a, rot=ident_rot, trans=zero_t, parent=None, group="a", level=0, role="a", depth=0),
            Face(fid=2, poly3d=poly_b, rot=flip_x_rot, trans=zero_t, parent=None, group="b", level=1, role="b", depth=1),
            Face(fid=3, poly3d=poly_c, rot=ident_rot, trans=(0.0, y_c_m, 0.0), parent=None, group="c", level=1, role="c", depth=1),
        ]
        ffaces = [
            FoldedFace(fid=1, poly3d=poly_a, normal=up_n, front=True, level=0, group="a", role="a", parent=None, centroid3d=(0.02, 0.0, 0.02), area_m2=0.0016),
            FoldedFace(fid=2, poly3d=poly_b, normal=up_n, front=False, level=1, group="b", role="b", parent=None, centroid3d=(0.02, 0.0, 0.02), area_m2=0.0016),
            FoldedFace(fid=3, poly3d=poly_c, normal=up_n, front=True, level=1, group="c", role="c", parent=None, centroid3d=(0.0, y_c_m, 0.02), area_m2=0.0024),
        ]
        pattern = CreasePattern(key="justin_step", label="justin_step", faces=pfaces, nodes=[], creases=[])
        layers = LayerAssignment(
            index={1: 0, 3: 1, 2: 2},
            reference={1: up_n, 2: up_n, 3: up_n},
            max_layers=3,
        )
        viols = check_justin_non_crossing(ffaces, pattern, layers)
        assert len(viols) >= 1, f"Justin crease-trapping missed at y_c={y_c_m * 1000:.3f}mm"
