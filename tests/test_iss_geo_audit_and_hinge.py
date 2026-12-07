"""Regression tests for ISS-04: crease-pattern audit loophole closure & Justin/Bern-Hayes hinge penetration checks."""

from __future__ import annotations

from milcy.interfaces import ParametricKeelSpec, ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, detect_hinge_layer_penetrations
from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.domain import CreaseLink, CreasePattern, Face, FoldedFace, LayerAssignment
from milcy.origami.genome import FoldStep


def test_iss04_grouped_isolated_slit_rejected() -> None:
    """An isolated interior slit with s.group set must not bypass dead-end detection."""
    slit = [
        FoldStep(
            step_index=0,
            crease_line=((0.15, 0.15), (0.30, 0.30)),
            fold_angle_deg=180.0,
            mountain=True,
            group=("body_l",),
        )
    ]
    res = validate_crease_pattern_physics(slit, nose_fold_count=3, nose_length_ratio=0.35)
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations > 0


def test_iss04_near_flat_179deg_and_body_label_disguised_slit_rejected() -> None:
    """179.0/179.4 deg T-junctions and label='body' disguised slits must fail flat-foldability audit."""
    for ang in (179.0, 179.4):
        t_steps = [
            FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=ang, mountain=True),
            FoldStep(step_index=1, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=ang, mountain=True),
        ]
        res_t = validate_crease_pattern_physics(t_steps, nose_fold_count=3, nose_length_ratio=0.35)
        assert res_t.flat_foldable_ok is False, f"angle={ang} deg T-junction slipped through"
        assert res_t.maekawa_violations > 0

        slit_steps = [
            FoldStep(step_index=0, crease_line=((0.20, 0.20), (0.40, 0.40)), fold_angle_deg=ang, mountain=True)
        ]
        res_s = validate_crease_pattern_physics(slit_steps, nose_fold_count=3, nose_length_ratio=0.35)
        assert res_s.flat_foldable_ok is False, f"angle={ang} deg isolated slit slipped through"
        assert res_s.maekawa_violations > 0

    body_disguised = [
        FoldStep(
            step_index=0,
            crease_line=((0.15, 0.15), (0.30, 0.30)),
            fold_angle_deg=180.0,
            mountain=True,
            label="body",
        )
    ]
    res_body = validate_crease_pattern_physics(body_disguised, nose_fold_count=3, nose_length_ratio=0.35)
    assert res_body.flat_foldable_ok is False
    assert res_body.maekawa_violations > 0


def test_iss04_justin_bern_hayes_condition1_20mm_off_sample_and_condition2_interleaved_hinges() -> None:
    """Continuous 2D clipping catches 20mm face piercing at t in [0.25, 0.45]; Cond. 2 catches A(0)-B(2) vs C(1)-D(3)."""
    n_up = (0.0, 1.0, 0.0)
    poly_ab = [(0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.04, 0.0, 0.10), (0.0, 0.0, 0.10)]
    ha, hb = (0.0, 0.0, 0.0), (0.0, 0.0, 0.10)

    # Condition 1: 20 mm wide intermediate face C spanning z in [0.025, 0.045] (t in [0.25, 0.45]),
    # strictly between old discrete sample points t=0.2 and t=0.5.
    poly_c = [(-0.02, 0.0, 0.025), (0.02, 0.0, 0.025), (0.02, 0.0, 0.045), (-0.02, 0.0, 0.045)]
    pat1 = CreasePattern(
        key="iss04-cond1",
        label="iss04-cond1",
        faces=[
            Face(fid=1, poly3d=poly_ab, group="a", links=[CreaseLink("h1", ha, hb, 2)]),
            Face(fid=2, poly3d=poly_ab, group="b", links=[CreaseLink("h1", ha, hb, 1)]),
            Face(fid=3, poly3d=poly_c, group="c", links=[]),
        ],
        nodes=[],
        creases=[],
    )
    ff1 = [
        FoldedFace(fid=1, poly3d=poly_ab, normal=n_up, front=n_up, level=0, group="a", role="a", parent=None, centroid3d=(0.02, 0.0, 0.05), area_m2=4.0e-3),
        FoldedFace(fid=2, poly3d=poly_ab, normal=n_up, front=n_up, level=2, group="b", role="b", parent=None, centroid3d=(0.02, 0.0, 0.05), area_m2=4.0e-3),
        FoldedFace(fid=3, poly3d=poly_c, normal=n_up, front=n_up, level=1, group="c", role="c", parent=None, centroid3d=(0.0, 0.0, 0.035), area_m2=8.0e-4),
    ]
    lay1 = LayerAssignment(index={1: 0, 3: 1, 2: 2}, reference={1: n_up, 2: n_up, 3: n_up}, max_layers=3)
    hits1 = detect_hinge_layer_penetrations(pat1, ff1, lay1)
    assert len(hits1) == 1
    assert hits1[0]["type"] == "hinge_layer_penetration"
    assert hits1[0]["pierced_face"] == 3

    # Condition 2: collinear same-side interleaved hinges A(0)-B(2) and C(1)-D(3)
    pat2 = CreasePattern(
        key="iss04-cond2",
        label="iss04-cond2",
        faces=[
            Face(fid=1, poly3d=poly_ab, group="a", links=[CreaseLink("h1", ha, hb, 2)]),
            Face(fid=2, poly3d=poly_ab, group="b", links=[CreaseLink("h1", ha, hb, 1)]),
            Face(fid=3, poly3d=poly_ab, group="c", links=[CreaseLink("h2", ha, hb, 4)]),
            Face(fid=4, poly3d=poly_ab, group="d", links=[CreaseLink("h2", ha, hb, 3)]),
        ],
        nodes=[],
        creases=[],
    )
    ff2 = [
        FoldedFace(fid=1, poly3d=poly_ab, normal=n_up, front=n_up, level=0, group="a", role="a", parent=None, centroid3d=(0.02, 0.0, 0.05), area_m2=4.0e-3),
        FoldedFace(fid=2, poly3d=poly_ab, normal=n_up, front=n_up, level=2, group="b", role="b", parent=None, centroid3d=(0.02, 0.0, 0.05), area_m2=4.0e-3),
        FoldedFace(fid=3, poly3d=poly_ab, normal=n_up, front=n_up, level=1, group="c", role="c", parent=None, centroid3d=(0.02, 0.0, 0.05), area_m2=4.0e-3),
        FoldedFace(fid=4, poly3d=poly_ab, normal=n_up, front=n_up, level=3, group="d", role="d", parent=None, centroid3d=(0.02, 0.0, 0.05), area_m2=4.0e-3),
    ]
    lay2 = LayerAssignment(index={1: 0, 3: 1, 2: 2, 4: 3}, reference={1: n_up, 2: n_up, 3: n_up, 4: n_up}, max_layers=4)
    hits2 = detect_hinge_layer_penetrations(pat2, ff2, lay2)
    assert any(h["type"] == "hinge_crossing_penetration" for h in hits2)

    # Non-interleaved (nested) hinges A(0)-B(3) and C(1)-D(2) on same side must NOT trigger Condition 2
    lay2_ok = LayerAssignment(index={1: 0, 3: 1, 4: 2, 2: 3}, reference={1: n_up, 2: n_up, 3: n_up, 4: n_up}, max_layers=4)
    assert detect_hinge_layer_penetrations(pat2, ff2, lay2_ok) == []


def test_iss04_healthy_fc3_fc4_fc5_have_zero_false_positives() -> None:
    """Healthy fc=3, 4, 5 aircraft (including default) must pass flat-foldability and hinge checks cleanly."""
    adapter = OrigamiAdapter()
    configs = [
        ("default_fc4", ParametricOrigamiConfig()),
        ("fc3_kdr008", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3), keel=ParametricKeelSpec(keel_depth_ratio=0.08))),
        ("fc4_kdr014", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35), keel=ParametricKeelSpec(keel_depth_ratio=0.14))),
        ("fc5_kdr014", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35), keel=ParametricKeelSpec(keel_depth_ratio=0.14))),
    ]
    for cid, cfg in configs:
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        assert cand.geometry is not None
        assert cand.geometry.flat_foldable_ok is True
        assert cand.metadata["tier0_valid"] is True, f"{cid} failed: {cand.metadata['tier0_reasons']}"
        folded = getattr(cand, "_folded_cache")[1]
        assert detect_hinge_layer_penetrations(folded.pattern, folded.faces, folded.layers) == []
