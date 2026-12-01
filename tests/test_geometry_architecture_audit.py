"""Regression tests pinning all P0/P1/P2 geometry architecture audit fixes."""

from __future__ import annotations

import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from milcy.aero.vlm import extract_vlm_panels_from_faces
from milcy.cfd.stl_export import export_candidate_to_stl, folded_nose_thickness_m
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, detect_strict_self_intersections
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    compute_origami_layout_params,
    validate_crease_pattern_physics,
)
from milcy.origami.domain import (
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    Crease,
    compile_creases,
)
from milcy.origami.genome import (
    FoldStep,
    OrigamiGenome,
    mutate_genome,
)
from milcy.origami.kernel_25d import Sequential2DOrigamiKernel


def test_p0_keel_below_wing_and_positive_dihedral() -> None:
    """Keel must hang below the wing root (y <= 0) and positive dihedral must raise wingtips (y > 0)."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35),
        wing=ParametricWingSpec(dihedral_deg=5.0, elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="geom-keel-down")
    assert cand.metadata["tier0_valid"] is True
    geom_obj = cand._folded_cache[1]
    body_ys = [pt[1] for f in geom_obj.faces if f.group in ("body_l", "body_r") for pt in f.poly3d]
    wing_ys = [pt[1] for f in geom_obj.faces if f.group in ("wing_l", "wing_r") for pt in f.poly3d]
    assert min(body_ys) < -0.008
    assert max(body_ys) <= 1.0e-5
    assert min(wing_ys) >= -1.0e-5
    assert max(wing_ys) > 0.003


def test_p0_compile_pattern_rotates_fully_contained_moving_faces() -> None:
    """Faces wholly inside the moving half-space of a subsequent crease must rigidly rotate, not tear off."""
    creases = [
        Crease(key="c1", p0=(0.3, 0.0), p1=(0.3, 1.0), angle_deg=90.0, side=1, up=True, set_group="flap"),
        Crease(key="c2", p0=(0.5, 0.0), p1=(0.5, 1.0), angle_deg=90.0, side=1, up=True, groups=("base", "flap"), set_group="left"),
    ]
    pat = compile_creases(creases)
    # Every vertex of the folded left stack must lie at y >= 0 and z >= -1e-6 (no detached flap at z = -42mm)
    for face in pat.faces:
        if face.group == "left":
            for pt in face.poly3d:
                assert pt[2] >= -1.0e-5, f"Detached face vertex at z={pt[2]}"


def test_p0_crease_links_zero_dangling_references() -> None:
    """Compiled crease patterns must keep all CreaseLink.neighbour_fid references alive."""
    adapter = OrigamiAdapter()
    for fc in (3, 4, 5, 6):
        cand = adapter.compile_candidate(
            ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35)),
            candidate_id=f"geom-links-{fc}",
        )
        pat = cand._folded_cache[1].pattern
        alive = {f.fid for f in pat.faces}
        dangling = [lk.neighbour_fid for f in pat.faces for lk in f.links if lk.neighbour_fid not in alive]
        assert dangling == []


def test_p0_strict_self_intersection_catches_coplanar_and_small_3d_piercing() -> None:
    """detect_strict_self_intersections must catch both coplanar area overlaps and sub-2mm 3D piercings."""
    # 1. Coplanar X-cross overlap (no vertex of either quad lies inside the other)
    q1 = SimpleNamespace(
        fid=1,
        group="a",
        normal=(0.0, 1.0, 0.0),
        centroid3d=(0.0, 0.0, 0.0),
        poly3d=[(-0.05, 0.0, -0.01), (0.05, 0.0, -0.01), (0.05, 0.0, 0.01), (-0.05, 0.0, 0.01)],
    )
    q2 = SimpleNamespace(
        fid=2,
        group="b",
        normal=(0.0, 1.0, 0.0),
        centroid3d=(0.0, 0.0, 0.0),
        poly3d=[(-0.01, 0.0, -0.05), (0.01, 0.0, -0.05), (0.01, 0.0, 0.05), (-0.01, 0.0, 0.05)],
    )
    hits_cop = detect_strict_self_intersections([q1, q2], adjacency=())
    assert len(hits_cop) == 1
    assert hits_cop[0]["type"] == "coplanar_overlap"

    # 2. Sub-2mm 3D piercing (+/- 1.0mm across plane, previously missed by 2.0mm stack_clear deadzone)
    p1 = SimpleNamespace(
        fid=3,
        group="c",
        normal=(0.0, 1.0, 0.0),
        centroid3d=(0.0, 0.0, 0.0),
        poly3d=[(-0.02, 0.0, -0.02), (0.02, 0.0, -0.02), (0.02, 0.0, 0.02), (-0.02, 0.0, 0.02)],
    )
    p2 = SimpleNamespace(
        fid=4,
        group="d",
        normal=(0.0, 0.0, 1.0),
        centroid3d=(0.0, 0.0, 0.0),
        poly3d=[(-0.01, -0.001, 0.0), (0.01, -0.001, 0.0), (0.01, 0.001, 0.0), (-0.01, 0.001, 0.0)],
    )
    hits_3d = detect_strict_self_intersections([p1, p2], adjacency=())
    assert len(hits_3d) == 1
    assert hits_3d[0]["type"] == "edge_piercing_face"


def test_p0_fold_count_5_contained_and_fold_count_6_active() -> None:
    """fold_count=5 must stay inside keel envelope without protruding; fold_count=6 must produce active tuck faces."""
    adapter = OrigamiAdapter()
    c5 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35)),
        candidate_id="geom-fc5",
    )
    assert c5.metadata["tier0_valid"] is True
    assert c5.geometry is not None and c5.geometry.penetrations == 0
    rf_ys = [pt[1] for f in c5._folded_cache[1].faces if "nose_rf" in f.group for pt in f.poly3d]
    assert rf_ys and max(rf_ys) <= 0.005

    c6 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.35)),
        candidate_id="geom-fc6",
    )
    assert c6.metadata["tier0_valid"] is True
    assert c6.geometry is not None and c6.geometry.penetrations == 0
    # 6th fold must physically split flap_l/r into more faces than 5th fold
    assert len(c6._folded_cache[1].faces) > len(c5._folded_cache[1].faces)


def test_p0_winglets_active_across_parameter_space() -> None:
    """Winglets must actually be generated when has_winglet=True across the design space."""
    adapter = OrigamiAdapter()
    for span_ratio in (0.55, 0.75, 0.88):
        for nose_len in (0.24, 0.35, 0.50):
            cfg = ParametricOrigamiConfig(
                nose=ParametricNoseSpec(nose_length_ratio=nose_len),
                wing=ParametricWingSpec(wingspan_ratio=span_ratio, has_winglet=True, winglet_angle_deg=45.0),
            )
            p = compute_origami_layout_params(cfg)
            assert p.winglet_v_top >= 0.28
            cand = adapter.compile_candidate(cfg, candidate_id=f"wl-{span_ratio}-{nose_len}")
            wl_faces = [f for f in cand._folded_cache[1].faces if "winglet" in f.group]
            assert len(wl_faces) >= 2


def test_p0_kawasaki_maekawa_rejects_odd_degree_vertex() -> None:
    """An interior degree-3 (T-junction) flat-fold vertex must be flagged as non-flat-foldable."""
    steps = [
        FoldStep(step_index=1, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.9, 0.5)), fold_angle_deg=180.0, mountain=True),
    ]
    res = validate_crease_pattern_physics(steps, paper_gsm=100.0, nose_fold_count=3, nose_length_ratio=0.30)
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 1


def test_p0_kernel_25d_reflection_is_metric_isometry() -> None:
    """Sequential2DOrigamiKernel reflections must preserve physical A4 edge lengths and angles."""
    kernel = Sequential2DOrigamiKernel()
    # Fold top-left corner along diagonal (0, 0.5) -> (0.5, 1.0)
    p0, p1 = (0.0, 0.5), (0.5, 1.0)
    kernel.execute_fold(p0, (p1[0] - p0[0], p1[1] - p0[1]), mountain=True)
    moved = [poly for poly in kernel.polygons if poly.z_index != 0]
    assert len(moved) == 1
    verts = moved[0].vertices
    lens_mm = sorted(
        math.hypot((verts[(i + 1) % len(verts)][0] - verts[i][0]) * SHEET_WIDTH_M * 1000.0,
                   (verts[(i + 1) % len(verts)][1] - verts[i][1]) * SHEET_LENGTH_M * 1000.0)
        for i in range(len(verts))
    )
    expected_mm = sorted([
        0.5 * SHEET_WIDTH_M * 1000.0,
        0.5 * SHEET_LENGTH_M * 1000.0,
        math.hypot(0.5 * SHEET_WIDTH_M * 1000.0, 0.5 * SHEET_LENGTH_M * 1000.0),
    ])
    for got, exp in zip(lens_mm, expected_mm):
        assert abs(got - exp) < 1.0e-6


def test_p1_vlm_swept_panel_area_matches_true_3d_area() -> None:
    """Swept VLM panel area must equal dc * hypot(dy, dz), not dc * ||bound_b - bound_a||."""
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="vlm-area")
    panels = extract_vlm_panels_from_faces(cand._folded_cache[1].faces, elevon_deg=0.0)
    assert len(panels) > 0
    vlm_sum = sum(p.area for p in panels)
    true_sum = sum(
        p.chord * max(math.hypot(float(p.bound_b[1] - p.bound_a[1]), float(p.bound_b[2] - p.bound_a[2])), abs(float(p.bound_b[2] - p.bound_a[2])))
        for p in panels
    )
    assert abs(vlm_sum - true_sum) / max(true_sum, 1.0e-9) < 1.0e-6


def test_p1_stl_export_preserves_metadata_without_bloated_prism_extrusion(tmp_path: Path) -> None:
    """STL export must record physical nose_thickness_m metadata while extruding separated layers cleanly."""
    cand = OrigamiAdapter().compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=4)),
        candidate_id="stl-clean",
    )
    stl_path, meta_path = export_candidate_to_stl(cand, tmp_path / "stl", thickness_m=0.0008)
    assert stl_path.exists() and meta_path.exists()
    import json
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["stl"]["nose_thickness_m"] == folded_nose_thickness_m(100.0, 4, min_thickness_m=0.0008)
    assert meta["stl"]["thickness_m"] == 0.0008


def test_p2_crease_line_mm_units_and_mutate_genome_mountain_sync() -> None:
    """FoldStep.to_dict must emit crease_line_mm in millimetres and mutate_genome must sync mountain sign."""
    steps = ParametricOrigamiCompiler().compile_steps(ParametricOrigamiConfig())
    mm = steps[0].to_dict()["crease_line_mm"]
    assert abs(mm[0][0] - 105.0) < 1.0e-3
    assert abs(mm[1][1] - 297.0) < 1.0e-3

    g = OrigamiGenome(
        steps=[FoldStep(step_index=1, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=2.0, mountain=True)]
    )
    rng = random.Random(123)
    flipped = False
    for _ in range(50):
        m = mutate_genome(g, rng=rng, mutation_rate=1.0, angle_sigma_deg=20.0)
        st = m.steps[0]
        assert st.mountain == (st.fold_angle_deg >= 0.0)
        if st.fold_angle_deg < 0.0:
            flipped = True
    assert flipped
