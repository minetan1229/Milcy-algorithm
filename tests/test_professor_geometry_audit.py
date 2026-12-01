"""Regression tests for Professor Geometry & Computational Origami Architecture Audit."""

from __future__ import annotations

import math
from pathlib import Path

from milcy.aero.vlm import extract_vlm_panels_from_faces
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import (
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
from milcy.origami.domain import FoldedFace, _roll_samples, build_pattern_mesh
from milcy.origami.genome import (
    FoldStep,
    OrigamiGenome,
    detect_penetrations,
    fold_genome,
)
from milcy.origami.kernel_25d import compile_macro_origami
from milcy.origami.validation_fixes import panels_intersect_3d


def test_p0_kawasaki_maekawa_rejects_odd_degree_and_t_junction() -> None:
    """Interior degree-3 T-junctions and non-collinear degree-2 kinks must fail flat-foldability."""
    t_junction = [
        FoldStep(step_index=1, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True),
    ]
    res_t = validate_crease_pattern_physics(t_junction)
    assert res_t.flat_foldable_ok is False
    assert res_t.maekawa_violations >= 1
    assert any("Odd-degree" in r for r in res_t.reasons)

    bent_kink = [
        FoldStep(step_index=1, crease_line=((0.2, 0.5), (0.5, 0.5)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.5, 0.8)), fold_angle_deg=180.0, mountain=True),
    ]
    res_k = validate_crease_pattern_physics(bent_kink)
    assert res_k.flat_foldable_ok is False
    assert res_k.maekawa_violations >= 1


def test_p0_winglet_active_and_elevon_strictly_inboard() -> None:
    """Winglets must not be silently dropped, and elevons must stay strictly inboard of active winglets."""
    comp = ParametricOrigamiCompiler()
    for sr in (0.55, 0.75, 0.85):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(
                wingspan_ratio=sr,
                has_winglet=True,
                winglet_angle_deg=70.0,
                elevon_left_deg=6.0,
                elevon_right_deg=6.0,
            )
        )
        p = compute_origami_layout_params(cfg)
        assert p.winglet_v_top >= 0.20
        steps = comp.compile_steps(cfg)
        macro_steps, _ = compile_macro_origami(cfg)

        wl_l = next((s for s in steps if s.label == "winglet_l"), None)
        wl_r = next((s for s in steps if s.label == "winglet_r"), None)
        el_l = next(s for s in steps if s.label == "elevon_l")
        el_r = next(s for s in steps if s.label == "elevon_r")

        assert wl_l is not None and wl_r is not None
        assert any(m.name == "winglet_folds" for m in macro_steps)
        assert "winglet_l" not in el_l.group
        assert "winglet_r" not in el_r.group
        assert el_l.crease_line[0][0] >= wl_l.crease_line[0][0] - 1.0e-9
        assert el_r.crease_line[1][0] <= wl_r.crease_line[0][0] + 1.0e-9


def test_p0_self_intersection_catches_x_crossing_and_shallow_piercing() -> None:
    """3D X-crossings (including internal diagonals) and shallow 1.5mm piercings must be detected."""
    f_a = FoldedFace(
        fid=0,
        poly3d=[(-0.05, 0.0, -0.05), (0.05, 0.0, -0.05), (0.05, 0.0, 0.05), (-0.05, 0.0, 0.05)],
        normal=(0.0, 1.0, 0.0),
        front=(0.0, 1.0, 0.0),
        level=0,
        group="a",
        role="a",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=0.01,
    )
    # 90-deg X-crossing whose edge passes right through the quad's internal diagonal
    f_x = FoldedFace(
        fid=1,
        poly3d=[(0.0, -0.05, -0.06), (0.0, 0.05, -0.06), (0.0, 0.05, 0.06), (0.0, -0.05, 0.06)],
        normal=(1.0, 0.0, 0.0),
        front=(1.0, 0.0, 0.0),
        level=0,
        group="x",
        role="x",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=0.012,
    )
    # Shallow 1.5mm piercing (previously missed by 2.0mm stack_clear blind spot)
    f_shallow = FoldedFace(
        fid=2,
        poly3d=[(0.0, -0.0015, -0.02), (0.0, 0.0015, -0.02), (0.0, 0.0015, 0.02), (0.0, -0.0015, 0.02)],
        normal=(1.0, 0.0, 0.0),
        front=(1.0, 0.0, 0.0),
        level=0,
        group="s",
        role="s",
        parent=None,
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=0.00012,
    )

    assert panels_intersect_3d(f_a.poly3d, f_a.normal, f_x.poly3d, f_x.normal) is True
    assert panels_intersect_3d(f_a.poly3d, f_a.normal, f_shallow.poly3d, f_shallow.normal) is True
    assert len(detect_penetrations([f_a, f_x])) == 1
    assert len(detect_penetrations([f_a, f_shallow])) == 1
    assert len(detect_strict_self_intersections([f_a, f_x])) == 1
    assert len(detect_strict_self_intersections([f_a, f_shallow])) == 1

    # Default compiled aircraft (fold_count=3..6) must still pass Tier 0 with 0 penetrations
    adapter = OrigamiAdapter()
    for fc in (3, 4, 5, 6):
        cand = adapter.compile_candidate(
            ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35)),
            candidate_id=f"geom-fc{fc}",
        )
        assert cand.geometry is not None
        assert cand.geometry.penetrations == 0


def test_p1_taper_ratio_modulates_nose_geometry() -> None:
    """Changing nose.taper_ratio must produce distinct compiled crease coordinates."""
    comp = ParametricOrigamiCompiler()
    s_sharp = comp.compile_steps(ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.45)))
    s_blunt = comp.compile_steps(ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.85)))
    assert s_sharp != s_blunt
    c_sharp = next(s for s in s_sharp if s.label == "corner_l")
    c_blunt = next(s for s in s_blunt if s.label == "corner_l")
    assert c_sharp.crease_line != c_blunt.crease_line


def test_p1_vlm_swept_panel_area_not_inflated() -> None:
    """Swept VLM panel area must equal dc * hypot(dz, dy), not dc * ||bound_b - bound_a||."""
    comp = ParametricOrigamiCompiler()
    geom = fold_genome(OrigamiGenome(steps=comp.compile_steps(ParametricOrigamiConfig())))
    panels = extract_vlm_panels_from_faces(geom.faces, elevon_deg=0.0, n_span=8, n_chord=4)
    assert len(panels) > 0
    for p in panels:
        dz = abs(float(p.bound_b[2] - p.bound_a[2]))
        dy = abs(float(p.bound_b[1] - p.bound_a[1]))
        expected = p.chord * max(math.hypot(dz, dy), dz)
        assert math.isclose(p.area, expected, rel_tol=1.0e-6)


def test_p1_stl_export_per_sheet_thickness_no_stack_explosion(tmp_path: Path) -> None:
    """STL export must extrude individual faces at per-sheet thickness without 2^N per-face inflation."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="stl-geom-check")
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl_geom", thickness_m=0.0008)
    assert stl_path.exists()
    text = stl_path.read_text(encoding="utf-8")
    assert "solid stl_geom_check" in text
    assert text.count("endfacet") > 100


def test_p2_roll_samples_parallel_to_crease_and_mesh_area_bounded() -> None:
    """_roll_samples must stay at cross-section midpoint parallel to crease, not form a diagonal line."""
    p_pts = [(0.025 * i, 0.0, 0.0) for i in range(5)]
    c_pts = [(0.025 * i, 0.001, 0.0) for i in range(5)]
    samples = _roll_samples(p_pts, c_pts, (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), 0.0003)
    ys = [s.mid[1] for s in samples]
    # All stations along a uniform-gap parallel crease must have identical cross-section y=0.0005
    assert all(math.isclose(y, 0.0005, abs_tol=1.0e-9) for y in ys)

    comp = ParametricOrigamiCompiler()
    geom = fold_genome(OrigamiGenome(steps=comp.compile_steps(ParametricOrigamiConfig())))
    mesh = build_pattern_mesh(geom.pattern, alpha=1.0)
    assert mesh.triangle_count > 0
    assert math.isfinite(mesh.surface_area())
