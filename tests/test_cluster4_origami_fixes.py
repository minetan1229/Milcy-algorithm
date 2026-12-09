"""Regression tests for Cluster 4 origami geometry, printable A4, and compiler fixes."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    _clip_uv_segment,
    validate_crease_pattern_physics,
)
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
from milcy.origami.genome import FoldStep
from milcy.origami.geometry_utils import area_weighted_centroid_3d
from milcy.origami.kernel_25d import compile_macro_origami, make_reflection_matrix, matvec3
from milcy.origami.layout import _clamp, compute_origami_layout_params
from tools._crease_style import build_dynamic_badge_map, resolve_step_crease_style
from tools.generate_printable_a4 import (
    _extract_unfolded_nose_uv_segments,
    render_a4_printable_sheet,
)


def test_area_weighted_centroid_3d_nonconvex_cyclic_invariance() -> None:
    """Newell-based area_weighted_centroid_3d must be invariant under cyclic shifts on non-convex polygons."""
    # Concave chevron polygon tilted in 3D (y = 0.2*x - 0.1*z)
    poly_2d = [(0.0, 0.0), (2.0, 0.0), (1.0, 1.0), (2.0, 2.0), (0.0, 2.0), (0.4, 1.0)]
    poly_3d = [(x, 0.2 * x - 0.1 * z, z) for x, z in poly_2d]

    ref_c, ref_a = area_weighted_centroid_3d(poly_3d)
    assert ref_a > 0.0

    for shift in range(1, len(poly_3d)):
        rotated = poly_3d[shift:] + poly_3d[:shift]
        c, a = area_weighted_centroid_3d(rotated)
        assert math.isclose(a, ref_a, rel_tol=1e-12, abs_tol=1e-12)
        for idx in range(3):
            assert math.isclose(c[idx], ref_c[idx], rel_tol=1e-12, abs_tol=1e-12)


def test_layout_clamp_rejects_nan_inf_and_tier0_rejects_nonfinite() -> None:
    """layout._clamp must raise ValueError on NaN/Inf, and validate_tier0 must reject non-finite fields."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _clamp(bad, 0.0, 1.0)

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="c4-finite-base", include_macro=False)
    assert validate_tier0(cand)[0] is True

    bad_cfg_cand = replace(
        cand,
        config=replace(cand.config, wing=replace(cand.config.wing, dihedral_deg=float("nan"))),
    )
    ok_cfg, reasons_cfg = validate_tier0(bad_cfg_cand)
    assert ok_cfg is False
    assert any("dihedral_deg" in r for r in reasons_cfg)

    bad_geom_cand = replace(
        cand,
        geometry=replace(cand.geometry, aspect_ratio=float("inf")),  # type: ignore[arg-type]
    )
    ok_geom, reasons_geom = validate_tier0(bad_geom_cand)
    assert ok_geom is False
    assert any("aspect_ratio" in r for r in reasons_geom)


def test_compiler_no_triple_maekawa_count_and_replay_error_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """validate_crease_pattern_physics must not triple-count vertices and must record 2.5D replay failures."""
    bad_steps = [
        FoldStep(step_index=1, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="f1"),
        FoldStep(step_index=2, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="f2"),
        FoldStep(step_index=3, crease_line=((0.2, 0.2), (0.8, 0.8)), fold_angle_deg=180.0, mountain=True, label="f3"),
    ]
    res = validate_crease_pattern_physics(bad_steps, paper_gsm=80.0, nose_fold_count=3)
    assert res.flat_foldable_ok is False
    center_msgs = [r for r in res.reasons if "(105.0mm, 148.5mm)" in r]
    # Before fix, center vertex was reported 3 times; now at most twice (raw + replayed), never triple.
    assert len(center_msgs) <= 2

    import milcy.origami.kernel_25d as k25

    def _boom(*args, **kwargs):
        raise RuntimeError("injected-replay-failure")

    monkeypatch.setattr(k25.Sequential2DOrigamiKernel, "clip_polygon", _boom)
    res_err = validate_crease_pattern_physics(bad_steps, paper_gsm=80.0, nose_fold_count=3)
    assert res_err.flat_foldable_ok is False
    assert any("injected-replay-failure" in r for r in res_err.reasons)


def test_compiler_fc6_liang_barsky_preserves_crease_direction() -> None:
    """fc=6 nose_tuck clipping must preserve exact segment direction vector via Liang-Barsky."""
    p0_c, p1_c = _clip_uv_segment((0.16318664, 1.00564308), (0.13854680, 0.99563566))
    ang_raw = math.degrees(math.atan2(0.99563566 - 1.00564308, 0.13854680 - 0.16318664))
    ang_clp = math.degrees(math.atan2(p1_c[1] - p0_c[1], p1_c[0] - p0_c[0]))
    assert abs(((ang_raw - ang_clp + 180.0) % 360.0) - 180.0) < 1e-6

    # End-to-end check on an fc=6 config whose pre-clip point exceeds v=1.0
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, taper_ratio=0.80, nose_length_ratio=0.22, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=0.50),
    )
    p = compute_origami_layout_params(cfg)
    steps = ParametricOrigamiCompiler().compile_steps(cfg)
    tuck_l = next(s for s in steps if s.label == "nose_tuck_l")

    m_crn = make_reflection_matrix(
        p.crease_l[0],
        (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
        SHEET_WIDTH_M,
        SHEET_LENGTH_M,
    )
    c_du, c_dv = p.collar_l[1][0] - p.collar_l[0][0], p.collar_l[1][1] - p.collar_l[0][1]
    b6 = (p.keel_offset_u - 0.02, p.eff_nose_v + 0.50 * (p.tip_v - p.eff_nose_v))
    raw0 = matvec3(m_crn, (b6[0], b6[1], 1.0))[:2]
    raw1 = matvec3(m_crn, (b6[0] - 0.02 * c_du, b6[1] - 0.02 * c_dv, 1.0))[:2]
    ang_unclipped = math.degrees(math.atan2((raw1[1] - raw0[1]) * SHEET_LENGTH_M, (raw1[0] - raw0[0]) * SHEET_WIDTH_M))
    ang_compiled = math.degrees(
        math.atan2(
            (tuck_l.crease_line[1][1] - tuck_l.crease_line[0][1]) * SHEET_LENGTH_M,
            (tuck_l.crease_line[1][0] - tuck_l.crease_line[0][0]) * SHEET_WIDTH_M,
        )
    )
    assert abs(((ang_unclipped - ang_compiled + 180.0) % 360.0) - 180.0) < 1e-4


def test_genome_asymmetric_keel_preserves_a4_area() -> None:
    """Asymmetric keel (crease_offset_u != 0.50) with asymmetric elevons must conserve A4 sheet area."""
    adapter = OrigamiAdapter()
    a4_area = SHEET_WIDTH_M * SHEET_LENGTH_M
    for u_off in (0.48, 0.5197):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=u_off),
            wing=ParametricWingSpec(
                wingspan_ratio=0.70,
                dihedral_deg=4.0,
                elevon_left_deg=-0.73,
                elevon_right_deg=7.42,
                has_winglet=True,
            ),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"c4-area-{u_off:.4f}", include_macro=False)
        folded = cand._folded_cache[1]  # type: ignore[attr-defined]
        assert abs(folded.total_area_m2 - a4_area) / a4_area < 1.0e-4


def test_crease_style_gusset_preserves_mv_and_badge_1to1() -> None:
    """_crease_style must preserve gusset M/V polarity and align badge numbering 1-to-1 with Page 2."""
    badges = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩", "(11)"]
    for el_deg, expected_loc in ((-10.0, "胴体キール後端ガセット折り"), (6.0, "ウィングレット後端ガセット折り")):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0),
            wing=ParametricWingSpec(elevon_left_deg=el_deg, elevon_right_deg=el_deg, has_winglet=True, winglet_angle_deg=60.0),
        )
        macros, fsteps = compile_macro_origami(cfg)
        bmap = build_dynamic_badge_map(fsteps)
        g_macro = next(m for m in macros if m.name == "elevon_gusset_fold")
        assert expected_loc in g_macro.desc
        assert bmap["elevon_gusset"] == badges[g_macro.step_index - 1]

        for st in fsteps:
            if "gusset" in st.label:
                is_mtn, badge, _ = resolve_step_crease_style(st.label, st.mountain, cfg.wing, badge_map=bmap)
                assert is_mtn == bool(st.mountain)
                assert badge == bmap["elevon_gusset"]


def test_printable_a4_unfolded_nose_segments_not_extended(tmp_path: Path) -> None:
    """Multi-stage nose creases must inverse-map to flat A4 UV without extending across wing/collar."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, taper_ratio=0.70, nose_length_ratio=0.35, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.80, dihedral_deg=4.0, elevon_left_deg=1.0, elevon_right_deg=1.0, has_winglet=True),
    )
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="c4-a4-unfold")
    nose_uv = _extract_unfolded_nose_uv_segments(cand)
    assert "nose_lock_l" in nose_uv and len(nose_uv["nose_lock_l"]) >= 1
    assert "nose_reinforce_l" in nose_uv and len(nose_uv["nose_reinforce_l"]) >= 1
    assert "nose_tuck_l" in nose_uv and len(nose_uv["nose_tuck_l"]) >= 1

    # nose_lock_l must stay in the upper nose region (v > 0.85), never extending horizontally to u=0.0 at v=0.92
    for p0, p1 in nose_uv["nose_lock_l"]:
        assert min(p0[0], p1[0]) > 0.25
        assert min(p0[1], p1[1]) > 0.85

    out_png = tmp_path / "test_sheet.png"
    render_a4_printable_sheet(cand.to_dict(), out_png, include_manual_page=True, dpi=72)
    assert out_png.exists()
    assert (tmp_path / "test_sheet_max_fullsize.png").exists()
    assert (tmp_path / "test_sheet_manual.png").exists()
