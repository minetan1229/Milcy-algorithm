"""Regression tests for ISS-506: SSOT 5-6 fold parity (compiler vs kernel_25d),
orientation-preserving Liang-Barsky UV clipping, non-coplanar cut guard & CreaseLink redistribution,
and true 1:1 printable A4 template with 3D-unfolded creases.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity
from milcy.origami.compiler import SHEET_LENGTH_M, SHEET_WIDTH_M, _clip_uv_segment
from milcy.origami.domain import Crease, compile_creases
from milcy.origami.kernel_25d import compile_macro_origami
from tools.generate_printable_a4 import (
    A4_HEIGHT_IN,
    A4_WIDTH_IN,
    extract_unfolded_crease_segments,
    render_a4_printable_sheet,
)


@pytest.mark.parametrize("fold_count", [4, 5, 6])
def test_iss506_ssot_5_6fold_coords_angles_and_order_match(fold_count: int) -> None:
    """compiler.py FoldSteps and kernel_25d.py MacroFoldSteps must agree (<0.1mm, <0.1deg, exact order)."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=fold_count, nose_length_ratio=0.45)
    )
    macros, steps = compile_macro_origami(cfg)
    macro_names = [m.name for m in macros]
    step_labels = [s.label for s in steps]

    # Exact ordering parity: nose_lock -> (nose_reinforce) -> (nose_tuck) -> wing -> elevon
    assert macro_names.index("nose_lock_fold") < macro_names.index("wing_folds") < macro_names.index("elevon_reflex_trim")
    assert step_labels.index("nose_lock_l") < step_labels.index("wing_l") < step_labels.index("elevon_l")
    if fold_count >= 5:
        assert macro_names.index("nose_lock_fold") < macro_names.index("nose_reinforce_fold") < macro_names.index("wing_folds")
        assert step_labels.index("nose_lock_l") < step_labels.index("nose_reinforce_l") < step_labels.index("wing_l")
    if fold_count >= 6:
        assert macro_names.index("nose_reinforce_fold") < macro_names.index("nose_tuck_fold") < macro_names.index("wing_folds")
        assert step_labels.index("nose_reinforce_l") < step_labels.index("nose_tuck_l") < step_labels.index("wing_l")

    # Exact coordinate & angle parity (<0.1 mm, <0.1 deg) for 5th & 6th folds
    for mname, slabel in [("nose_reinforce_fold", "nose_reinforce_l"), ("nose_tuck_fold", "nose_tuck_l")]:
        ms = [m for m in macros if m.name == mname]
        ss = [s for s in steps if s.label == slabel]
        assert bool(ms) == bool(ss)
        if ms and ss:
            mp0, mp1 = ms[0].line_p0, ms[0].line_p1
            sp0, sp1 = ss[0].crease_line
            d0_mm = math.hypot((mp0[0] - sp0[0]) * SHEET_WIDTH_M * 1000.0, (mp0[1] - sp0[1]) * SHEET_LENGTH_M * 1000.0)
            d1_mm = math.hypot((mp1[0] - sp1[0]) * SHEET_WIDTH_M * 1000.0, (mp1[1] - sp1[1]) * SHEET_LENGTH_M * 1000.0)
            assert d0_mm < 0.1 and d1_mm < 0.1
            m_ang = math.degrees(math.atan2((mp1[1] - mp0[1]) * SHEET_LENGTH_M, (mp1[0] - mp0[0]) * SHEET_WIDTH_M))
            s_ang = math.degrees(math.atan2((sp1[1] - sp0[1]) * SHEET_LENGTH_M, (sp1[0] - sp0[0]) * SHEET_WIDTH_M))
            ang_diff = abs(((m_ang - s_ang + 90.0) % 180.0) - 90.0)
            assert ang_diff < 0.1


def test_iss506_liang_barsky_uv_clip_preserves_azimuth() -> None:
    """Clipping a segment extending outside [0,1]^2 must preserve exact line azimuth."""
    p0 = (0.3, 0.8)
    p1 = (0.7, 1.4)  # exits top edge v=1.0
    c0, c1 = _clip_uv_segment(p0, p1)
    assert all(0.0 <= coord <= 1.0 for pt in (c0, c1) for coord in pt)
    orig_ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    clip_ang = math.degrees(math.atan2(c1[1] - c0[1], c1[0] - c0[0]))
    assert abs(orig_ang - clip_ang) < 1.0e-9


def test_iss506_non_coplanar_orthogonal_90deg_cut_is_detected_and_rejected() -> None:
    """Two orthogonal 90-deg folds cause a non-coplanar cut that must be flagged and rejected."""
    creases_90 = [
        Crease(key="c1", p0=(0.5, 0.0), p1=(0.5, 1.0), angle_deg=90.0, side=1, up=True),
        Crease(key="c2", p0=(0.0, 0.5), p1=(1.0, 0.5), angle_deg=90.0, side=1, up=True),
    ]
    pat = compile_creases(creases_90, alpha=1.0)
    assert pat.non_coplanar_cuts >= 1
    ok, worst_gap, viols = check_uncut_continuity(pat, allow_elevon_slit=False)
    assert ok is False
    assert any(v[0] == "non_coplanar_cut" for v in viols) or worst_gap > 0.01

    # By contrast, canonical parametric origami configs must have 0 non-coplanar cuts & valid CreaseLink fids
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss506-coplanar-ok")
    pat_ok = cand._folded_cache[1].pattern  # type: ignore[attr-defined]
    assert pat_ok.non_coplanar_cuts == 0
    valid_fids = {f.fid for f in pat_ok.faces}
    for f in pat_ok.faces:
        for lk in f.links:
            assert lk.neighbour_fid in valid_fids, f"Dangling neighbour_fid={lk.neighbour_fid} on face {f.fid}"


def test_iss506_printable_a4_is_true_1to1_and_matches_3d_unfolded_creases(tmp_path: Path) -> None:
    """Printable A4 Page 1 and full-bleed Page 1-B must render at exact 1:1 A4 size with 3D-unfolded wing creases."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss506-a4")
    pat = cand._folded_cache[1].pattern  # type: ignore[attr-defined]
    segs = extract_unfolded_crease_segments(pat, genome=cand.raw_genome)
    wing_l_segs = [s for s in segs if s[0] == "wing_l"]
    assert wing_l_segs, "Expected unfolded wing_l crease segments"
    max_wing_v = max(max(s[1][1], s[2][1]) for s in wing_l_segs)
    # Before ISS-506, _clip_segment_below_collar truncated wing_l at v=274mm (0.922); 3D reaches >288mm (>0.97)
    assert max_wing_v > 0.96, f"wing_l truncated too early: max_v={max_wing_v:.4f}"

    out_png = tmp_path / "template.png"
    dpi = 150
    render_a4_printable_sheet(cand.to_dict(), out_png, include_manual_page=False, dpi=dpi)
    full_png = tmp_path / "template_max_fullsize.png"
    assert out_png.exists() and full_png.exists()

    # Verify pixel dimensions correspond to exact 210mm x 297mm at 150 DPI
    from PIL import Image

    for p_img in (out_png, full_png):
        with Image.open(p_img) as im:
            w_px, h_px = im.size
            assert abs(w_px - round(A4_WIDTH_IN * dpi)) <= 1
            assert abs(h_px - round(A4_HEIGHT_IN * dpi)) <= 1
