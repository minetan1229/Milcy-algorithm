"""Audit T-07 regression tests: Page 1/2 gusset M/V & badge sync (EU-03) and nose clip (W-03)."""

from __future__ import annotations

import pytest

from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.compiler import compile_macro_steps
from tools._crease_style import build_dynamic_badge_map, resolve_step_crease_style
from tools.generate_printable_a4 import _clip_nose_crease_segment


def test_t07_eu03_gusset_mv_polarity_and_badge_sync() -> None:
    """EU-03: Gusset crease must keep its compiler M/V polarity and get a dedicated badge separate from elevon."""
    wing_neg = ParametricWingSpec(elevon_left_deg=-5.0, elevon_right_deg=-5.0, winglet_angle_deg=70.0)
    cfg = ParametricOrigamiConfig(wing=wing_neg)
    macro_steps, fold_steps = compile_macro_steps(cfg)

    badge_map = build_dynamic_badge_map(fold_steps)
    assert "elevon" in badge_map

    # Even if step_mountain disagrees with elevon sign, gusset polarity must NOT be overwritten
    is_mtn_true, badge_g, _ = resolve_step_crease_style("elevon_gusset_l", True, wing_neg, badge_map)
    is_mtn_false, _, _ = resolve_step_crease_style("elevon_gusset_l", False, wing_neg, badge_map)
    assert is_mtn_true is True
    assert is_mtn_false is False
    assert badge_g == badge_map["elevon"]

    # Negative symmetric elevon -> keel-side gusset description (not winglet-tip)
    g_macro = [m for m in macro_steps if m.name == "elevon_gusset_fold"][0]
    assert "キール側" in g_macro.desc
    assert "ウィングレット" not in g_macro.desc

    # Asymmetric elevon -> both L/R sides described
    cfg_asym = ParametricOrigamiConfig(
        wing=ParametricWingSpec(elevon_left_deg=5.0, elevon_right_deg=-5.0, winglet_angle_deg=70.0)
    )
    macro_asym, _ = compile_macro_steps(cfg_asym)
    g_asym = [m for m in macro_asym if m.name == "elevon_gusset_fold"][0]
    assert g_asym.fold_type == "asymmetric"
    assert "左" in g_asym.desc and "右" in g_asym.desc


def test_t07_w03_clip_nose_crease_segment_respects_endpoints_and_keel_offset() -> None:
    """W-03: _clip_nose_crease_segment must not extend short segments and must respect keel_offset_u."""
    p0, p1 = (0.20, 0.80), (0.40, 0.90)
    q0, q1 = _clip_nose_crease_segment(p0, p1, is_left=True, nose_length_ratio=0.45, keel_offset_u=0.50)
    assert q0 == pytest.approx(p0, abs=1e-9)
    assert q1 == pytest.approx(p1, abs=1e-9)

    # Off-center keel_offset_u=0.54 clips right-side segment at u_min=0.54
    r0, r1 = _clip_nose_crease_segment((0.50, 0.85), (0.80, 0.85), is_left=False, nose_length_ratio=0.45, keel_offset_u=0.54)
    assert r0[0] == pytest.approx(0.54, abs=1e-9)
    assert r1[0] == pytest.approx(0.80, abs=1e-9)
