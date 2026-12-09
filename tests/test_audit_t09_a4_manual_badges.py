"""Regression tests for T-09 (PRA-05, WLD-03): fc=5,6 fold order, asymmetric gusset, and gusset badge/polarity."""

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.kernel_25d import compile_macro_origami
from tools._crease_style import build_dynamic_badge_map, resolve_step_crease_style


def test_t09_fc56_nose_reinforce_and_tuck_precede_body_keel() -> None:
    """PRA-05/WLD-03: Nose reinforce/tuck must precede body_keel_fold and wing_folds."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6),
        wing=ParametricWingSpec(elevon_left_deg=3.0, elevon_right_deg=3.0, has_winglet=True),
    )
    macros, fsteps = compile_macro_origami(cfg)
    names = [m.name for m in macros]
    assert names.index("nose_reinforce_fold") < names.index("body_keel_fold")
    assert names.index("nose_tuck_fold") < names.index("body_keel_fold")
    assert names.index("nose_reinforce_fold") < names.index("nose_tuck_fold")

    bmap = build_dynamic_badge_map(fsteps)
    m_idx = {m.name: m.step_index for m in macros}
    assert "elevon_gusset" in bmap
    assert bmap["elevon_gusset"] != bmap["elevon"]
    expected_gusset_badge = "(11)" if m_idx["elevon_gusset_fold"] == 11 else str(m_idx["elevon_gusset_fold"])
    assert bmap["elevon_gusset"] == expected_gusset_badge


def test_t09_asymmetric_right_only_elevon_emits_gusset_macro_and_preserves_polarity() -> None:
    """PRA-05: Asymmetric left=0, right>0 must still emit elevon_gusset_fold and preserve step_mountain."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        wing=ParametricWingSpec(elevon_left_deg=0.0, elevon_right_deg=6.0, has_winglet=True),
    )
    macros, fsteps = compile_macro_origami(cfg)
    names = [m.name for m in macros]
    assert "elevon_gusset_fold" in names

    bmap = build_dynamic_badge_map(fsteps)
    assert "elevon_gusset" in bmap
    # Gusset polarity must NOT be overwritten by elevon_left_deg=0.0 or elevon_right_deg sign
    mtn_false, badge_g, _ = resolve_step_crease_style("elevon_gusset_r", False, cfg.wing, badge_map=bmap)
    assert mtn_false is False
    assert badge_g == bmap["elevon_gusset"]
    assert badge_g != bmap["elevon"]
