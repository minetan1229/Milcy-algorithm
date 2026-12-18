"""Regression tests for Ticket T-12 (PRA-06):
1. fc=5,6 macro order matches 3D compiler step order (before wing_folds, after body_keel_fold)
2. nose_lock_fold description does not falsely claim forward CG shift ("重心前方化")
3. One-sided zero asymmetric elevon (left=0, right!=0) emits elevon_gusset_fold macro
"""

from __future__ import annotations

import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.kernel_25d import compile_macro_origami
from tools._crease_style import build_dynamic_badge_map


@pytest.mark.parametrize("fc", [5, 6])
def test_fc56_macro_and_3d_step_order_aligned(fc: int) -> None:
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=fc, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0, has_winglet=True),
    )
    macros, steps = compile_macro_origami(cfg)
    m_names = [m.name for m in macros]
    s_labels = [str(s.label) for s in steps]

    # 3D compiler executes nose_reinforce / nose_tuck before wing_l
    assert s_labels.index("nose_reinforce_l") < s_labels.index("wing_l")
    # Human macro order must match 3D order: after body_keel_fold and before wing_folds
    assert m_names.index("body_keel_fold") < m_names.index("nose_reinforce_fold") < m_names.index("wing_folds")
    if fc == 6:
        assert s_labels.index("nose_tuck_l") < s_labels.index("wing_l")
        assert m_names.index("nose_reinforce_fold") < m_names.index("nose_tuck_fold") < m_names.index("wing_folds")

    # Page 1 dynamic badges must stay 1-to-1 with Page 2 macro step numbers
    badges = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩"]
    bmap = build_dynamic_badge_map(steps)
    m_idx = {m.name: m.step_index for m in macros}
    assert bmap["nose_reinforce"] == badges[m_idx["nose_reinforce_fold"] - 1]
    assert bmap["wing"] == badges[m_idx["wing_folds"] - 1]
    assert bmap["winglet"] == badges[m_idx["winglet_folds"] - 1]
    assert bmap["elevon"] == badges[m_idx["elevon_reflex_trim"] - 1]
    if fc == 6:
        assert bmap["nose_tuck"] == badges[m_idx["nose_tuck_fold"] - 1]


def test_nose_lock_fold_description_no_forward_cg_claim() -> None:
    cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0))
    macros, _ = compile_macro_origami(cfg)
    nose_lock = [m for m in macros if m.name == "nose_lock_fold"][0]
    assert "重心前方化" not in nose_lock.desc


@pytest.mark.parametrize(
    ("el_l", "el_r", "expected_step_label"),
    [
        (0.0, 6.0, "elevon_gusset_r"),
        (6.0, 0.0, "elevon_gusset_l"),
    ],
)
def test_asymmetric_one_sided_zero_elevon_emits_gusset_macro(
    el_l: float,
    el_r: float,
    expected_step_label: str,
) -> None:
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(elevon_left_deg=el_l, elevon_right_deg=el_r, has_winglet=True),
    )
    macros, steps = compile_macro_origami(cfg)
    s_labels = [str(s.label) for s in steps]
    assert expected_step_label in s_labels

    gusset_macros = [m for m in macros if m.name == "elevon_gusset_fold"]
    assert len(gusset_macros) == 1
    assert gusset_macros[0].angle_deg > 0.0
