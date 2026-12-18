"""Regression tests for ISS-103: exact SSOT alignment between compiler.py, kernel_25d.py, and Page 1/2 badges for fc=5,6."""

from __future__ import annotations

import math
from dataclasses import replace

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
from milcy.origami.kernel_25d import compile_macro_origami
from tools._crease_style import build_dynamic_badge_map


def test_iss103_fc56_macro_and_compiler_creases_share_exact_ssot_geometry() -> None:
    """nose_reinforce and nose_tuck must have 0.0mm midpoint error and 0.0deg angle error between kernel_25d and compiler."""
    base = ParametricOrigamiConfig()
    for fc in (5, 6):
        cfg = replace(base, nose=replace(base.nose, fold_count=fc))
        macros, fsteps = compile_macro_origami(cfg)
        m_by_name = {m.name: m for m in macros}
        s_by_label = {s.label: s for s in fsteps}

        pairs = [("nose_reinforce_fold", "nose_reinforce_l")]
        if fc == 6:
            pairs.append(("nose_tuck_fold", "nose_tuck_l"))

        for m_name, s_label in pairs:
            m = m_by_name[m_name]
            s = s_by_label[s_label]
            mp_m = (0.5 * (m.line_p0[0] + m.line_p1[0]) * SHEET_WIDTH_M, 0.5 * (m.line_p0[1] + m.line_p1[1]) * SHEET_LENGTH_M)
            mp_s = (0.5 * (s.crease_line[0][0] + s.crease_line[1][0]) * SHEET_WIDTH_M, 0.5 * (s.crease_line[0][1] + s.crease_line[1][1]) * SHEET_LENGTH_M)
            assert math.hypot(mp_m[0] - mp_s[0], mp_m[1] - mp_s[1]) < 1.0e-6

            ang_m = math.degrees(math.atan2((m.line_p1[1] - m.line_p0[1]) * SHEET_LENGTH_M, (m.line_p1[0] - m.line_p0[0]) * SHEET_WIDTH_M)) % 180.0
            ang_s = math.degrees(math.atan2((s.crease_line[1][1] - s.crease_line[0][1]) * SHEET_LENGTH_M, (s.crease_line[1][0] - s.crease_line[0][0]) * SHEET_WIDTH_M)) % 180.0
            assert abs(ang_m - ang_s) < 1.0e-6


def test_iss103_page1_badges_match_page2_macro_step_numbers_1to1() -> None:
    """For fc=5 and fc=6, dynamic Page 1 badges must match Page 2 macro step_index 1-to-1."""
    badges = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩"]
    base = ParametricOrigamiConfig()
    for fc in (4, 5, 6):
        cfg = replace(base, nose=replace(base.nose, fold_count=fc))
        macros, fsteps = compile_macro_origami(cfg)
        bmap = build_dynamic_badge_map(fsteps)
        m_idx = {m.name: m.step_index for m in macros}

        assert bmap["wing"] == badges[m_idx["wing_folds"] - 1]
        assert bmap["winglet"] == badges[m_idx["winglet_folds"] - 1]
        assert bmap["elevon"] == badges[m_idx["elevon_reflex_trim"] - 1]
        if fc >= 5:
            assert bmap["nose_reinforce"] == badges[m_idx["nose_reinforce_fold"] - 1]
        if fc >= 6:
            assert bmap["nose_tuck"] == badges[m_idx["nose_tuck_fold"] - 1]
