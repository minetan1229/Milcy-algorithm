"""Regression tests for Ticket T-11 (PRA-04): folded_nose_thickness_m() ply-count cap.

Verifies that fc=5,6 local collar/tuck folds do not erroneously double to 32/64 plies
(1 << fc) in folded_nose_thickness_m(), while preserving the Category B springback_factor=1.8
and exact 1<<fc layer counts for fc <= 4.
"""

from __future__ import annotations

import math

from milcy.origami.compiler import folded_nose_thickness_m, paper_thickness_m


def test_t11_folded_nose_thickness_caps_effective_plies_at_20_for_fc5_fc6() -> None:
    t_sheet_80 = paper_thickness_m(80.0)
    assert math.isclose(t_sheet_80, 0.0001, abs_tol=1.0e-12)

    # fc <= 4: exact 1 << fc layers with unchanged springback_factor = 1.8
    assert math.isclose(folded_nose_thickness_m(80.0, 3), 1.8 * t_sheet_80 * 8.0, abs_tol=1.0e-12)
    assert math.isclose(folded_nose_thickness_m(80.0, 4), 1.8 * t_sheet_80 * 16.0, abs_tol=1.0e-12)

    # fc = 5, 6: local collar/tuck folds cap effective stack at 20 plies (not 32 / 64)
    expected_20_ply = 1.8 * t_sheet_80 * 20.0  # 3.60 mm
    t5 = folded_nose_thickness_m(80.0, 5)
    t6 = folded_nose_thickness_m(80.0, 6)
    assert math.isclose(t5, expected_20_ply, abs_tol=1.0e-12), f"fc=5 bloated to {t5*1000:.2f} mm"
    assert math.isclose(t6, expected_20_ply, abs_tol=1.0e-12), f"fc=6 bloated to {t6*1000:.2f} mm"
    assert t5 < 0.0040 and t6 < 0.0040


def test_t11_folded_nose_thickness_monotonic_and_preserves_springback_param() -> None:
    t3 = folded_nose_thickness_m(80.0, 3)
    t4 = folded_nose_thickness_m(80.0, 4)
    t5 = folded_nose_thickness_m(80.0, 5)
    t6 = folded_nose_thickness_m(80.0, 6)
    assert t3 < t4 < t5 <= t6

    # Custom springback_factor continues to scale linearly with capped 20 plies
    t5_custom = folded_nose_thickness_m(80.0, 5, springback_factor=1.5)
    assert math.isclose(t5_custom, 1.5 * paper_thickness_m(80.0) * 20.0, abs_tol=1.0e-12)
