"""Regression tests for ISS-104: cap elevon curl-slit gap at 7.0mm and honestly report elevon_slit_gap_mm."""

from __future__ import annotations

from dataclasses import replace

from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity, validate_tier0
from milcy.origami.genome import fold_genome


def test_iss104_extreme_elevon_slit_15deg_hard_rejected_at_tier0() -> None:
    """15 deg elevon (12.405mm 3D tear) must no longer bypass check_uncut_continuity or Tier 0."""
    adapter = OrigamiAdapter()
    base = ParametricOrigamiConfig()
    cfg15 = replace(
        base,
        nose=replace(base.nose, fold_count=3),
        wing=replace(base.wing, elevon_left_deg=-15.0, elevon_right_deg=-15.0, has_winglet=True),
    )
    cand = adapter.compile_candidate(cfg15, candidate_id="el-neg15", include_macro=False)
    ok, _ = validate_tier0(cand)
    assert not ok
    assert cand.metadata["elevon_slit_gap_mm"] > 12.0

    geom = fold_genome(cand.raw_genome, paper_gsm=cfg15.paper_gsm)
    ok_cont, worst_gap, viols = check_uncut_continuity(geom.pattern, allow_elevon_slit=True)
    assert not ok_cont
    assert worst_gap * 1000.0 > 12.0
    assert len(viols) >= 2


def test_iss104_small_angle_elevon_passes_and_records_honest_slit_gap_mm() -> None:
    """Small elevon deflections (2 deg, 8 deg <= 7.0mm curl cap) pass Tier 0 and record honest elevon_slit_gap_mm."""
    adapter = OrigamiAdapter()
    for el, expected_lo, expected_hi in ((0.0, 0.0, 0.01), (2.0, 1.5, 1.8), (6.0, 4.8, 5.2)):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(elevon_left_deg=el, elevon_right_deg=el, has_winglet=True)
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"el-{el}", include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert ok, f"elevon={el} should pass Tier 0: {reasons}"
        gap_mm = cand.metadata["elevon_slit_gap_mm"]
        assert expected_lo <= gap_mm <= expected_hi, f"elevon={el}: unexpected elevon_slit_gap_mm={gap_mm}"
