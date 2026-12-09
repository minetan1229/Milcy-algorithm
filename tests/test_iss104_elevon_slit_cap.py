"""Regression tests for ISS-104 / ISS-801: strict uncut elevon (0.0mm gap) and hard rejection of synthetic slits."""

from __future__ import annotations

import copy
from dataclasses import replace

from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import (
    OrigamiAdapter,
    check_uncut_continuity,
    extract_airframe_geometry,
    validate_tier0,
)
from milcy.origami.genome import fold_genome


def test_iss104_uncut_diagonal_elevon_zero_slit_gap_across_full_range() -> None:
    """Under ISS-801 uncut diagonal elevon + 4-valent gusset, deflections in [-15, +15] deg pass Tier 0 with 0.0mm gap."""
    adapter = OrigamiAdapter()
    base = ParametricOrigamiConfig()
    for el in (-15.0, -6.0, 0.0, 2.0, 6.0, 15.0):
        cfg = replace(
            base,
            nose=replace(base.nose, fold_count=4),
            wing=ParametricWingSpec(elevon_left_deg=el, elevon_right_deg=el, has_winglet=(el >= 0.0)),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"el-{el}", include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert ok, f"elevon={el} should pass strict uncut Tier 0: {reasons}"
        assert cand.metadata["elevon_slit_gap_mm"] == 0.0

        geom = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
        ok_cont, worst_gap, viols = check_uncut_continuity(geom.pattern)
        assert ok_cont, f"elevon={el} failed default strict check_uncut_continuity: {viols}"
        assert worst_gap < 1.0e-5


def test_iss104_synthetic_elevon_slit_hard_rejected_by_default_and_tier0() -> None:
    """Any synthetic elevon tear/slit must be hard-rejected by default check_uncut_continuity (allow_elevon_slit=False) and Tier 0."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(elevon_left_deg=6.0, elevon_right_deg=6.0, has_winglet=True)
    )
    cand = adapter.compile_candidate(cfg, candidate_id="el-synth-slit", include_macro=False)
    folded = copy.deepcopy(cand._folded_cache[1])  # type: ignore[attr-defined]

    target = next(f for f in folded.pattern.faces if f.group == "elevon_l")
    tx, ty, tz = target.trans
    target.trans = (tx, ty + 0.003, tz)
    target.poly3d = [(p[0], p[1] + 0.003, p[2]) for p in target.poly3d]

    ok_cont, worst_gap, viols = check_uncut_continuity(folded.pattern)
    assert not ok_cont
    assert worst_gap >= 0.0025
    assert len(viols) >= 1

    geom_torn = extract_airframe_geometry(folded, step_count=cand.step_count)
    assert geom_torn.fold_valid is False
