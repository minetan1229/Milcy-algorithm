"""Regression tests for ISS-502: uncut continuous elevon geometry and removal of _ELEVON_SLIT_PAIRS bypass."""

from __future__ import annotations

import copy

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    check_uncut_continuity,
    extract_airframe_geometry,
    validate_tier0,
)
from milcy.origami.genome import adjacent_panel_pairs, fold_genome
from tools.generate_printable_a4 import build_folding_instructions


@pytest.mark.parametrize("has_winglet", [False, True])
@pytest.mark.parametrize("elev_deg", [-4.0, 0.0, 3.0, 8.0, 15.0])
def test_uncut_elevon_strict_continuity_zero_tear(has_winglet: bool, elev_deg: float) -> None:
    """All valid elevon angles with/without winglets must satisfy strict uncut continuity (< 0.1 mm gap)."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35),
        wing=ParametricWingSpec(
            has_winglet=has_winglet,
            elevon_left_deg=elev_deg,
            elevon_right_deg=elev_deg,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss502-wl{int(has_winglet)}-el{elev_deg}")
    ok_t0, reasons = validate_tier0(cand)
    if abs(elev_deg) <= 8.0:
        assert ok_t0 is True, f"has_winglet={has_winglet}, elev={elev_deg} failed Tier 0: {reasons}"
    else:
        assert ok_t0 is False, f"Excessive elev={elev_deg} must be rejected by ISS-602 edge-strain gate"
    assert cand.raw_genome is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
    adj = adjacent_panel_pairs(folded.pattern)

    ok_strict, worst_strict, viols = check_uncut_continuity(
        folded.pattern, adjacency=adj, allow_elevon_slit=False
    )
    assert ok_strict is True, f"strict continuity failed: {viols}"
    assert worst_strict < 1.0e-4, f"expected < 0.1 mm gap, got {worst_strict * 1000.0:.3f} mm"


@pytest.mark.parametrize("tear_m", [0.005, 50.0])
def test_artificial_elevon_body_tear_always_rejected_no_whitelist_bypass(tear_m: float) -> None:
    """CHAOS-7: Separating elevon_l from body_l by 5 mm or 50 m must fail both check_uncut_continuity and Tier 0."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=8.0, elevon_right_deg=8.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss502-tear-{tear_m}")
    assert cand.raw_genome is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
    adj = adjacent_panel_pairs(folded.pattern)

    torn = copy.deepcopy(folded)
    for f in torn.pattern.faces:
        if f.group == "elevon_l":
            f.poly3d = [(p[0], p[1] + tear_m, p[2]) for p in f.poly3d]
    for f in torn.faces:
        if f.group == "elevon_l":
            f.poly3d = [(p[0], p[1] + tear_m, p[2]) for p in f.poly3d]

    # Neither default nor allow_elevon_slit=True may bypass the tear
    ok_def, gap_def, viols_def = check_uncut_continuity(torn.pattern, adjacency=adj)
    assert ok_def is False
    assert gap_def >= tear_m * 0.9
    assert len(viols_def) > 0

    ok_flag, gap_flag, _ = check_uncut_continuity(torn.pattern, adjacency=adj, allow_elevon_slit=True)
    assert ok_flag is False
    assert gap_flag >= tear_m * 0.9

    geom_torn = extract_airframe_geometry(torn, step_count=cand.step_count)
    assert geom_torn.fold_valid is False
    cand_torn = copy.deepcopy(cand)
    cand_torn.geometry = geom_torn
    ok_t0, reasons = validate_tier0(cand_torn)
    assert ok_t0 is False
    assert any("Folded solid marked invalid" in r for r in reasons)


def test_continuous_elevon_preserves_pitch_and_roll_aerodynamic_authority() -> None:
    """Uncut continuous camber elevon must still produce monotonic pitch trim (cm0) and symmetric roll (cl_roll0)."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()

    c_neg = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=-4.0, elevon_right_deg=-4.0))
    )
    c_zero = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=0.0, elevon_right_deg=0.0))
    )
    c_pos = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=8.0, elevon_right_deg=8.0))
    )
    p_neg = bench.build_polar(c_neg, speed_mps=8.0)
    p_zero = bench.build_polar(c_zero, speed_mps=8.0)
    p_pos = bench.build_polar(c_pos, speed_mps=8.0)
    assert p_neg.cm0 < p_zero.cm0 < p_pos.cm0

    c_asym_l = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=8.0, elevon_right_deg=0.0))
    )
    c_asym_r = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=0.0, elevon_right_deg=8.0))
    )
    p_al = bench.build_polar(c_asym_l, speed_mps=8.0)
    p_ar = bench.build_polar(c_asym_r, speed_mps=8.0)
    assert abs(p_al.cl_roll0) > 1.0e-4
    assert abs(p_al.cl_roll0 + p_ar.cl_roll0) < 1.0e-4


def test_printable_a4_elevon_instruction_matches_uncut_continuous_camber() -> None:
    """Printable A4 template instructions and crease lines must match the uncut continuous camber 1-to-1."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=6.0, elevon_right_deg=6.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iss502-a4")
    assert cand.raw_genome is not None
    wl_l = next(s for s in cand.raw_genome.steps if s.label == "winglet_l")
    el_l = next(s for s in cand.raw_genome.steps if s.label == "elevon_l")
    assert el_l.crease_line[0][0] > wl_l.crease_line[0][0]

    instr_macro = build_folding_instructions({
        "config": cfg.to_dict(),
        "geometry": {"keel_height_m": 0.014},
        "metadata": {"macro_steps": cand.metadata["macro_steps"]},
    })
    elev_macro = [row for row in instr_macro if "エレボン" in row["title"]]
    assert len(elev_macro) == 1
    assert "指先で" in elev_macro[0]["desc"]

    instr_fallback = build_folding_instructions({
        "config": cfg.to_dict(),
        "geometry": {"keel_height_m": 0.014},
        "metadata": {},
    })
    elev_fb = [row for row in instr_fallback if "エレボン" in row["title"]]
    assert len(elev_fb) == 1
    assert "ハサミは使わず" in elev_fb[0]["desc"]
    assert "反り0mmで連続" in elev_fb[0]["desc"]
