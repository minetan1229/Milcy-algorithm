"""Regression tests for ISS-202: true vertical (x,y) keel_layers, max_grip_layers gate, and eff_nose_v thickness bound."""

from __future__ import annotations

from dataclasses import replace

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.genome import GripThresholds, evaluate_grip, fold_genome


def test_iss202_evaluate_grip_counts_true_vertical_xy_layers_not_28() -> None:
    """Horizontal wing faces must not inflate grip_layers to 28; true vertical (x,y) plies are 8 (fc=3) and 16 (fc=4..6)."""
    adapter = OrigamiAdapter()
    expected = {3: 8, 4: 16, 5: 16, 6: 16}
    for fc, exp_layers in expected.items():
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc), paper_gsm=100.0)
        cand = adapter.compile_candidate(cfg, candidate_id=f"fc{fc}", include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert ok, f"fc={fc} at 100gsm should pass Tier 0: {reasons}"
        assert cand.geometry is not None
        assert cand.geometry.keel_layers == exp_layers
        folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
        grip = evaluate_grip(folded)
        assert grip.grip_layers == exp_layers


def test_iss202_220gsm_6fold_glitch3_rejected_by_actual_eff_nose_v_length() -> None:
    """CHAOS GLITCH #3: 220gsm 6-fold with nose_length_ratio=0.55 must fail thickness_limit_ok & Tier 0."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.55, taper_ratio=0.40),
        paper_gsm=220.0,
    )
    cand = adapter.compile_candidate(cfg, candidate_id="glitch3-220gsm", include_macro=False)
    assert cand.geometry is not None
    assert cand.geometry.thickness_limit_ok is False
    ok, reasons = validate_tier0(cand)
    assert not ok
    assert any("thickness" in r.lower() or "gallivan" in r.lower() for r in reasons)


def test_iss202_tier0_max_grip_layers_upper_bound_gate() -> None:
    """validate_tier0 must enforce max_grip_layers upper bound when exceeded."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="upper-gate", include_macro=False)
    assert cand.geometry is not None
    bad_cand = replace(cand, geometry=replace(cand.geometry, keel_layers=24))
    ok, reasons = validate_tier0(bad_cand, thresholds=GripThresholds(max_grip_layers=20))
    assert not ok
    assert any("max allowable" in r for r in reasons)
