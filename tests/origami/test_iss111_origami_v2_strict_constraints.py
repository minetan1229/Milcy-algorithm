"""Regression & verification tests for Issue #111: opt-in Origami v2 strict constraints (Gallivan flap length, max_layers<=20, hinge-layer penetration integration)."""

from __future__ import annotations

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0


def test_iss111_default_v1_compatibility_preserved() -> None:
    """Default OrigamiAdapter(strict_v2=False) preserves v1 HOLD-TRADEOFF behavior for standard A4 gliders."""
    adapter_v1 = OrigamiAdapter()
    assert adapter_v1.strict_v2 is False
    cand = adapter_v1.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss111-v1", include_macro=False)
    passed, reasons = validate_tier0(cand)
    assert passed, f"v1 default should pass Tier-0, got: {reasons}"
    assert cand.metadata.get("strict_v2") is False
    assert isinstance(cand.metadata.get("max_layers"), int) and cand.metadata["max_layers"] > 0


def test_iss111_strict_v2_gallivan_flap_denominator_tighter_than_v1() -> None:
    """strict_v2=True evaluates Gallivan thickness limit against per-fold flap length (~23.8 mm) rather than full nose (~93 mm)."""
    adapter_v1 = OrigamiAdapter(strict_v2=False)
    adapter_v2 = OrigamiAdapter(strict_v2=True)
    # High fold count (fc=6) on 80gsm paper: passes ~93mm full-nose denominator in v1, but fails ~16mm per-fold flap denominator in v2
    cfg_fc6 = ParametricOrigamiConfig(
        paper_gsm=80.0,
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.32, nose_ballast_g=0.0),
    )
    cand_v1 = adapter_v1.compile_candidate(cfg_fc6, candidate_id="iss111-fc6-v1", include_macro=False)
    cand_v2 = adapter_v2.compile_candidate(cfg_fc6, candidate_id="iss111-fc6-v2", include_macro=False)
    assert cand_v1.geometry is not None and cand_v2.geometry is not None
    assert cand_v2.metadata["gallivan_effective_length_m"] < cand_v1.metadata["gallivan_effective_length_m"] * 0.30
    assert cand_v2.geometry.thickness_limit_ok is False
    passed_v2, _ = validate_tier0(cand_v2, strict_v2=True)
    assert passed_v2 is False


def test_iss111_strict_v2_enforces_max_layers_le_20() -> None:
    """strict_v2=True rejects candidates whose total stack max_layers exceeds 20 even when keel_layers <= 20."""
    adapter = OrigamiAdapter(strict_v2=False)
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss111-layers", include_macro=False)
    cand.metadata["max_layers"] = 24
    passed_v1, _ = validate_tier0(cand, strict_v2=False)
    passed_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
    assert passed_v1 is True
    assert passed_v2 is False
    assert any("Max stack layers 24 > max allowable 20" in r for r in reasons_v2)


def test_iss111_strict_v2_integrates_hinge_layer_penetration_check() -> None:
    """strict_v2=True records unified detect_hinge_layer_penetrations count in candidate metadata."""
    adapter_v2 = OrigamiAdapter(strict_v2=True)
    cand = adapter_v2.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss111-hinge", include_macro=False)
    assert "hinge_penetrations" in cand.metadata
    assert isinstance(cand.metadata["hinge_penetrations"], int)
    assert cand.metadata["hinge_penetrations"] >= 0
