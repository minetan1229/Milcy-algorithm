"""Regression tests for ISS-201: aeroelastic buckling hard rejection gate and bounded root stiffness."""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def test_iss201_buckled_and_excessive_deflection_wings_hard_rejected() -> None:
    """Wings with buckled=True (tip_ratio=1.0) or tip_ratio > 0.60 must be rejected with valid=False."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()

    # 60gsm is rejected at Tier 0 (ISS-802) AND compute_aeroelastic_flex directly reports buckling (tip_ratio == 1.0)
    cfg_buck = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3),
        wing=ParametricWingSpec(wingspan_ratio=0.88, has_winglet=False),
        paper_gsm=60.0,
    )
    c_buck = adapter.compile_candidate(cfg_buck, candidate_id="buckled-60gsm", include_macro=False)
    r_buck = bench.evaluate_candidate(c_buck)
    assert not r_buck.valid
    assert r_buck.composite_score == 0.0
    p_buck = bench.build_polar(c_buck)
    tip_buck, _, _ = bench.compute_aeroelastic_flex(c_buck, p_buck, speed_mps=10.0)
    assert tip_buck == 1.0

    hf_buck = bench.evaluate_high_fidelity(c_buck)
    assert not hf_buck.valid
    assert hf_buck.composite_score == 0.0

    # 80gsm wide-span fc=3 exceeds tip_ratio > 0.60
    cfg_80 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3),
        wing=ParametricWingSpec(wingspan_ratio=0.88, has_winglet=False),
        paper_gsm=80.0,
    )
    c_80 = adapter.compile_candidate(cfg_80, candidate_id="flex-80gsm", include_macro=False)
    r_80 = bench.evaluate_candidate(c_80)
    assert not r_80.valid
    assert r_80.composite_score == 0.0
    assert c_80.metadata["vlm_polar"]["aeroelastic_tip_ratio"] > 0.60


def test_iss201_valid_default_100gsm_passes_with_continuous_penalty() -> None:
    """Default 100gsm aircraft (tip_ratio <= 0.60) remains valid with continuous stiffness_factor."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    c_def = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="def-100gsm", include_macro=False)
    r_def = bench.evaluate_candidate(c_def)
    assert r_def.valid and r_def.composite_score > 0.0
    vp = c_def.metadata["vlm_polar"]
    assert 0.0 < vp["aeroelastic_tip_ratio"] <= 0.60
    assert 0.0 < vp["stiffness_factor"] <= 1.0
