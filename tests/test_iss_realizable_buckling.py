"""Regression tests for ISS-05: aeroelastic buckling reward-hacking closure, elastica NaN guard, and Stage 4 sync."""

from __future__ import annotations

import math
from typing import Any, List
from unittest.mock import patch

import pytest

from milcy.aero.aeroelastic import elastica_cantilever_tip, orthotropic_spanwise_modulus
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMPolar
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss05_elastica_rk4_divergence_guarded_and_treated_as_buckled() -> None:
    """Extreme low-EI RK4 divergence must abort early with NaN and map to buckled=(1.0, 0.0, 0.0)."""
    z_tip, y_tip, theta_tip = elastica_cantilever_tip(0.10, 0.5, 1.0e-10, n_steps=40, follower_load=True)
    assert math.isnan(z_tip) and math.isnan(y_tip) and math.isnan(theta_tip)

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="iss05-nan-guard")
    polar = bench.build_polar(cand, speed_mps=8.0)

    # Simulate elastica returning NaN (RK4 divergence) inside compute_aeroelastic_flex
    with patch(
        "milcy.aero.benchmark.elastica_cantilever_tip",
        return_value=(float("nan"), float("nan"), float("nan")),
    ):
        tip_ratio, flex_dih_deg, stiff_factor = bench.compute_aeroelastic_flex(cand, polar, speed_mps=10.0)

    assert tip_ratio == 1.0
    assert flex_dih_deg == 0.0
    assert stiff_factor == 0.0

    # Non-finite grain_angle_deg must raise ValueError cleanly rather than producing NaN
    with pytest.raises(ValueError, match="Non-finite grain_angle_deg"):
        orthotropic_spanwise_modulus(4.5e9, 1.8, float("inf"))
    with pytest.raises(ValueError, match="Non-finite grain_angle_deg"):
        orthotropic_spanwise_modulus(4.5e9, 1.8, float("nan"))


def test_iss05_buckled_low_gsm_rejected_in_stage2_and_zeroed_in_stage4() -> None:
    """Buckled low-gsm wing must receive zero dihedral bonus, Stage 2 rejection, and Stage 4 score == 0.0."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench, duration_s=2.0, device="cpu", n_span=12, n_chord=6)

    cand15 = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=15.0), candidate_id="iss05-buckle-15")
    # Bypass Tier 0 gsm gate intentionally to test Stage 2 & Stage 4 aeroelastic buckling gates directly
    cand15.metadata["tier0_valid"] = True
    polar15 = bench.build_polar(cand15, speed_mps=8.0)

    tip_ratio, flex_dih_deg, stiff_factor = bench.compute_aeroelastic_flex(cand15, polar15, speed_mps=10.0)
    assert tip_ratio == 1.0
    assert flex_dih_deg == 0.0
    assert stiff_factor == 0.0

    res2 = bench.evaluate_candidate(cand15)
    assert res2.valid is False
    assert res2.composite_score == 0.0
    assert res2.rejection_reason == "Aeroelastic wing buckling"

    res2_batch = bench.evaluate_batch([cand15])[0]
    assert res2_batch.valid is False
    assert res2_batch.composite_score == 0.0
    assert res2_batch.rejection_reason == "Aeroelastic wing buckling"

    rep4 = ev.evaluate(cand15, seed=42)
    assert rep4.overall_robustness_score == 0.0
    assert rep4.details.get("error") == "aeroelastic_wing_buckling"
    assert rep4.details.get("stiffness_factor") == 0.0


def test_iss05_standard_80gsm_passes_stage2_stage4_and_syncs_induced_k() -> None:
    """Standard 80 gsm A4 aircraft must not buckle, pass Stage 2 & 4, and match foreshortened induced_k."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench, duration_s=2.0, device="cpu", n_span=12, n_chord=6)

    cand80 = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="iss05-std-80")
    assert cand80.metadata["tier0_valid"] is True

    res2 = bench.evaluate_candidate(cand80)
    assert res2.valid is True
    assert res2.composite_score > 0.0

    # Spy on Stage 4 simulate_batch polars to confirm polar_flex.induced_k matches Stage 2 foreshortening
    captured: List[List[VLMPolar]] = []
    orig_sim = ev.sim.simulate_batch

    def _spy(*args: Any, **kwargs: Any) -> Any:
        polars_arg = kwargs["polars"] if "polars" in kwargs else args[0]
        captured.append(list(polars_arg))
        return orig_sim(*args, **kwargs)

    ev.sim.simulate_batch = _spy  # type: ignore[method-assign]
    rep4 = ev.evaluate(cand80, seed=42)
    assert rep4.overall_robustness_score > 0.0
    assert len(captured) == 1

    base_polar = captured[0][0]
    flex_polar = captured[0][7]
    tip_ratio, _dih, stiff_factor = bench.compute_aeroelastic_flex(cand80, base_polar, speed_mps=10.0)
    assert stiff_factor > 0.0
    foreshorten_eff = max(0.55, 1.0 - 0.5 * (min(tip_ratio, 0.9) ** 2))
    expected_induced_k = base_polar.induced_k / foreshorten_eff
    assert math.isclose(flex_polar.induced_k, expected_induced_k, rel_tol=1.0e-12)
