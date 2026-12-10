"""Regression & verification tests for Issue #104: recalibrated MAP-Elites stability_range [0.00, 0.30] and Stage 4 stiff_factor/speed-specific flex."""

from __future__ import annotations

import math

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.grid import MAPElitesGridArchive


def test_iss104_stability_range_recalibrated_to_reachable_a4_band() -> None:
    """MAP-Elites stability_range SSOT must be recalibrated to [0.00, 0.30] eliminating the 85%+ dead zone."""
    arch = MAPElitesGridArchive()
    assert arch.ranges[1] == (0.00, 0.30)


def test_iss104_stage4_stiff_factor_default_v1_compat_and_optin_penalty() -> None:
    """TO-09 Option A is preserved by default while opt-in apply_stiffness_penalty scales overall_robustness_score."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss104-stiff", include_macro=False)

    rob_default = RobustnessEvaluator(benchmark=bench)
    rob_penalized = RobustnessEvaluator(benchmark=bench, apply_stiffness_penalty=True)
    assert rob_default.apply_stiffness_penalty is False
    assert rob_penalized.apply_stiffness_penalty is True

    rep_def = rob_default.evaluate(cand, seed=42)
    rep_pen = rob_penalized.evaluate(cand, seed=42)

    stiff = float(rep_def.details["stiffness_factor"])
    assert 0.0 < stiff <= 1.0
    assert rep_def.details["stiffness_penalty_applied"] is False
    assert rep_pen.details["stiffness_penalty_applied"] is True
    assert math.isclose(
        float(rep_def.details["overall_with_stiffness_penalty"]),
        rep_def.overall_robustness_score * stiff,
        rel_tol=1.0e-9,
    )
    assert math.isclose(
        rep_pen.overall_robustness_score,
        rep_def.overall_robustness_score * stiff,
        rel_tol=1.0e-9,
    )


def test_iss104_stage4_speed_specific_polar_flex_optin(monkeypatch) -> None:
    """Opt-in speed_specific_flex builds distinct flex polars for 9.0 m/s (slot 9) vs 10.5 m/s (slot 7)."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss104-sflex", include_macro=False)

    rob = RobustnessEvaluator(benchmark=bench, speed_specific_flex=True)
    captured: list[object] = []
    orig_sim = rob.sim.simulate_batch

    def _spy(*args, **kwargs):
        captured.extend(kwargs["polars"])
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(rob.sim, "simulate_batch", _spy)
    rep = rob.evaluate(cand, seed=42)
    assert rep.overall_robustness_score > 0.0
    assert len(captured) == 16
    # Slot 7 runs at 10.5 m/s (> 6.0 m/s slot 5 > rigid slot 0)
    assert float(captured[7].dihedral_deg) > float(captured[5].dihedral_deg) > float(captured[0].dihedral_deg)  # type: ignore[attr-defined]
    assert rep.details["speed_specific_flex"] is True
