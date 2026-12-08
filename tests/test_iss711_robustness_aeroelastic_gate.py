"""Regression tests for ISS-711: Stage 4 RobustnessEvaluator aeroelastic buckling gate & induced_k foreshortening."""

from __future__ import annotations

from dataclasses import replace

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter


@pytest.mark.parametrize(
    ("name", "gsm", "span_r", "fc"),
    [
        ("buckled_50gsm", 50.0, 0.75, 4),
        ("buckled_55gsm", 55.0, 0.85, 3),
        ("buckled_60gsm", 60.0, 0.88, 3),
        ("excess_80gsm", 80.0, 0.88, 3),
    ],
)
def test_iss711_buckled_aircraft_hard_rejected_in_stage4(
    name: str,
    gsm: float,
    span_r: float,
    fc: int,
) -> None:
    """Buckled / over-deflected aircraft (tip_ratio > 0.60) must receive 0.0 robustness score."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    rob = RobustnessEvaluator(benchmark=bench)

    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=fc),
        wing=ParametricWingSpec(wingspan_ratio=span_r, has_winglet=False),
        paper_gsm=gsm,
    )
    cand = adapter.compile_candidate(cfg, candidate_id=name, include_macro=False)
    rep = rob.evaluate(cand)
    assert rep.overall_robustness_score == 0.0
    assert rep.dryden_survival_rate == 0.0
    assert rep.jitter_robustness_score == 0.0
    assert rep.high_pitch_recovery_rate == 0.0
    if gsm < 79.0:
        # ISS-802: non-80gsm rejected at Tier 0; also verify aeroelastic gate directly when tier0 bypassed
        assert rep.details.get("error") == "tier0_invalid"
        cand.metadata["tier0_valid"] = True
        rep_direct = rob.evaluate(cand)
        assert rep_direct.overall_robustness_score == 0.0
        assert rep_direct.details.get("error") == "aeroelastic_buckled"
        assert float(rep_direct.details["aeroelastic_tip_ratio"]) > 0.60
    else:
        assert rep.details.get("error") == "aeroelastic_buckled"
        assert float(rep.details["aeroelastic_tip_ratio"]) > 0.60


def test_iss711_forged_nan_grain_angle_hard_rejected_in_stage4() -> None:
    """Post-Tier0 tampered grain_angle_deg=NaN (stiffness_factor<=0) must be hard-rejected in Stage 4."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    rob = RobustnessEvaluator(benchmark=bench)

    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="forged-nan-grain", include_macro=False)
    cand.config = replace(cand.config, grain_angle_deg=float("nan"))
    rep = rob.evaluate(cand)
    assert rep.overall_robustness_score == 0.0
    assert rep.details.get("error") == "aeroelastic_buckled"
    assert float(rep.details["stiffness_factor"]) == 0.0


def test_iss711_stiff_glider_passes_and_applies_foreshortening_induced_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid 100gsm aircraft passes Stage 4 and scales polar_flex.induced_k by 1/foreshorten_eff."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    rob = RobustnessEvaluator(benchmark=bench)

    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="stiff-100gsm", include_macro=False)
    captured_polars: list[object] = []
    orig_sim_batch = rob.sim.simulate_batch

    def _spy_simulate_batch(*args, **kwargs):
        captured_polars.extend(kwargs["polars"])
        return orig_sim_batch(*args, **kwargs)

    monkeypatch.setattr(rob.sim, "simulate_batch", _spy_simulate_batch)
    rep = rob.evaluate(cand)
    assert rep.overall_robustness_score > 0.0
    assert len(captured_polars) == 16
    # Slot 0 is nominal polar, slot 7 is polar_flex; flex induced_k >= nominal induced_k
    p_nom = captured_polars[0]
    p_flex = captured_polars[7]
    assert float(p_flex.induced_k) > float(p_nom.induced_k)  # type: ignore[attr-defined]
