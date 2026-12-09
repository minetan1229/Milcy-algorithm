"""Regression tests for ISS-303: benchmark must reject candidates that crash at 6 m/s or 10 m/s."""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def test_iss303_crashed_candidates_marked_invalid_in_stage2_and_hf() -> None:
    """Both-speed crash and single-speed crash must yield valid=False and composite_score=0.0."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()

    cases = [
        (
            "both_crash",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5, nose_ballast_g=0.0),
                wing=ParametricWingSpec(wingspan_ratio=0.52, elevon_left_deg=-4.0, elevon_right_deg=-4.0, has_winglet=False),
                paper_gsm=80.0,
            ),
        ),
        (
            "low_crash_mid_ok",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5, nose_ballast_g=0.0),
                wing=ParametricWingSpec(wingspan_ratio=0.52, dihedral_deg=-1.5, elevon_left_deg=-2.0, elevon_right_deg=3.5, has_winglet=False),
                paper_gsm=80.0,
            ),
        ),
    ]
    for label, cfg in cases:
        cand = adapter.compile_candidate(cfg, candidate_id=label, include_macro=False)
        res = bench.evaluate_candidate(cand)
        assert res.low_speed.crashed or res.mid_speed.crashed
        assert not res.valid, f"{label} should be invalid when crashed"
        assert res.composite_score == 0.0
        assert res.rejection_reason is not None and "crashed" in res.rejection_reason.lower()

        hf = bench.evaluate_high_fidelity(cand)
        if hf.low_speed.crashed or hf.mid_speed.crashed:
            assert not hf.valid
            assert hf.composite_score == 0.0
