"""Regression test for T-01: RobustnessEvaluator default VLM grid aligns with 12x6 SSOT."""

from milcy.eval.robustness import RobustnessEvaluator


def test_robustness_evaluator_default_grid_matches_cli_ssot() -> None:
    ev = RobustnessEvaluator()
    assert (ev.n_span, ev.n_chord) == (12, 6)
