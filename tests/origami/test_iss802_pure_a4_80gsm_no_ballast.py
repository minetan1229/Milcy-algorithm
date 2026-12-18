"""Regression tests for ISS-802: strict pure A4 80gsm copy paper and zero-ballast enforcement."""

from __future__ import annotations

import random

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config
from tools.run_paper_benchmarks import reference_hand_designs


@pytest.mark.parametrize("bad_gsm", [60.0, 78.9, 81.1, 100.0, 120.0, 220.0])
def test_iss802_non_80gsm_paper_hard_rejected_at_tier0(bad_gsm: float) -> None:
    """Any paper_gsm outside [79.0, 81.0] must be immediately rejected by validate_tier0."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=bad_gsm),
        candidate_id=f"bad-gsm-{bad_gsm}",
        include_macro=False,
    )
    ok, reasons = validate_tier0(cand)
    assert ok is False
    assert any("paper_gsm" in r for r in reasons)


@pytest.mark.parametrize("bad_ballast", [-0.1, 0.01, 0.5, 1.5])
def test_iss802_nonzero_ballast_hard_rejected_at_tier0(bad_ballast: float) -> None:
    """Any nose_ballast_g != 0.0 must be immediately rejected by validate_tier0."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=bad_ballast)),
        candidate_id=f"bad-bal-{bad_ballast}",
        include_macro=False,
    )
    ok, reasons = validate_tier0(cand)
    assert ok is False
    assert any("nose_ballast_g" in r for r in reasons)


def test_iss802_default_and_reference_designs_pure_80gsm_pass_all_stages() -> None:
    """Default config and all 3 reference designs must have 4.9896g pure-paper mass and pass all 4 stages."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu", perturbation_weight=0.25)
    rob = RobustnessEvaluator(benchmark=bench)

    all_cfgs = {"default": ParametricOrigamiConfig(), **reference_hand_designs()}
    for name, cfg in all_cfgs.items():
        assert cfg.paper_gsm == 80.0
        assert cfg.nose.nose_ballast_g == 0.0
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss802-{name}", include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert ok is True, f"{name} failed Tier 0: {reasons}"
        assert cand.geometry is not None
        assert abs(cand.geometry.mass_kg - 0.0049896) < 1.0e-5
        r2 = bench.evaluate_candidate(cand)
        assert r2.valid is True and r2.composite_score > 0.0
        rhf = bench.evaluate_high_fidelity(cand)
        assert rhf.valid is True and rhf.composite_score > 0.0
        r4 = rob.evaluate(cand)
        assert r4.overall_robustness_score > 0.0


def test_iss802_search_operators_and_grid_preserve_pure_80gsm_zero_ballast() -> None:
    """Mutation, crossover, and MCTS must never emit paper_gsm!=80.0 or nose_ballast_g!=0.0; grid wing_loading=[0.14, 0.24]."""
    assert MAPElitesGridArchive().ranges[0] == (0.14, 0.24)

    rng = random.Random(42)
    base = ParametricOrigamiConfig()
    for _ in range(100):
        m = mutate_parametric_config(base, mutation_rate=0.9, rng=rng)
        assert m.paper_gsm == 80.0
        assert m.nose.nose_ballast_g == 0.0
        x = crossover_parametric_config(base, m, rng=rng)
        assert x.paper_gsm == 80.0
        assert x.nose.nose_ballast_g == 0.0
        base = m

    mcts = MCTSOrigamiGenerator(adapter=OrigamiAdapter(), seed=42)
    seeds = mcts.search_valid_candidates(iterations=20, top_k=5)
    assert len(seeds) >= 1
    for s in seeds:
        assert s.config.paper_gsm == 80.0
        assert s.config.nose.nose_ballast_g == 0.0
