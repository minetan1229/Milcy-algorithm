"""Regression tests for Issue #171: strict_v2 wiring in trim, MCTS, and bootstrap."""

from __future__ import annotations

from dataclasses import replace

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_iss171_nelder_mead_respects_strict_v2_winglet_and_deadband() -> None:
    adapter = OrigamiAdapter(strict_v2=True)
    bench = DeterministicFlightBenchmark(device="cpu", duration_s=2.0, dt=0.004)
    base_cfg = ParametricOrigamiConfig()
    wlet_cfg = replace(
        base_cfg,
        nose=replace(base_cfg.nose, fold_count=3),
        wing=replace(base_cfg.wing, has_winglet=True, elevon_left_deg=0.0, elevon_right_deg=0.0),
    )
    cand = adapter.compile_candidate(wlet_cfg, candidate_id="iss171-wlet")
    assert validate_tier0(cand, strict_v2=True)[0]

    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=4, high_fidelity=False)
    _, pt_wlet, cand_wlet = opt._evaluate_point(1.5, 3.0, cand)
    assert pt_wlet[0] == 0.0
    assert validate_tier0(cand_wlet, strict_v2=True)[0]

    nowlet_cfg = replace(
        base_cfg,
        nose=replace(base_cfg.nose, fold_count=3),
        wing=replace(base_cfg.wing, has_winglet=False, elevon_left_deg=2.5, elevon_right_deg=2.5),
    )
    cand_nw = adapter.compile_candidate(nowlet_cfg, candidate_id="iss171-nowlet")
    _, pt_nw, _ = opt._evaluate_point(1.5, 3.0, cand_nw)
    assert pt_nw[0] == 0.0 or abs(pt_nw[0]) >= 2.0


def test_iss171_mcts_and_bootstrap_produce_valid_strict_v2_candidates() -> None:
    adapter = OrigamiAdapter(strict_v2=True)
    mcts = MCTSOrigamiGenerator(adapter=adapter, seed=42)
    cands = mcts.search_valid_candidates(iterations=12, top_k=3)
    assert len(cands) >= 1
    for c in cands:
        assert c.config.nose.fold_count <= 4
        assert validate_tier0(c, strict_v2=True)[0]

    bench = DeterministicFlightBenchmark(device="cpu", duration_s=2.0, dt=0.004)
    archive = MAPElitesGridArchive(bins=(4, 4, 4))
    engine = MAPElitesEngine(archive=archive, benchmark=bench, adapter=adapter, seed=42)
    engine.bootstrap_population(count=2, mcts_iterations=8)
    assert len(archive.cells) >= 1
    for c in archive.get_elites():
        assert validate_tier0(c, strict_v2=True)[0]
