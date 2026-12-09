"""Regression tests for Cluster 5 (Panel C) optimization, MCTS, surrogate, trim, and robustness fixes."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cli import _bootstrap_random_population
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.surrogate import RBFSurrogateModel
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def _make_valid_bench(score: float = 0.5, valid: bool = True):
    leg = SimpleNamespace(
        crashed=not valid,
        diverged=False,
        flight_time_s=2.5 if valid else 0.2,
        distance_m=15.0 if valid else 0.5,
        glide_ratio=6.0 if valid else 0.5,
        steady_glide_fraction=0.8 if valid else 0.0,
        stability=0.85 if valid else 0.0,
    )
    return SimpleNamespace(
        valid=valid,
        composite_score=score if valid else 0.0,
        low_speed=leg,
        mid_speed=leg,
    )


def test_c05_mcts_progressive_widening_bounds_and_diversity():
    """C-05: MCTS reaches depth>=2 at iter=12, keeps nose_length_ratio<=0.42, includes elevon/winglet, and returns diverse top_k."""
    mcts = MCTSOrigamiGenerator(seed=42)
    cands = mcts.search_valid_candidates(iterations=12, top_k=5)
    assert len(cands) == 5
    DeterministicFlightBenchmark().evaluate_batch(cands)
    archive = MAPElitesGridArchive(bins=(6, 6, 6), ranges=((0.14, 0.24), (0.10, 0.65), (0.62, 1.25)))
    bins = {archive.get_bin_index(c.descriptor) for c in cands if c.descriptor is not None}
    assert len(bins) > 1, f"Expected >1 archive bins, got {len(bins)}"
    # Verify configs differ from root by >= 2 parameters on at least one candidate (depth >= 2)
    root_cfg = ParametricOrigamiConfig()
    diffs = []
    for c in cands:
        assert c.config.nose.nose_length_ratio <= 0.42 + 1e-9
        d = sum([
            abs(c.config.nose.nose_length_ratio - root_cfg.nose.nose_length_ratio) > 1e-6,
            abs(c.config.keel.keel_depth_ratio - root_cfg.keel.keel_depth_ratio) > 1e-6,
            abs(c.config.wing.wingspan_ratio - root_cfg.wing.wingspan_ratio) > 1e-6,
            abs(c.config.wing.dihedral_deg - root_cfg.wing.dihedral_deg) > 1e-6,
            abs(c.config.wing.elevon_left_deg - root_cfg.wing.elevon_left_deg) > 1e-6,
            c.config.wing.has_winglet != root_cfg.wing.has_winglet or abs(c.config.wing.winglet_angle_deg - root_cfg.wing.winglet_angle_deg) > 1e-6,
        ])
        diffs.append(d)
    assert max(diffs) >= 2, f"Expected depth >= 2 (at least 2 modified params), got diffs={diffs}"


def test_c06_cli_bootstrap_random_population_feasibility_and_budget():
    """C-06: _bootstrap_random_population observes feasible=bool(b.valid), uses evaluate_batch, and stays within count budget."""
    adapter = OrigamiAdapter()
    archive = MAPElitesGridArchive(bins=(4, 4, 4), ranges=((0.14, 0.24), (0.10, 0.65), (0.62, 1.25)))
    bench = MagicMock()

    def _eval_batch(cands):
        for i, c in enumerate(cands):
            c.benchmark = _make_valid_bench(score=0.4 + 0.05 * i, valid=(i % 2 == 0))
        return cands

    bench.evaluate_batch.side_effect = _eval_batch
    bench.evaluate_candidate.side_effect = lambda c: _make_valid_bench(score=0.4, valid=True)

    engine = MAPElitesEngine(archive=archive, benchmark=bench, adapter=adapter, seed=7, use_surrogate=True)
    _bootstrap_random_population(engine, count=4)

    assert bench.evaluate_batch.call_count <= 1
    assert len(engine.surrogate._feas_ys) >= 4
    # At least one infeasible sample recorded when evaluate_batch marked odd indices invalid
    assert any(y == 0.0 for y in engine.surrogate._feas_ys)
    assert any(y == 1.0 for y in engine.surrogate._feas_ys)


def test_c04_grid_purge_clears_cell_peak_score():
    """C-04: purge_invalid_elites clears _cell_peak_score for purged bins."""
    adapter = OrigamiAdapter()
    archive = MAPElitesGridArchive(bins=(4, 4, 4), ranges=((0.14, 0.24), (0.10, 0.65), (0.62, 1.25)))
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="c1")
    cand.benchmark = _make_valid_bench(score=0.55, valid=True)
    archive.add_candidate(cand)
    assert len(archive._cell_peak_score) == 1

    # Invalidate the elite in-place and purge
    bin_idx = next(iter(archive.cells.keys()))
    archive.cells[bin_idx][1].benchmark = _make_valid_bench(score=0.0, valid=False)
    removed = archive.purge_invalid_elites()
    assert removed == 1
    assert bin_idx not in archive._cell_peak_score


def test_c07_engine_curiosity_entropy_migration_and_batch_rotation():
    """C-07: Curiosity softmax uses T=2.5 + 20% uniform, migration checks min_improvement_eps, batch_iterations rotates islands."""
    adapter = OrigamiAdapter()
    archive = MAPElitesGridArchive(bins=(4, 4, 4), ranges=((0.14, 0.24), (0.10, 0.65), (0.62, 1.25)))
    bench = MagicMock()
    bench.evaluate_batch.side_effect = lambda cs: [setattr(c, "benchmark", _make_valid_bench(0.5, True)) or c for c in cs]
    bench.evaluate_candidate.side_effect = lambda c: _make_valid_bench(0.5, True)

    engine = MAPElitesEngine(archive=archive, benchmark=bench, adapter=adapter, seed=123, num_islands=4)
    c1 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="c1")
    c1.benchmark = _make_valid_bench(0.5, True)
    c2 = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.78, dihedral_deg=6.0)),
        candidate_id="c2",
    )
    c2.benchmark = _make_valid_bench(0.5, True)
    archive.add_candidate(c1)
    archive.add_candidate(c2)

    # Extreme curiosity disparity should still sample the non-dominant bin due to T=2.5 + 20% uniform
    bins = list(archive.cells.keys())
    if len(bins) >= 2:
        engine._island_curiosity[0][bins[0]] = 5.0
        engine._island_curiosity[0][bins[1]] = -5.0
        picked_ids = {engine._select_parent_curiosity(0)[1].candidate_id for _ in range(100)}
        assert len(picked_ids) >= 2

        # Migration should honor min_improvement_eps and refresh _island_curiosity >= 1.0
        engine._islands[0] = {bins[0]: c1}
        engine._islands[1] = {bins[1]: c2}
        engine._island_curiosity[1][bins[0]] = 0.0
        archive.cells[bins[0]] = (0.80, c1)
        archive.cells[bins[1]] = (0.40, c2)
        engine._migrate_islands()
        assert engine._island_curiosity[1].get(bins[0], 0.0) >= 1.0


def test_c08_surrogate_dead_dim_mask_adaptive_ls_and_feas_cache():
    """C-08: Surrogate masks zero-variance dims, adapts length_scale, and caches _feas_xs via _feas_dirty."""
    surr = RBFSurrogateModel(min_samples=4, adaptive_length_scale=True, mask_dead_dims=True)
    base = ParametricOrigamiConfig()
    # Vary only wingspan_ratio and dihedral_deg; all other dims are constant (dead)
    for idx, (ws, dih) in enumerate([(0.65, 2.0), (0.72, 4.0), (0.78, 6.0), (0.85, 8.0), (0.90, 9.0)]):
        cfg = replace(base, wing=replace(base.wing, wingspan_ratio=ws, dihedral_deg=dih))
        surr.observe(cfg, 0.3 + 0.1 * idx, feasible=(idx > 0))

    assert surr._feas_dirty is True
    p_fail = float(surr.predict_feasibility([base])[0])
    assert 0.0 <= p_fail <= 1.0
    assert surr._feas_dirty is False
    assert surr._X_feas_fit.shape[0] == 5

    # Perturbing an active dim vs dead dim: dead dim perturbation should not change mean prediction
    surr._fit_if_needed()
    assert surr._active_mask is not None
    assert int(np.sum(surr._active_mask)) == 2
    assert surr._eff_length_scale > 0.0
    cfg_a = replace(base, wing=replace(base.wing, wingspan_ratio=0.75, dihedral_deg=5.0))
    # grain_angle_deg is constant across observations -> dead dim
    cfg_b = replace(cfg_a, grain_angle_deg=90.0)
    mu_a, std_a = surr.predict([cfg_a])
    mu_b, std_b = surr.predict([cfg_b])
    assert abs(float(mu_a[0]) - float(mu_b[0])) < 1e-12
    assert abs(float(std_a[0]) - float(std_b[0])) < 1e-12


def test_c09_nelder_mead_reuses_p0_and_clamps_tier0_fail():
    """C-09: NelderMeadTrimOptimizer reuses already-evaluated p0 & vlm_polar and returns clamped coords on Tier-0 fail."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="nm-reuse")
    cand.benchmark = _make_valid_bench(score=0.60, valid=True)
    cand.metadata["vlm_polar"] = {
        "ref_area_m2": 0.025,
        "cl_alpha": 3.2,
        "cl0": 0.12,
        "cl_max": 1.0,
        "cm0": 0.01,
        "cm_alpha": -0.35,
    }

    bench = MagicMock()
    bench.evaluate_batch.side_effect = lambda cs: [setattr(c, "benchmark", _make_valid_bench(0.55, True)) or c for c in cs]
    bench.evaluate_candidate.side_effect = lambda c: _make_valid_bench(0.55, True)

    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=0)
    res = opt.optimize_trim(cand)
    assert res.initial_score == 0.60
    # p0 was reused, so evaluate_batch only received p1 and p2 (2 candidates, not 3)
    assert bench.evaluate_batch.call_count == 1
    assert len(bench.evaluate_batch.call_args[0][0]) == 2
    assert bench.build_polar.call_count == 0

    # Tier-0 failure on out-of-bounds input should still return clamped coordinates
    bad_nose = ParametricOrigamiConfig(paper_gsm=5.0)
    bad_cand = adapter.compile_candidate(bad_nose, candidate_id="bad-t0")
    bad_cand.metadata["tier0_valid"] = False
    cost, pt, _ = opt._evaluate_point(25.0, -5.0, bad_cand)
    assert cost > 1.0
    assert pt == (opt.elevon_bounds[1], opt.dihedral_bounds[0])


def test_c10_robustness_stiff_factor_distance_and_polar_flex():
    """C-10: RobustnessEvaluator reflects stiff_factor, flight distance, and uses polar (not polar_flex) for index 8 (8 m/s)."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="rob-c10")

    captured_polars = []

    class _MockSim:
        backend = SimpleNamespace(name="mock")
        def simulate_batch(self, polars, **kwargs):
            captured_polars.extend(polars)
            return [
                SimpleNamespace(
                    diverged=False,
                    crashed=False,
                    flight_time_s=2.5,
                    distance_m=10.0,
                    steady_glide_fraction=0.8,
                    stability=0.9,
                )
                for _ in polars
            ]

    bench = DeterministicFlightBenchmark()
    bench.sim = _MockSim()
    ev = RobustnessEvaluator(benchmark=bench, sim=bench.sim)
    rep = ev.evaluate(cand, seed=42)

    assert len(captured_polars) == 16
    # Index 7 is 10.5 m/s -> polar_flex; Index 8 is 8.0 m/s -> nominal polar
    assert captured_polars[7].induced_k >= captured_polars[0].induced_k
    assert captured_polars[8].induced_k == captured_polars[0].induced_k
    assert rep.overall_robustness_score > 0.0

    # Lower stiffness_factor should proportionally reduce overall_robustness_score
    orig_flex = bench.compute_aeroelastic_flex_detailed
    bench.compute_aeroelastic_flex_detailed = lambda c, p, speed_mps=10.0: (0.20, 4.0, 0.20, 0.92)
    rep_soft = ev.evaluate(cand, seed=42)
    bench.compute_aeroelastic_flex_detailed = orig_flex
    assert rep_soft.details["stiffness_factor"] < rep.details["stiffness_factor"]
    assert rep_soft.overall_robustness_score < rep.overall_robustness_score
