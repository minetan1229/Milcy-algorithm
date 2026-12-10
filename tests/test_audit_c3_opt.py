"""Audit Cluster 03 regression tests (T-07, T-08, T-09)."""

from __future__ import annotations

from dataclasses import replace


from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.grid import MAPElitesGridArchive


def test_t07_is_geometry_valid_ssot_and_robustness_gate() -> None:
    """T-07: is_geometry_valid SSOT must reject invalid/zero-keel/non-finite geometry in both grid and Stage 4."""
    from milcy.search.grid import is_geometry_valid

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t07-base", include_macro=False)
    assert cand.geometry is not None
    assert is_geometry_valid(cand.geometry) is True
    assert is_geometry_valid(None) is False
    assert is_geometry_valid(replace(cand.geometry, fold_valid=False)) is False
    assert is_geometry_valid(replace(cand.geometry, penetrations=3)) is False
    assert is_geometry_valid(replace(cand.geometry, keel_height_m=0.0)) is False
    assert is_geometry_valid(replace(cand.geometry, keel_length_m=float("nan"))) is False
    assert is_geometry_valid(replace(cand.geometry, thickness_limit_ok=False)) is False
    assert is_geometry_valid(replace(cand.geometry, flat_foldable_ok=False)) is False

    ev = RobustnessEvaluator(duration_s=1.0, dt=0.002, device="cpu", n_span=8, n_chord=4)

    # tier0_valid missing (None) + invalid geometry must be rejected
    bad_geom_cand = replace(
        cand,
        geometry=replace(cand.geometry, penetrations=5, fold_valid=False),
        metadata={k: v for k, v in cand.metadata.items() if k != "tier0_valid"},
    )
    rep_bad = ev.evaluate(bad_geom_cand, seed=42)
    assert rep_bad.overall_robustness_score == 0.0
    assert rep_bad.details.get("error") == "invalid_geometry"

    # tier0_valid missing (None) + zero keel must be rejected
    zero_keel_cand = replace(
        cand,
        geometry=replace(cand.geometry, keel_height_m=0.0),
        metadata={k: v for k, v in cand.metadata.items() if k != "tier0_valid"},
    )
    rep_keel = ev.evaluate(zero_keel_cand, seed=42)
    assert rep_keel.overall_robustness_score == 0.0
    assert rep_keel.details.get("error") == "invalid_geometry"

    # tier0_valid not in (True, None) must be rejected
    weird_tier0_cand = replace(cand, metadata={**cand.metadata, "tier0_valid": "bad"})
    rep_tier0 = ev.evaluate(weird_tier0_cand, seed=42)
    assert rep_tier0.overall_robustness_score == 0.0
    assert rep_tier0.details.get("error") == "tier0_invalid"


def test_t07_purge_invalid_elites_clears_cell_peak_score() -> None:
    """T-07: purge_invalid_elites must pop purged bin_idx from _cell_peak_score."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t07-purge", include_macro=False)
    bench.evaluate_candidate(cand)
    assert cand.benchmark is not None and cand.benchmark.valid

    archive = MAPElitesGridArchive(bins=(6, 6, 6))
    assert archive.add_candidate(cand) is True
    assert len(archive.cells) == 1
    assert len(archive._cell_peak_score) == 1

    cand.metadata["tier0_valid"] = False
    purged = archive.purge_invalid_elites()
    assert purged == 1
    assert len(archive.cells) == 0
    assert len(archive.curiosity) == 0
    assert len(archive._cell_peak_score) == 0


def test_t08_bootstrap_random_population_wires_feasible_flag() -> None:
    """T-08: _bootstrap_random_population must pass feasible=b.valid and observe Tier-0 failures as infeasible."""
    from milcy.cli import _bootstrap_random_population
    from milcy.aero.benchmark import _rejected_metric
    from milcy.interfaces import FlightBenchmarkResult
    from milcy.search.engine import MAPElitesEngine

    class _InvalidBench:
        def evaluate_candidate(self, candidate):
            m = _rejected_metric(6.0, status="crashed")
            res = FlightBenchmarkResult(low_speed=m, mid_speed=m, composite_score=0.0, valid=False)
            candidate.benchmark = res
            return res

    eng = MAPElitesEngine(
        archive=MAPElitesGridArchive(bins=(6, 6, 6)),
        adapter=OrigamiAdapter(),
        benchmark=_InvalidBench(),
        seed=42,
    )
    _bootstrap_random_population(eng, count=2)
    assert len(eng.surrogate._ys) == 0
    assert len(eng.surrogate._feas_ys) > 0
    assert all(y == 0.0 for y in eng.surrogate._feas_ys)

    # Also verify Tier-0 failure is observed with feasible=False
    class _Tier0FailAdapter(OrigamiAdapter):
        def compile_candidate(self, config, candidate_id="c", include_macro=True):
            cand = super().compile_candidate(config, candidate_id=candidate_id, include_macro=False)
            cand.metadata["tier0_valid"] = False
            if cand.geometry is not None:
                cand.geometry = replace(cand.geometry, fold_valid=False)
            return cand

    eng_t0 = MAPElitesEngine(
        archive=MAPElitesGridArchive(bins=(6, 6, 6)),
        adapter=_Tier0FailAdapter(),
        benchmark=_InvalidBench(),
        seed=42,
    )
    _bootstrap_random_population(eng_t0, count=2)
    assert len(eng_t0.surrogate._ys) == 0
    assert len(eng_t0.surrogate._feas_ys) > 0
    assert all(y == 0.0 for y in eng_t0.surrogate._feas_ys)


def test_t08_bootstrap_population_routes_island_updates_via_update_island(monkeypatch) -> None:
    """T-08: bootstrap_population fallback seeds must route through _update_island to populate island curiosity."""
    from milcy.origami.mcts import MCTSOrigamiGenerator
    from milcy.search.engine import MAPElitesEngine

    monkeypatch.setattr(MCTSOrigamiGenerator, "search_valid_candidates", lambda self, iterations=30, top_k=5: [])

    eng = MAPElitesEngine(
        archive=MAPElitesGridArchive(bins=(6, 6, 6)),
        adapter=OrigamiAdapter(),
        benchmark=DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu"),
        seed=42,
    )
    eng.bootstrap_population(count=2, mcts_iterations=2)
    assert len(eng._islands[0]) >= 1
    for b_idx in eng._islands[0]:
        assert b_idx in eng._island_curiosity[0]
        assert eng._island_curiosity[0][b_idx] > 0.0


def test_t09_nelder_mead_tier0_fail_returns_clamped_pure_cost() -> None:
    """T-09 (S-04): Tier-0 failure must return clamped feasible coords and pure cost 1.0 without barrier_penalty."""
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    class _FailAdapter(OrigamiAdapter):
        def compile_candidate(self, config, candidate_id="c", include_macro=True):
            cand = super().compile_candidate(config, candidate_id=candidate_id, include_macro=False)
            cand.metadata["tier0_valid"] = False
            if cand.geometry is not None:
                cand.geometry = replace(cand.geometry, fold_valid=False)
            return cand

    adapter = OrigamiAdapter()
    base = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t09-base", include_macro=False)
    opt = NelderMeadTrimOptimizer(
        adapter=_FailAdapter(),
        benchmark=DeterministicFlightBenchmark(duration_s=1.0, dt=0.002, device="cpu"),
        elevon_bounds=(-5.0, 10.0),
        dihedral_bounds=(0.0, 10.0),
    )
    cost, pt, _ = opt._evaluate_point(25.0, -15.0, base)
    assert pt == (10.0, 0.0)
    assert cost == 1.0


def test_t09_nelder_mead_preserves_analytical_seed_in_global_best(monkeypatch) -> None:
    """T-09 (S-04): Analytical trim seed must enter global_best even if simplex area check rejects replacement."""
    import milcy.trim.nelder_mead as nm_mod
    from milcy.aero.benchmark import _rejected_metric
    from milcy.interfaces import FlightBenchmarkResult
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    adapter = OrigamiAdapter()
    base = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t09-ana", include_macro=False)

    class _ScoreBench:
        def evaluate_candidate(self, cand):
            e = float(cand.config.wing.elevon_left_deg)
            sc = 0.95 if abs(e - 4.0) < 1.0e-6 else 0.40
            m = _rejected_metric(6.0, status="landed")
            res = FlightBenchmarkResult(low_speed=m, mid_speed=m, composite_score=sc, valid=True)
            cand.benchmark = res
            return res

        def build_polar(self, cand, speed_mps=8.0, n_span=10, n_chord=5):
            class _P:
                valid = True

            return _P()

    monkeypatch.setattr(nm_mod, "estimate_analytical_trim_elevon_deg", lambda **kwargs: 4.0)
    monkeypatch.setattr(NelderMeadTrimOptimizer, "_simplex_geometry", staticmethod(lambda simplex: (1.0, 0.0)))

    bench = _ScoreBench()
    bench.evaluate_candidate(base)
    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=1, max_restarts=0, high_fidelity=False)
    res = opt.optimize_trim(base)
    assert res.optimized_score == 0.95
    assert abs(res.optimal_elevon_deg - 4.0) < 1.0e-6


def test_t09_nelder_mead_exact_cache_polar_reuse_and_parity() -> None:
    """T-09 (S-06): Exact (clamped_e, clamped_d) cache + p0/polar reuse must avoid duplicate evals with exact parity."""
    import time
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu")

    # 1) default_hf_false: p0 reused & zero duplicate (e, d) evaluations & exact numeric parity
    eval_pts: list[tuple[float, float]] = []

    class _CountingBench(DeterministicFlightBenchmark):
        def evaluate_batch(self, candidates):
            for c in candidates:
                eval_pts.append((float(c.config.wing.elevon_left_deg), float(c.config.wing.dihedral_deg)))
            return super().evaluate_batch(candidates)

    cbench = _CountingBench(duration_s=2.0, dt=0.002, device="cpu")
    cand_f = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="default_hf_false", include_macro=False)
    bench.evaluate_candidate(cand_f)
    opt_f = NelderMeadTrimOptimizer(adapter=adapter, benchmark=cbench, max_iter=15, high_fidelity=False)
    t0 = time.perf_counter()
    res_f = opt_f.optimize_trim(cand_f)
    dt_f = time.perf_counter() - t0
    assert len(eval_pts) == len(set(eval_pts)), f"Duplicate (e,d) evals: {len(eval_pts)} vs {len(set(eval_pts))}"
    assert (float(ParametricOrigamiConfig().wing.elevon_left_deg), float(ParametricOrigamiConfig().wing.dihedral_deg)) not in eval_pts
    assert abs(res_f.optimized_score - 0.5159401294863915) < 1.0e-12
    assert abs(res_f.optimal_elevon_deg - 2.540429687500001) < 1.0e-12
    assert abs(res_f.optimal_dihedral_deg - 5.980273437500001) < 1.0e-12
    assert dt_f > 0.0

    # 2) default_hf_true: polar reused from p0_cand (no extra build_polar miss) & exact numeric parity
    polar_misses = 0

    class _CountingHFBench(DeterministicFlightBenchmark):
        def build_polar(self, candidate, speed_mps=8.0, n_span=10, n_chord=5):
            nonlocal polar_misses
            cache = getattr(candidate, "_vlm_polar_cache", None)
            if not isinstance(cache, dict) or (round(float(speed_mps), 4), int(n_span), int(n_chord)) not in cache:
                polar_misses += 1
            return super().build_polar(candidate, speed_mps=speed_mps, n_span=n_span, n_chord=n_chord)

    hf_bench = _CountingHFBench(duration_s=2.0, dt=0.002, device="cpu")
    cand_t = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="default_hf_true", include_macro=False)
    bench.evaluate_candidate(cand_t)
    opt_t = NelderMeadTrimOptimizer(adapter=adapter, benchmark=hf_bench, max_iter=15, high_fidelity=True)
    res_t = opt_t.optimize_trim(cand_t)
    assert polar_misses == 0, f"Expected 0 uncached build_polar calls, got {polar_misses}"
    assert abs(res_t.optimized_score - 0.5227074408293098) < 1.0e-12
    assert abs(res_t.optimal_elevon_deg - 2.5070312499999994) < 1.0e-12
    assert abs(res_t.optimal_dihedral_deg - 7.397656249999996) < 1.0e-12
