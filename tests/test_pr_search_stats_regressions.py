"""Regression tests for search, optimization, statistics, and boundary guards (T6a, T6b, T6c-1, T6c-2, T7b)."""

from __future__ import annotations

from pathlib import Path

import math

import numpy as np
import pytest

from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.mcts import MCTSNode, MCTSOrigamiGenerator
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features


# ---------------------------------------------------------------------------
# T6a: MCTS diversity & actions + SAIL RBF surrogate length_scale & features
# ---------------------------------------------------------------------------


def test_t6a_mcts_actions_include_elevon_winglet_and_cap_nose_length() -> None:
    """_expand_node must cap nose_length_ratio at 0.42 and include elevon/winglet actions."""
    gen = MCTSOrigamiGenerator(seed=7)
    base = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=0.41))
    node = MCTSNode(config=base)
    gen._expand_node(node)
    descs = {c.action_desc for c in node.children}
    assert "elevon_up" in descs and "elevon_down" in descs
    assert "winglet_toggle" in descs
    for child in node.children:
        assert child.config.nose.nose_length_ratio <= 0.42 + 1.0e-12


def test_t6a_mcts_search_safe_on_small_iterations_and_diverse_top_k() -> None:
    """search_valid_candidates must work safely for iterations<=1 and return diverse top_k."""
    gen = MCTSOrigamiGenerator(seed=11)
    res0 = gen.search_valid_candidates(iterations=0, top_k=3)
    assert len(res0) >= 1
    res1 = gen.search_valid_candidates(iterations=1, top_k=3)
    assert len(res1) >= 1
    res15 = gen.search_valid_candidates(iterations=15, top_k=4)
    assert len(res15) >= 2
    coarse = {
        (
            int(c.config.nose.fold_count),
            round(c.config.wing.wingspan_ratio, 2),
            round(c.config.nose.nose_length_ratio, 2),
            round(c.config.wing.elevon_left_deg, 1),
            bool(c.config.wing.has_winglet),
        )
        for c in res15
    }
    assert len(coarse) >= 2


def test_t6a_surrogate_feature_no_taper_double_count_and_adaptive_length_scale() -> None:
    """idx 2 must depend only on nose_length_ratio, and length_scale must default to 1.5 with safe adaptive median."""
    c1 = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=0.30, taper_ratio=0.50))
    c2 = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=0.30, taper_ratio=0.80))
    f1 = extract_config_features(c1, include_extended=True)
    f2 = extract_config_features(c2, include_extended=True)
    assert f1[2] == pytest.approx(f2[2], abs=1.0e-12)
    assert f1[12] != pytest.approx(f2[12], abs=1.0e-6)

    surr = RBFSurrogateModel(min_samples=4)
    assert surr.length_scale == pytest.approx(1.5)
    for _ in range(5):
        surr.observe(c1, 0.5, feasible=True)
    mu, std = surr.predict([c1, c2])
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(std))
    assert surr.length_scale == pytest.approx(1.5)

    surr2 = RBFSurrogateModel(min_samples=4)
    for idx, (ws, el, fc) in enumerate([(0.55, -4.0, 3), (0.65, 0.0, 4), (0.78, 4.0, 5), (0.88, 8.0, 6)]):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc),
            wing=ParametricWingSpec(wingspan_ratio=ws, elevon_left_deg=el, elevon_right_deg=el),
        )
        surr2.observe(cfg, 0.2 + 0.15 * idx, feasible=True)
    mu2, std2 = surr2.predict([c1, c2])
    assert np.all(np.isfinite(mu2)) and np.all(np.isfinite(std2))
    assert surr2.length_scale >= 0.25 and math.isfinite(surr2.length_scale)


# ---------------------------------------------------------------------------
# T6b: cli.py feasibility wiring, eval budget, CLI validation + batch stagnation
# ---------------------------------------------------------------------------


def test_t6b_bootstrap_random_population_feasibility_and_budget() -> None:
    """_bootstrap_random_population must pass feasible=b.valid and never exceed count physical evaluations."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from milcy.cli import _bootstrap_random_population
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.search.engine import MAPElitesEngine
    from milcy.search.grid import MAPElitesGridArchive

    eval_count = 0

    def fake_eval(cand):
        nonlocal eval_count
        eval_count += 1
        res = SimpleNamespace(composite_score=0.0, valid=False)
        cand.benchmark = res
        return res

    bench = MagicMock()
    bench.evaluate_candidate.side_effect = fake_eval
    engine = MAPElitesEngine(
        archive=MAPElitesGridArchive(bins=(4, 4, 4)),
        benchmark=bench,
        adapter=OrigamiAdapter(),
        seed=19,
        use_surrogate=True,
    )
    _bootstrap_random_population(engine, count=4)
    assert eval_count <= 4
    assert engine.surrogate.sample_count == 0
    assert len(engine.surrogate._feas_ys) >= 1
    assert all(v == 0.0 for v in engine.surrogate._feas_ys)


def test_t6b_cli_rejects_invalid_args(tmp_path, monkeypatch) -> None:
    """run_pipeline and main must reject invalid perturbation_weight, batch_size, iterations, bootstrap_count."""
    import sys

    from milcy.cli import main, run_pipeline

    with pytest.raises(ValueError, match="perturbation_weight"):
        run_pipeline(output_dir=str(tmp_path), perturbation_weight=float("nan"))
    with pytest.raises(ValueError, match="perturbation_weight"):
        run_pipeline(output_dir=str(tmp_path), perturbation_weight=-0.1)
    with pytest.raises(ValueError, match="batch_size"):
        run_pipeline(output_dir=str(tmp_path), batch_size=0)
    with pytest.raises(ValueError, match="iterations"):
        run_pipeline(output_dir=str(tmp_path), iterations=-1)
    with pytest.raises(ValueError, match="bootstrap_count"):
        run_pipeline(output_dir=str(tmp_path), bootstrap_count=-1)

    for bad_argv in (
        ["milcy", "--perturbation-weight", "1.5"],
        ["milcy", "--batch-size", "0"],
        ["milcy", "--iterations", "-2"],
        ["milcy", "--bootstrap-count", "-1"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code != 0


def test_t6b_batch_stagnation_scales_with_selected_proposals() -> None:
    """run_batch_iterations must increment stagnation_steps by len(selected_proposals), not +1."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import milcy.search.engine as eng_mod
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.search.engine import MAPElitesEngine
    from milcy.search.grid import MAPElitesGridArchive

    seen_rates: list[float] = []

    from milcy.interfaces import BehaviorDescriptor, EvaluationMetric, FlightBenchmarkResult

    def fake_eval_batch(cands):
        for c in cands:
            c.benchmark = SimpleNamespace(composite_score=0.0, valid=False)

    bench = MagicMock()
    bench.evaluate_batch.side_effect = fake_eval_batch
    adapter = OrigamiAdapter()
    engine = MAPElitesEngine(
        archive=MAPElitesGridArchive(bins=(4, 4, 4)),
        benchmark=bench,
        adapter=adapter,
        seed=23,
        use_surrogate=False,
    )
    seed_cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="seed-0", include_macro=False)
    seed_cand.descriptor = BehaviorDescriptor(0.19, 0.25, 0.95)
    m_ok = EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.8, 10.0, 1.5, True, False, False, 'landed')
    seed_cand.benchmark = FlightBenchmarkResult(m_ok, m_ok, composite_score=1.0, valid=True)
    assert engine.archive.add_candidate(seed_cand)

    orig_mut = eng_mod.mutate_parametric_config

    def spy_mut(cfg, mutation_rate=0.3, rng=None, **kw):
        seen_rates.append(float(mutation_rate))
        return orig_mut(cfg, mutation_rate=mutation_rate, rng=rng, **kw)

    eng_mod.mutate_parametric_config = spy_mut
    try:
        engine.run_batch_iterations(iterations=16, batch_size=8)
    finally:
        eng_mod.mutate_parametric_config = orig_mut

    assert len(seen_rates) >= 16
    # After 8 failed proposals in batch 1, stagnation_steps == 8 -> adaptive_rate == 1.40x base (vs 1.05x if +1)
    assert seen_rates[8] >= seen_rates[0] * 1.35


def test_t6c1_benchmark_and_grid_geometry_and_weight_guards() -> None:
    """T6c-1: Benchmark rejects invalid perturbation_weight/geometry (no keel_layers or 4); grid rejects non-positive mass/area."""
    from dataclasses import replace

    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.search.grid import MAPElitesGridArchive

    for bad_w in (float("nan"), float("inf"), -5.0, True, False):
        with pytest.raises(ValueError, match="perturbation_weight"):
            DeterministicFlightBenchmark(device="cpu", perturbation_weight=bad_w)
    # >1.0 still clamps to 1.0 for ISS-404 compatibility
    assert DeterministicFlightBenchmark(device="cpu", perturbation_weight=1.5).perturbation_weight == 1.0

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t6c1-base", include_macro=False)
    assert cand.geometry is not None
    res_ok = bench.evaluate(cand)
    assert res_ok.valid

    for bad_geom in (
        replace(cand.geometry, mass_kg=0.0),
        replace(cand.geometry, mass_kg=-0.005),
        replace(cand.geometry, wing_area_m2=0.0),
        replace(cand.geometry, wing_area_m2=float("nan")),
        replace(cand.geometry, planform_area_m2=-0.01),
        replace(cand.geometry, keel_layers=0),
        replace(cand.geometry, keel_layers=-2),
    ):
        bad_cand = replace(cand, geometry=bad_geom)
        with pytest.raises(ValueError):
            bench.build_polar(bad_cand)
        res_bad = bench.evaluate(bad_cand)
        assert not res_bad.valid
        assert MAPElitesGridArchive._is_candidate_valid(replace(cand, geometry=bad_geom)) is False


def test_t6c2_aero_model_and_elastica_extreme_boundary_guards() -> None:
    """T6c-2: aero_model returns NaN on non-positive/non-finite AR; elastica_cantilever_tip rejects <=0 or non-finite inputs."""
    import math

    from milcy.aero.aero_model import induced_k_effective, low_ar_cl_scale, polhamus_kv_effective
    from milcy.aero.aeroelastic import elastica_cantilever_tip

    for bad_ar in (0.0, -1.5, float("nan"), float("inf"), float("-inf")):
        assert math.isnan(low_ar_cl_scale(bad_ar, 0.5))
        assert math.isnan(polhamus_kv_effective(bad_ar, 1.0))
        assert math.isnan(induced_k_effective(bad_ar, 0.85, 0.9))

    for L, w, ei in (
        (0.0, 1.0, 1.0e-3),
        (-0.1, 1.0, 1.0e-3),
        (float("inf"), 1.0, 1.0e-3),
        (0.1, 1.0, 0.0),
        (0.1, 1.0, -1.0e-3),
        (0.1, float("nan"), 1.0e-3),
    ):
        with pytest.raises(ValueError):
            elastica_cantilever_tip(L, w, ei)


def test_t7b_nelder_mead_clamped_return_sim_to_real_design_unit_and_benchmarks_md_parallel(tmp_path: Path) -> None:
    """T7b: Nelder-Mead returns clamped coords on Tier-0 fail; sim-to-real uses K design units; benchmarks MD & workers=2."""
    import csv

    import tools.run_paper_benchmarks as rpb
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer
    from tools.analyze_sim_to_real import analyze_trials

    # 1. Nelder-Mead returns clamped (elevon, dihedral) when Tier-0 fails
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, dt=0.005, device="cpu", perturbation_weight=0.0)
    trimmer = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench)
    # Invalid wingspan_ratio forces Tier-0 failure while out-of-bounds (99, 99) gets clamped
    bad_cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=-0.5)),
        candidate_id="t7b-nm-bad",
        include_macro=False,
    )
    _, pt, _ = trimmer._evaluate_point(99.0, 99.0, bad_cand)
    assert pt == (trimmer.elevon_bounds[1], trimmer.dihedral_bounds[1])

    # 2. Sim-to-real cross-speed pooling uses K independent design units (not 2K strata)
    csv_path = tmp_path / "both_speeds.csv"
    rows = []
    for idx, (s6, m6, s10, m10) in enumerate(
        [(6.0, 6.1, 10.0, 10.2), (7.0, 7.2, 11.0, 11.1), (8.0, 7.9, 12.0, 12.3), (9.0, 9.1, 13.0, 13.2)]
    ):
        did = f"d_{idx}"
        for t in (1, 2):
            rows.append({"design_id": did, "trial_idx": t, "launch_speed_class": "low_6ms", "sim_distance_m": s6, "measured_distance_m": m6, "launch_height_m": 1.5})
            rows.append({"design_id": did, "trial_idx": t, "launch_speed_class": "mid_10ms", "sim_distance_m": s10, "measured_distance_m": m10, "launch_height_m": 1.5})
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    rep = analyze_trials(csv_path, bootstrap=50, seed=42)
    assert rep["agreement"]["spearman"]["unit"] == "design"
    assert rep["agreement"]["spearman"]["design_n"] == 4
    assert rep["agreement"]["spearman"]["pseudoreplication_eliminated"] is True
    assert rep["agreement"]["kendall_tau_b"]["design_n"] == 4

    # 3. run_paper_benchmarks preserves _sample_uniform_config contract, MD shows Holm MW p & Cliff's delta, workers=2 matches workers=1
    assert callable(rpb._sample_uniform_config)
    out1 = tmp_path / "bm1"
    out2 = tmp_path / "bm2"
    r1 = rpb.run_paper_benchmarks(
        seeds=(42, 43), iterations=2, bootstrap_count=1, mcts_iterations=2, batch_size=2,
        duration_s=1.0, variants=("full_milcy", "random_search"), output_dir=out1, workers=1,
    )
    r2 = rpb.run_paper_benchmarks(
        seeds=(42, 43), iterations=2, bootstrap_count=1, mcts_iterations=2, batch_size=2,
        duration_s=1.0, variants=("full_milcy", "random_search"), output_dir=out2, workers=2,
    )
    md = (out1 / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Holm-adjusted MW p" in md
    assert "Cliff's delta" in md
    assert r1["runs"] == r2["runs"]
    assert r1["summary"] == r2["summary"]


def test_grid_cli_and_sim_to_real_p2_guards(tmp_path) -> None:
    """Grid must reject planform_area_m2<=0 when use_planform_bd=True, CLI must reject invalid counts, and sim-to-real must use design units."""
    import csv
    import pytest
    from milcy.cli import run_pipeline
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.search.grid import MAPElitesGridArchive
    from tools.analyze_sim_to_real import analyze_trials

    # 1. Grid planform_area_m2 <= 0.0
    from dataclasses import replace
    arch = MAPElitesGridArchive()
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="pa0", include_macro=False)
    bad_cand = replace(cand, geometry=replace(cand.geometry, planform_area_m2=0.0))
    assert arch._is_candidate_valid(bad_cand) is False

    # 2. CLI validation for top_k, mcts_iterations, trim_iterations
    with pytest.raises(ValueError, match="top_k"):
        run_pipeline(iterations=0, output_dir=str(tmp_path / "o1"), top_k=0)
    with pytest.raises(ValueError, match="mcts_iterations"):
        run_pipeline(iterations=0, output_dir=str(tmp_path / "o2"), mcts_iterations=-1)
    with pytest.raises(ValueError, match="trim_iterations"):
        run_pipeline(iterations=0, output_dir=str(tmp_path / "o3"), trim_iterations=-1)

    # 3. analyze_trials energy_normalized_spearman design_n == K
    csv_path = tmp_path / "trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["design_id", "launch_speed_class", "launch_speed_mps", "launch_height_m", "sim_distance_m", "measured_distance_m"])
        for i in range(4):
            for sc, sp in [("low", 6.0), ("mid", 9.0)]:
                w.writerow([f"d{i}", sc, sp, 1.5, 5.0 + i, 5.0 + i])
    rep = analyze_trials(csv_path, bootstrap=50, seed=42)
    assert rep["agreement"]["energy_normalized_spearman"]["design_n"] == 4
    assert rep["agreement"]["energy_normalized_kendall_tau_b"]["design_n"] == 4
