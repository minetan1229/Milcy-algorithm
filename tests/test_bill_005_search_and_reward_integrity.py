"""Regression tests for BILL-005: perturbation calibration, crash-elite rejection, Trim monotonicity, SAIL NaN guard, and SSOT bounds."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    BehaviorDescriptor,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.surrogate import RBFSurrogateModel
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_bill005_pert_a_calibrated_and_crash_elite_rejected_from_archive() -> None:
    """Calibrated pert_a allows sound 80gsm pure-A4 designs to survive while perturbation_worst_score==0 is rejected from archive."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu", perturbation_weight=0.25)

    # Sound 80gsm pure-A4 design should achieve perturbation_worst_score > 0
    cfg_good = ParametricOrigamiConfig(
        paper_gsm=80.0,
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.32, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.72, dihedral_deg=6.0, elevon_left_deg=3.5, elevon_right_deg=3.5),
    )
    cand_good = adapter.compile_candidate(cfg_good, candidate_id="bill005-good", include_macro=False)
    res_good = bench.evaluate(cand_good)
    assert res_good.valid is True
    assert cand_good.metadata["vlm_polar"]["perturbation_worst_score"] > 0.0

    # A candidate with perturbation_worst_score == 0.0 must be rejected by MAPElitesGridArchive
    cand_crasher = adapter.compile_candidate(cfg_good, candidate_id="bill005-crasher", include_macro=False)
    bench.evaluate(cand_crasher)
    cand_crasher.metadata["vlm_polar"]["perturbation_worst_score"] = 0.0
    archive = MAPElitesGridArchive(bins=(6, 6, 6))
    assert archive.add_candidate(cand_crasher) is False


def test_bill005_nelder_mead_monotonic_non_degrading() -> None:
    """NelderMeadTrimOptimizer must always return optimized_score >= initial_score."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cfg = ParametricOrigamiConfig(
        paper_gsm=80.0,
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.32),
        wing=ParametricWingSpec(wingspan_ratio=0.72, dihedral_deg=5.0, elevon_left_deg=3.0, elevon_right_deg=3.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="bill005-nm", include_macro=False)
    bench.evaluate(cand)
    trimmer = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=6, high_fidelity=False)
    res = trimmer.optimize_trim(cand)
    assert res.optimized_score >= res.initial_score - 1.0e-12


def test_bill005_grid_bins_validation_and_reject_out_of_bounds_default() -> None:
    """CHAOS-10: bins<=0/non-int/bool must raise ValueError; reject_out_of_bounds defaults to True."""
    for bad_bins in ((0, 6, 6), (6, -1, 6), (True, 6, 6), (6, 6)):
        with pytest.raises(ValueError):
            MAPElitesGridArchive(bins=bad_bins)  # type: ignore[arg-type]

    archive = MAPElitesGridArchive()
    assert archive.reject_out_of_bounds is True
    assert archive.ranges[2] == (0.62, 1.25)

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="bill005-oob", include_macro=False)
    bench.evaluate(cand)
    cand.descriptor = BehaviorDescriptor(wing_loading_kg_m2=0.20, static_stability=0.30, aspect_ratio=2.50)
    assert archive.add_candidate(cand) is False


def test_bill005_sail_surrogate_nan_query_guard_and_infeasible_observe() -> None:
    """CHAOS-09: NaN/Inf query features must return mu=0, std=0, p_feas=0 without polluting predictions."""
    surr = RBFSurrogateModel(min_samples=4)
    for i in range(6):
        surr.observe(
            ParametricOrigamiConfig(
                paper_gsm=80.0,
                wing=ParametricWingSpec(dihedral_deg=2.0 + 0.5 * i, elevon_left_deg=2.0, elevon_right_deg=2.0),
            ),
            score=0.5 + 0.1 * i,
            feasible=True,
        )
    surr.observe(ParametricOrigamiConfig(paper_gsm=80.0), score=0.0, feasible=False)
    assert surr.sample_count == 6

    nan_cfg = ParametricOrigamiConfig(paper_gsm=float("nan"))
    good_cfg = ParametricOrigamiConfig(paper_gsm=80.0)
    mu, std = surr.predict([nan_cfg, good_cfg])
    p_feas = surr.predict_feasibility([nan_cfg, good_cfg])
    assert mu[0] == 0.0 and std[0] == 0.0 and p_feas[0] == 0.0
    assert np.isfinite(mu[1]) and np.isfinite(std[1]) and 0.0 < p_feas[1] <= 1.0

    # select_top_indices with NaN kappa and NaN config must not crash
    idxs = surr.select_top_indices([nan_cfg, good_cfg], k=1, kappa=float("nan"))
    assert idxs == [1]


def test_bill005_engine_batch_and_yaml_ssot_bounds() -> None:
    """YAML config and MAPElitesGridArchive share SSOT bounds; run_batch_iterations completes with valid elites."""
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "milcy_map_elites.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    me = data["map_elites"]
    assert me["wing_loading_range"] == [0.14, 0.28]
    assert me["stability_range"] == [0.10, 0.65]
    assert me["aspect_ratio_range"] == [0.62, 1.25]

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.5, device="cpu")
    archive = MAPElitesGridArchive(bins=(6, 6, 6))
    engine = MAPElitesEngine(archive=archive, benchmark=bench, adapter=adapter, seed=42)
    engine.bootstrap_population(count=2, mcts_iterations=2)
    engine.run_batch_iterations(iterations=4, batch_size=4)
    assert len(archive.cells) >= 1
    for _, elite in archive.cells.values():
        assert elite.config.paper_gsm == 80.0
        assert elite.config.nose.nose_ballast_g == 0.0
        assert math.isfinite(elite.benchmark.composite_score)  # type: ignore[union-attr]
