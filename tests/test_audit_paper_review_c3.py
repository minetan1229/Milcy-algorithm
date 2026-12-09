"""Regression tests for Cluster 03 paper-review audit tickets (T-08, T-09)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from milcy.cli import _bootstrap_random_population
from milcy.interfaces import (
    EvaluationMetric,
    FlightBenchmarkResult,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def _dummy_metric(valid: bool = False) -> EvaluationMetric:
    return EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=3.0 if valid else 0.0,
        max_ld_ratio=8.0 if valid else 0.0,
        steady_glide_fraction=0.8 if valid else 0.0,
        stability=0.9 if valid else 0.0,
        distance_m=12.0 if valid else 0.0,
        max_altitude_m=1.5 if valid else 0.0,
        landed=valid,
        crashed=not valid,
        diverged=False,
        status="landed" if valid else "rejected",
        launch_altitude_m=1.5,
    )


def test_t08_bootstrap_random_population_passes_feasible_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Infeasible benchmark and Tier-0 failures must be observed with feasible=False."""

    class _FailBench:
        def evaluate_candidate(self, cand: object) -> FlightBenchmarkResult:
            m0 = _dummy_metric(valid=False)
            res = FlightBenchmarkResult(
                low_speed=m0,
                mid_speed=m0,
                composite_score=0.0,
                valid=False,
                rejection_reason="diverged",
            )
            cand.benchmark = res  # type: ignore[attr-defined]
            return res

    eng = MAPElitesEngine(
        archive=MAPElitesGridArchive(),
        adapter=OrigamiAdapter(),
        benchmark=_FailBench(),  # type: ignore[arg-type]
        seed=42,
    )
    _bootstrap_random_population(eng, count=2)
    assert eng.surrogate._ys == [], "Invalid benchmark results must not enter GP regression _ys"
    assert len(eng.surrogate._feas_ys) > 0
    assert all(v == 0.0 for v in eng.surrogate._feas_ys), "Invalid benchmark results must record feasible=False (0.0)"

    # Also verify Tier-0 invalid seeds are observed with feasible=False
    eng_t0 = MAPElitesEngine(
        archive=MAPElitesGridArchive(),
        adapter=OrigamiAdapter(),
        benchmark=_FailBench(),  # type: ignore[arg-type]
        seed=42,
    )
    monkeypatch.setattr("milcy.cli.validate_tier0", lambda _cand: (False, ["forced_tier0_fail"]))
    _bootstrap_random_population(eng_t0, count=2)
    assert eng_t0.surrogate._ys == []
    assert len(eng_t0.surrogate._feas_ys) > 0
    assert all(v == 0.0 for v in eng_t0.surrogate._feas_ys)


def test_t08_nelder_mead_default_bounds_match_yaml_ssot() -> None:
    """NelderMeadTrimOptimizer default bounds must match config/milcy_map_elites.yaml."""
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "milcy_map_elites.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    trim_cfg = cfg["trim"]
    opt = NelderMeadTrimOptimizer()
    assert opt.elevon_bounds == tuple(float(x) for x in trim_cfg["elevon_bounds"])
    assert opt.dihedral_bounds == tuple(float(x) for x in trim_cfg["dihedral_bounds"])
    assert opt.elevon_bounds == (-4.0, 8.0)
    assert opt.dihedral_bounds == (0.0, 8.0)


def test_t09_mcts_loading_score_c0_continuous_and_nose_length_bound() -> None:
    """MCTS loading_score must be C0-continuous at [0.14, 0.24] and nose_length_ratio <= 0.42."""
    from dataclasses import replace as dc_replace
    from milcy.interfaces import (
        AircraftCandidate,
        AirframeGeometry,
        ParametricNoseSpec,
        ParametricOrigamiConfig,
    )
    from milcy.origami.mcts import MCTSNode, MCTSOrigamiGenerator

    class _StubAdapter:
        def __init__(self, mass_kg: float) -> None:
            self.mass_kg = mass_kg

        def compile_candidate(
            self,
            config: ParametricOrigamiConfig,
            candidate_id: str | None = None,
            include_macro: bool = False,
        ) -> AircraftCandidate:
            geom = AirframeGeometry(
                mass_kg=self.mass_kg,
                wing_area_m2=1.0,
                wingspan_m=0.2,
                chord_m=0.2,
                aspect_ratio=1.0,
                cg_m=(0.07, 0.0, 0.0),
                keel_height_m=0.015,
                keel_length_m=0.08,
                keel_layers=4,
                step_count=12,
                planform_area_m2=1.0,
                planform_aspect_ratio=1.0,
                nose_tip_x_m=0.1485,
            )
            return AircraftCandidate(
                candidate_id=candidate_id or "stub",
                config=config,
                step_count=12,
                geometry=geom,
                metadata={"tier0_valid": True, "tier0_reasons": []},
            )

    cfg = ParametricOrigamiConfig()
    scores = {}
    for loading in (0.139, 0.140, 0.240, 0.241):
        mcts = MCTSOrigamiGenerator(adapter=_StubAdapter(loading), seed=42)  # type: ignore[arg-type]
        s, _ = mcts.evaluate_leaf_geometry(cfg)
        scores[loading] = s.wing_loading_score

    assert scores[0.139] < scores[0.140], f"Discontinuous jump outside lower bound: {scores}"
    assert scores[0.241] < scores[0.240], f"Discontinuous jump outside upper bound: {scores}"
    assert scores[0.140] == pytest.approx(0.375, abs=1e-9)
    assert scores[0.240] == pytest.approx(0.375, abs=1e-9)

    mcts_exp = MCTSOrigamiGenerator(adapter=OrigamiAdapter(), seed=42)
    base_cfg = dc_replace(cfg, nose=ParametricNoseSpec(nose_length_ratio=0.41))
    root = MCTSNode(config=base_cfg)
    mcts_exp._expand_node(root)
    max_nlr = max(child.config.nose.nose_length_ratio for child in root.children)
    assert max_nlr <= 0.42 + 1e-12, f"MCTS nose_length_ratio exceeded 0.42: {max_nlr}"


def test_t09_grid_purge_clears_cell_peak_score() -> None:
    """purge_invalid_elites must also remove purged bin_idx from _cell_peak_score."""
    from milcy.interfaces import BehaviorDescriptor, ParametricOrigamiConfig

    arch = MAPElitesGridArchive()
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="purge-test")
    m_ok = _dummy_metric(valid=True)
    cand.benchmark = FlightBenchmarkResult(low_speed=m_ok, mid_speed=m_ok, composite_score=99.0, valid=True)
    cand.descriptor = BehaviorDescriptor(0.18, 0.35, 0.90)
    assert arch.add_candidate(cand) is True
    bidx = arch.get_bin_index(cand.descriptor)
    assert bidx in arch._cell_peak_score

    cand.metadata["tier0_valid"] = False
    assert arch.purge_invalid_elites() == 1
    assert bidx not in arch.cells
    assert bidx not in arch.curiosity
    assert bidx not in arch._cell_peak_score


def test_t09_grid_init_validates_bins_and_ranges() -> None:
    """MAPElitesGridArchive.__init__ must reject invalid bin counts and non-finite or inverted ranges."""
    with pytest.raises(ValueError, match="bins"):
        MAPElitesGridArchive(bins=(0, 6, 6))
    with pytest.raises(ValueError, match="bins"):
        MAPElitesGridArchive(bins=(6, -2, 6))
    with pytest.raises(ValueError, match="ranges"):
        MAPElitesGridArchive(ranges=((0.24, 0.14), (0.10, 0.65), (0.62, 1.25)))
    with pytest.raises(ValueError, match="ranges"):
        MAPElitesGridArchive(ranges=((0.20, 0.20), (0.10, 0.65), (0.62, 1.25)))
    with pytest.raises(ValueError, match="ranges"):
        MAPElitesGridArchive(ranges=((float("nan"), 0.24), (0.10, 0.65), (0.62, 1.25)))
    with pytest.raises(ValueError, match="ranges"):
        MAPElitesGridArchive(ranges=((0.14, float("inf")), (0.10, 0.65), (0.62, 1.25)))
