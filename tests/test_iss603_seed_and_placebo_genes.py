"""Regression tests for ISS-603: viable init-stable-seed and no placebo-gene search waste."""

from __future__ import annotations

import random

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.mcts import MCTSNode, MCTSOrigamiGenerator
from milcy.search.mutation import crossover_parametric_config


def test_iss603_init_stable_seed_passes_tier0_and_benchmark() -> None:
    """Fallback init-stable-seed must pass Tier 0, benchmark validity, and static_stability > 0.05."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    stable_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.58, dihedral_deg=3.5, elevon_left_deg=2.5, elevon_right_deg=2.5),
        paper_gsm=80.0,
    )
    cand = adapter.compile_candidate(stable_cfg, candidate_id="init-stable-seed", include_macro=False)
    ok, reasons = validate_tier0(cand)
    assert ok, f"init-stable-seed failed Tier 0: {reasons}"
    res = bench.evaluate_candidate(cand)
    assert res.valid and res.composite_score > 0.49
    assert cand.descriptor is not None and cand.descriptor.static_stability > 0.05


def test_iss603_mcts_and_crossover_do_not_mutate_placebo_fields() -> None:
    """MCTS expansion and crossover must not mutate deprecated/reserved placebo fields."""
    base = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_angles_deg=(180.0, -180.0)),
        keel=ParametricKeelSpec(has_lock_fold=False, lock_fold_angle_deg=170.0, keel_layers=2),
    )
    mcts = MCTSOrigamiGenerator()
    root = MCTSNode(config=base)
    mcts._expand_node(root, visited_keys=set())
    assert len(root.children) > 0
    for child in root.children:
        assert child.config.keel.has_lock_fold == base.keel.has_lock_fold
        assert child.config.keel.lock_fold_angle_deg == base.keel.lock_fold_angle_deg
        assert child.config.keel.keel_layers == base.keel.keel_layers
        assert child.config.nose.fold_angles_deg == base.nose.fold_angles_deg

    other = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_angles_deg=(90.0,)),
        keel=ParametricKeelSpec(has_lock_fold=True, lock_fold_angle_deg=180.0, keel_layers=6),
    )
    rng = random.Random(42)
    for _ in range(10):
        child_cfg = crossover_parametric_config(base, other, rng=rng)
        assert child_cfg.nose.fold_angles_deg == base.nose.fold_angles_deg
        assert child_cfg.keel.has_lock_fold == base.keel.has_lock_fold
        assert child_cfg.keel.lock_fold_angle_deg == base.keel.lock_fold_angle_deg
        assert child_cfg.keel.keel_layers == base.keel.keel_layers
