"""Regression tests for T-07 (PRA-02, WLD-06): winglet/elevon 4-valent gate and search bounds."""

import random

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.mcts import MCTSNode, MCTSOrigamiGenerator
from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config


def test_t07_winglet_with_negative_elevon_rejected_by_tier0() -> None:
    """PRA-02: Upward winglet + negative elevon destroys the winglet and must fail Tier-0."""
    adapter = OrigamiAdapter()
    cfg_neg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(
            elevon_left_deg=-2.0,
            elevon_right_deg=-2.0,
            has_winglet=True,
            winglet_angle_deg=55.0,
        )
    )
    cand_neg = adapter.compile_candidate(cfg_neg, candidate_id="t07_neg_wl")
    ok, reasons = validate_tier0(cand_neg)
    assert ok is False
    assert any("winglet" in r.lower() or "elevon" in r.lower() for r in reasons)

    # Without winglet, negative elevon remains valid
    cfg_no_wl = ParametricOrigamiConfig(
        wing=ParametricWingSpec(
            elevon_left_deg=-2.0,
            elevon_right_deg=-2.0,
            has_winglet=False,
        )
    )
    cand_no_wl = adapter.compile_candidate(cfg_no_wl, candidate_id="t07_neg_nowl")
    ok_nowl, reasons_nowl = validate_tier0(cand_no_wl)
    assert ok_nowl is True, f"Unexpected Tier-0 failure without winglet: {reasons_nowl}"


def test_t07_mutation_and_crossover_respect_ssot_bounds_and_winglet_elevon() -> None:
    """WLD-06 & PRA-02: Mutation/crossover reach fold_count=6, nose_length_ratio<=0.55, and keep elevon>=0 with winglet."""
    rng = random.Random(123)
    parent = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.52),
        wing=ParametricWingSpec(elevon_left_deg=-2.0, elevon_right_deg=-2.0, has_winglet=True),
    )
    saw_fc6 = False
    saw_long_nose = False
    for _ in range(100):
        child = mutate_parametric_config(parent, mutation_rate=1.0, rng=rng)
        if child.nose.fold_count == 6:
            saw_fc6 = True
        if child.nose.nose_length_ratio > 0.42:
            saw_long_nose = True
        if child.wing.has_winglet:
            assert child.wing.elevon_left_deg >= 0.0
            assert child.wing.elevon_right_deg >= 0.0

    assert saw_fc6, "Mutation never reached fold_count=6"
    assert saw_long_nose, "Mutation clipped nose_length_ratio <= 0.42"

    parent_b = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.54),
        wing=ParametricWingSpec(elevon_left_deg=-3.0, elevon_right_deg=-3.0, has_winglet=True),
    )
    cross = crossover_parametric_config(parent, parent_b, rng=rng)
    assert cross.nose.nose_length_ratio > 0.42
    if cross.wing.has_winglet:
        assert cross.wing.elevon_left_deg >= 0.0
        assert cross.wing.elevon_right_deg >= 0.0



def test_t07_mcts_can_expand_to_fold_count_6() -> None:
    """WLD-06: MCTS expansion must be able to reach fold_count=6."""
    mcts = MCTSOrigamiGenerator()
    root = MCTSNode(config=ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5)))
    mcts._expand_node(root)
    assert any(child.config.nose.fold_count == 6 for child in root.children)
