"""Regression tests for Issue #120: MCTS nose_length_ratio <= 0.42 alignment and dead _sample_uniform_config removal."""

from __future__ import annotations

import tools.run_paper_benchmarks as rpb
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.mcts import MCTSNode, MCTSOrigamiGenerator


def test_iss120_mcts_nose_length_ratio_capped_at_042() -> None:
    """MCTS nose_extended action must respect the 0.42 search-space upper bound."""
    mcts = MCTSOrigamiGenerator()
    base = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=0.41))
    root = MCTSNode(config=base)
    mcts._expand_node(root)
    extended = [c.config.nose.nose_length_ratio for c in root.children if c.action_desc == "nose_extended"]
    assert extended == [0.42]
    assert all(c.config.nose.nose_length_ratio <= 0.42 for c in root.children)


def test_iss120_dead_sample_uniform_config_retired() -> None:
    """Dead _sample_uniform_config must be removed while live _sample_uniform_random_config remains."""
    assert not hasattr(rpb, "_sample_uniform_config")
    assert hasattr(rpb, "_sample_uniform_random_config")
