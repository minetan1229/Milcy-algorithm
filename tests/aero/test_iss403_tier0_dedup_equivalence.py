"""Regression tests for ISS-403 Tier-0 penetration deduplication and adjacency cache."""

from __future__ import annotations

import random

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.genome import adjacent_panel_pairs, evaluate_grip


def _sample_configs(count: int = 50, seed: int = 42) -> list[ParametricOrigamiConfig]:
    rng = random.Random(seed)
    out: list[ParametricOrigamiConfig] = []
    for _ in range(count):
        out.append(
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(
                    fold_count=rng.choice([3, 4, 5, 6]),
                    taper_ratio=rng.uniform(0.3, 0.9),
                    nose_length_ratio=rng.uniform(0.15, 0.45),
                    nose_ballast_g=rng.uniform(0.0, 1.5),
                ),
                keel=ParametricKeelSpec(
                    keel_depth_ratio=rng.uniform(0.05, 0.25),
                    has_lock_fold=rng.choice([True, False]),
                    keel_layers=rng.choice([2, 4, 6]),
                    crease_offset_u=rng.uniform(0.48, 0.52),
                ),
                wing=ParametricWingSpec(
                    wingspan_ratio=rng.uniform(0.4, 0.95),
                    dihedral_deg=rng.uniform(-10.0, 25.0),
                    elevon_left_deg=rng.uniform(-15.0, 15.0),
                    elevon_right_deg=rng.uniform(-15.0, 15.0),
                    winglet_angle_deg=rng.uniform(0.0, 85.0),
                    has_winglet=rng.choice([True, False]),
                ),
                paper_gsm=rng.choice([80.0, 100.0, 120.0]),
            )
        )
    return out


def test_iss403_tier0_preserves_alpha1_penetrations_and_caches_adjacency() -> None:
    """validate_tier0 must match evaluate_grip(alpha=1.0) penetrations bit-for-bit."""
    adapter = OrigamiAdapter()
    configs = _sample_configs(count=50, seed=42)
    alpha_divergence_seen = 0

    for idx, cfg in enumerate(configs):
        cand = adapter.compile_candidate(cfg, candidate_id=f"c-{idx}")
        assert cand.geometry is not None
        folded_cache = getattr(cand, "_folded_cache", None)
        assert folded_cache is not None
        geom_obj = folded_cache[1]

        # Adjacency cache must be populated and exact
        cached_adj = getattr(geom_obj, "_cached_adj_pairs", None)
        assert cached_adj is not None
        assert set(cached_adj) == set(adjacent_panel_pairs(geom_obj.pattern))

        # Direct alpha=1.0 penetration count must match full evaluate_grip(geom_obj)
        ref_grip = evaluate_grip(geom_obj)
        tier0_cache = getattr(cand, "_tier0_grip_cache", None)
        assert tier0_cache is not None
        assert tier0_cache[4] == ref_grip.penetrations

        if cand.geometry.penetrations != ref_grip.penetrations:
            alpha_divergence_seen += 1

        # Re-running validate_tier0 with cold grip cache must stay identical
        valid_before = bool(cand.metadata["tier0_valid"])
        reasons_before = list(cand.metadata["tier0_reasons"])
        delattr(cand, "_tier0_grip_cache")
        valid_after, reasons_after = validate_tier0(cand)
        assert valid_after == valid_before
        assert reasons_after == reasons_before

    # Confirm the test corpus actually exercises alpha=0.30 vs alpha=1.0 divergence
    assert alpha_divergence_seen > 0
